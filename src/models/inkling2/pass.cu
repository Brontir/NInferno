// The Inkling 2 forward over bindings (pass.h).
#include "models/inkling2/pass.h"

#include "ninferno/ops/embedding.h"
#include "ninferno/ops/linear.h"
#include "ninferno/ops/linear_q8_short.h"
#include "ninferno/ops/logit_softcap.h"
#include "ninferno/ops/moe.h"
#include "ninferno/ops/residual_add.h"
#include "ninferno/ops/rmsnorm.h"
#include "ninferno/ops/scatter.h"
#include "ninferno/ops/sigmoid_mul.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ninferno::models::inkling2 {
namespace {

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("inkling2: ") + what + ": " +
                                 cudaGetErrorString(status));
    }
}

void project(const Tensor& x, const Projection& p, Tensor& out, DeviceArena& work, cudaStream_t s) {
    auto scope = work.scope();
    if (p.weight.qtype == QType::Q8_G32_FP16 &&
        ops::try_linear_q8_short(x, p.weight, out, p.policy, work, s))
        return;
    ops::linear(x, p.weight, out, p.policy, work, s);
}

// The persistent stream planes: two for the stream (each visit writes the one the stream is not
// in), the residual input, the attention output, the loop's prelude and its last pass's output,
// the final hidden, then the blocks and the loop's bank.
enum Plane : std::int32_t { kCur0, kCur1, kX, kAttn, kPrelude, kBankOut, kHidden, kBlocks };

} // namespace

Pass::Pass(const Model& model)
    : model_(model), c_(model.config()), visits_(visit_schedule(model.config())) {
    for (const auto& v : visits_) { slots_ = std::max(slots_, v.slot + 1); }
    // Blocks: one a layer that starts one (layer % block_size == 0); the bank: the core's.
    for (std::int32_t l = 0; l < c_.layers; ++l) {
        if (l % c_.block_size == 0) {
            ++max_blocks_;
            if (c_.looped() && l >= c_.core_start && l < c_.core_end) { ++max_bank_; }
        }
    }
}

std::size_t Pass::work_bytes(const Model& model, std::int32_t columns) {
    const Config& c = model.config();
    std::size_t moe = 256;
    for (const auto& layer : model.weights().layers) {
        moe =
            std::max(moe, ops::moe_workspace_bytes(layer.moe, layer.moe_config, columns, columns));
    }
    // The stream planes (kBlocks + the blocks + the bank, below 16 H rows) and a visit's
    // temporaries at once (messages, mixes, the controller, the norms, the projections, the
    // context, the MoE's input and output): below 40 H BF16 rows a column; the projections' own
    // scratch (an A8 call's quantized activation) below 4 H bytes a column more.
    const std::size_t per_column = std::size_t(60) * c.hidden_size * 2;
    return per_column * columns + moe + (std::size_t(64) << 20);
}

Tensor Pass::forward(DeviceArena& work, const Tensor& tokens, const Tensor& positions,
                     const Bindings& bound, cudaStream_t s, const speculation::FeatureTap* tap) {
    const std::int32_t n = tokens.ne[0], B = bound.batch;
    if (n < 1 || B < 1 || n % B != 0 || positions.ne[0] != n ||
        bound.kv.size() != static_cast<std::size_t>(slots_) ||
        bound.conv.size() != static_cast<std::size_t>(slots_)) {
        throw std::invalid_argument(
            "inkling2: a call takes T * B columns and a binding a visit slot");
    }
    if (tap != nullptr && (tap->slots.size() != visits_.size() + 1 || tap->lanes != nullptr ||
                           tap->sink.ne[1] != n)) {
        throw std::invalid_argument("inkling2: a tap names every visit and the final norm");
    }
    const std::int32_t T = n / B;
    const auto H = c_.hidden_size, D = c_.head_dim, Hq = c_.query_heads, Hkv = c_.kv_heads,
               Dr = c_.rel_width;
    const auto KV = D * Hkv;
    const auto& W = model_.weights();
    // The call's stream planes, in `work` for the call (the caller's scope frees them).
    const Tensor planes = work.alloc(DType::BF16, {H, n * (kBlocks + max_blocks_ + max_bank_)});
    const auto P        = [&](std::int32_t index) {
        return Tensor(static_cast<__nv_bfloat16*>(planes.data) + std::size_t(index) * H * n,
                             DType::BF16, {H, n});
    };
    const auto tmp  = [&](std::int32_t rows) { return work.alloc(DType::BF16, {rows, n}); };
    const auto copy = [&](const Tensor& from, Tensor to) {
        check(cudaMemcpyAsync(to.data, from.data, std::size_t(H) * n * 2, cudaMemcpyDeviceToDevice,
                              s),
              "stream copy");
        return to;
    };
    const auto request = [&](const std::vector<Tensor>& states, const Tensor& cur,
                             const Tensor& query, std::span<Tensor> outs) {
        ops::Inkling2MixStates in;
        for (const auto& b : states) { in.data[static_cast<std::size_t>(in.count++)] = b.data; }
        in.data[static_cast<std::size_t>(in.count++)] = cur.data;
        ops::Inkling2MixOutputs out;
        for (auto& o : outs) { out.data[static_cast<std::size_t>(out.count++)] = o.data; }
        const Tensor q(query.data, DType::FP32, {H, static_cast<std::int32_t>(outs.size())});
        return ops::Inkling2MixRequest{in, q, out};
    };
    const auto mix = [&](const ops::Inkling2MixRequest& job) {
        auto scope           = work.scope();
        const Tensor scratch = work.alloc(
            DType::FP32,
            {static_cast<std::int32_t>(ops::inkling2_depth_mix_scratch_bytes(H, n) / 4)});
        ops::inkling2_depth_mix(job.states, job.query, H, n, job.out, scratch, s);
    };
    const auto control = [&](const Tensor& cur, const Tensor& msg, const Controller& ctrl,
                             const Tensor& pair, const Tensor& weight, Tensor z = {},
                             bool projected = false, Tensor gain = {}, Tensor forget = {}) {
        if (!z.data) z = tmp(c_.gate_rank);
        if (!gain.data) gain = tmp(H);
        if (!forget.data) forget = tmp(H);
        if (!projected) project(pair, ctrl.down, z, work, s);
        if (!ctrl.packed ||
            !ops::try_inkling2_control_pair(z, ctrl.gain.weight, ctrl.forget.weight,
                                            ctrl.packed->weight, gain, forget, work, s)) {
            project(z, ctrl.gain, gain, work, s);
            project(z, ctrl.forget, forget, work, s);
        }
        return ops::Inkling2ControlInput{cur, msg, gain, forget, weight};
    };
    const auto rounded = [&](const ops::Inkling2ControlInput& c) {
        Tensor out = tmp(H);
        ops::inkling2_control(c.current, c.message, c.gain, c.forget, out, s);
        return out;
    };
    const auto rms = [&](const Tensor& x, const Tensor& w) {
        Tensor out = tmp(H);
        ops::rmsnorm(x, w, c_.rms_norm_eps, false, out, s);
        return out;
    };
    // The slot's convolution state from channel `offset` on, for this call.
    const auto conv_at = [&](std::int32_t slot, std::int32_t offset) {
        ops::Inkling2ConvState st = bound.conv[static_cast<std::size_t>(slot)].from(offset);
        st.positions              = static_cast<const std::int32_t*>(positions.data);
        st.stored                 = static_cast<const std::int32_t*>(bound.stored.data);
        return st;
    };
    const auto give = [&](std::size_t place, const Tensor& x) {
        const std::int32_t slot = tap != nullptr ? tap->slots[place] : -1;
        if (slot < 0) { return; }
        if (tap->project) {
            tap->project(slot, x);
        } else {
            ops::copy_bf16_rows(x, tap->sink.slice(0, slot * H, H), s);
        }
    };
    std::int32_t visit_index = 0;
    const auto see           = [&](const char* name, const Tensor& t) {
        if (observe && visit_index == 0) {
            check(cudaStreamSynchronize(s), "observe");
            observe(name, -1, t);
        }
    };

    // Token embeddings, normalized by tok_norm.
    std::int32_t stream = kCur0;
    Tensor cur          = P(stream);
    {
        auto scope = work.scope();
        Tensor raw = tmp(H);
        if (!ops::try_embedding_norm(tokens, W.token_embedding.weight, 1.f, W.embedding_norm,
                                     c_.rms_norm_eps, raw, cur, s)) {
            ops::embedding(tokens, W.token_embedding.weight, raw, s);
            ops::rmsnorm(raw, W.embedding_norm, c_.rms_norm_eps, false, cur, s);
        }
    }
    see("node_12", cur);

    std::vector<Tensor> blocks, prelude_blocks, bank;
    Tensor prelude, bank_out;
    std::int32_t pass = -1;
    for (const auto& v : visits_) {
        const Layer& L  = W.layers[static_cast<std::size_t>(v.layer)];
        const bool core = c_.looped() && v.layer >= c_.core_start && v.layer < c_.core_end;
        if (core && v.layer == c_.core_start) { // a pass starts: every pass starts from the prelude
            if (++pass == 0) {
                prelude        = copy(cur, P(kPrelude));
                prelude_blocks = blocks;
            } else {
                // The bank: the previous pass's blocks after the prelude's and the block the
                // pass opened with (the prelude itself), copied out of the block planes this pass
                // reuses.
                bank.clear();
                for (std::size_t i = prelude_blocks.size() + 1; i < blocks.size(); ++i) {
                    bank.push_back(copy(blocks[i], P(kBlocks + max_blocks_ +
                                                     static_cast<std::int32_t>(bank.size()))));
                }
                bank_out = copy(cur, P(kBankOut));
                cur      = prelude;
                blocks   = prelude_blocks;
            }
        }
        give(static_cast<std::size_t>(visit_index), cur);
        const bool messages = core && pass > 0;
        auto scope          = work.scope();
        const bool full     = L.kind == LayerKind::Full;

        // The loop's four messages (q, k, v, ffn) from the previous pass.
        Tensor msg[4];
        ops::Inkling2MixRequest loop;
        if (messages) {
            for (auto& m : msg) { m = tmp(H); }
            loop = request(bank, bank_out, L.message_query, std::span<Tensor>(msg, 4));
        }
        // Attention inputs.
        Tensor in[3] = {cur, cur, cur};
        if (L.attention_query.data) {
            const int m = full ? 3 : 1;
            Tensor mixed[3];
            for (int j = 0; j < m; ++j) { mixed[j] = tmp(H); }
            const auto attn =
                request(blocks, cur, L.attention_query, std::span<Tensor>(mixed, std::size_t(m)));
            if (!messages || !ops::try_inkling2_depth_pair(loop, attn, H, n, work, s)) {
                if (messages) mix(loop);
                mix(attn);
            }
            for (int j = 0; j < 3; ++j) { in[j] = mixed[full ? j : 0]; }
        } else if (messages) {
            mix(loop);
        }
        Tensor hq, hk, hv;
        if (full || messages) {
            const Tensor weights[3] = {full ? L.q_norm : L.input_norm,
                                       full ? L.k_norm : L.input_norm,
                                       full ? L.v_norm : L.input_norm};
            Tensor normalized[3] = {tmp(H), tmp(H), tmp(H)};
            bool done            = false;
            if (messages) {
                Tensor pairs[3] = {tmp(2 * H), tmp(2 * H), tmp(2 * H)};
                ops::inkling2_message_pairs(in, msg, pairs, s);
                // Only the Q/K/V pairs are ready together. The FFN projection stays separate.
                Tensor z[3]{};
                bool projected = false;
                const auto& c  = L.control;
                if (n <= 8 && c[0].down.policy == ops::LinearPolicy::A16Only &&
                    c[1].down.policy == ops::LinearPolicy::A16Only &&
                    c[2].down.policy == ops::LinearPolicy::A16Only) {
                    const Weight* down[3] = {&c[0].down.weight, &c[1].down.weight,
                                             &c[2].down.weight};
                    for (auto& plane : z) plane = tmp(c_.gate_rank);
                    projected = ops::try_inkling2_control_down(pairs, down, z, work, s);
                }
                ops::Inkling2ControlInput inputs[3];
                ops::Inkling2ControlExpansion group[3]{};
                bool expanded = false;
                if (projected && c_.gate_rank == 64 && c[0].packed && c[1].packed && c[2].packed) {
                    for (int j = 0; j < 3; ++j) {
                        group[j] = {z[j],
                                    &c[j].gain.weight,
                                    &c[j].forget.weight,
                                    &c[j].packed->weight,
                                    tmp(H),
                                    tmp(H)};
                    }
                    expanded = ops::try_inkling2_control_expand(group, work, s);
                    if (expanded) {
                        for (int j = 0; j < 3; ++j)
                            inputs[j] = {in[j], msg[j], group[j].gain_out, group[j].forget_out,
                                         weights[j]};
                    }
                }
                if (!expanded) {
                    for (int j = 0; j < 3; ++j)
                        inputs[j] = control(in[j], msg[j], L.control[static_cast<std::size_t>(j)],
                                            pairs[j], weights[j], z[j], projected,
                                            group[j].gain_out, group[j].forget_out);
                }
                done = ops::try_inkling2_control_norm(inputs, normalized, c_.rms_norm_eps, s);
                if (!done)
                    for (int j = 0; j < 3; ++j) in[j] = rounded(inputs[j]);
            }
            if (!done && !ops::try_rmsnorm_three(in, weights, c_.rms_norm_eps, normalized, s)) {
                for (int j = 0; j < 3; ++j)
                    ops::rmsnorm(in[j], weights[j], c_.rms_norm_eps, false, normalized[j], s);
            }
            hq = normalized[0];
            hk = normalized[1];
            hv = normalized[2];
        } else {
            hq = hk = hv = rms(in[0], L.input_norm);
        }

        // Self-attention.
        Tensor q = tmp(Hq * D), k = tmp(KV), vv = tmp(KV), r = tmp(Dr * Hq), sink = tmp(Hq),
               gate = tmp(Hq * D);
        project(hq, L.query, q, work, s);
        project(hk, L.key, k, work, s);
        project(hv, L.value, vv, work, s);
        project(hq, L.relative, r, work, s);
        if (L.sink.policy != ops::LinearPolicy::A16Only ||
            !ops::try_inkling2_sink(hq, L.sink.weight, sink, work, s))
            project(hq, L.sink, sink, work, s);
        project(hq, L.gate, gate, work, s);
        see("node_14", hq);
        see("node_15", k);
        see("node_30", q);
        see("node_65", sink);
        Tensor q3(q.data, DType::BF16, {D, Hq, n}), k3(k.data, DType::BF16, {D, Hkv, n});
        Tensor v3(vv.data, DType::BF16, {D, Hkv, n}), r3(r.data, DType::BF16, {Dr, Hq, n});
        const ops::Gemma4KvLayer& kv = bound.kv[static_cast<std::size_t>(v.slot)];
        // Only the observer sees the prepared K/V columns in the frame.
        // Keep the short call's in-place prepare and the filter fusion.
        const bool append =
            !observe && D == 128 && Dr == 16 && Hkv >= 2 && Hkv <= 16 && kv.k.dtype == DType::BF16;
        const ops::Inkling2PrepareParams prep{
            c_.qk_clip,         c_.rel_clip, c_.rms_norm_eps,        c_.log_scale_alpha,
            c_.log_scale_floor, full,        append ? &kv : nullptr, T};
        const auto ks = conv_at(v.slot, 0), vs = conv_at(v.slot, KV);
        if (!ops::try_inkling2_conv_prepare(q3, k3, v3, r3, L.query_clip, L.relative_clip,
                                            positions, prep, T, L.key_conv, L.value_conv, ks, vs,
                                            s)) {
            Tensor ktaps, vtaps;
            if (full) {
                ktaps = tmp(Hkv * c_.conv_taps), vtaps = tmp(Hkv * c_.conv_taps);
                project(hk, L.key_taps, ktaps, work, s);
                project(hv, L.value_taps, vtaps, work, s);
            }
            {
                Tensor k_rows = k.view({KV, T, B}), v_rows = vv.view({KV, T, B});
                const Tensor kt = full ? ktaps.view({Hkv * c_.conv_taps, T, B}) : Tensor();
                const Tensor vt = full ? vtaps.view({Hkv * c_.conv_taps, T, B}) : Tensor();
                ops::inkling2_conv_pair(k_rows, L.key_conv, kt, ks, v_rows, L.value_conv, vt, vs,
                                        Hkv, s);
            }
            if (append && n > 128) {
                ops::inkling2_prepare_to_cache(q3, k3, v3, r3, L.query_clip, L.relative_clip,
                                               positions, prep, s);
            } else {
                ops::inkling2_attention_prepare(q3, k3, v3, r3, L.query_clip, L.relative_clip,
                                                positions, prep, s);
            }
        }
        see("Qcur-0", q);
        see("Kcur-0", k);
        see("Vcur-0", vv);
        see("Rcur-0", r);
        const Tensor rows_pos = positions.view({T, B});
        if (!append)
            ops::gemma4_kv_append(k.view({D, Hkv, T, B}), vv.view({D, Hkv, T, B}), rows_pos, kv, s);
        Tensor context = tmp(Hq * D);
        Tensor c4      = context.view({D, Hq, T, B});
        {
            auto scope                = work.scope();
            const std::size_t scratch = ops::inkling2_attention_scratch_bytes(Hq, Hkv, n);
            const Tensor part =
                scratch == 0 ? Tensor{}
                             : work.alloc(DType::FP32, {static_cast<std::int32_t>(scratch / 4)});
            ops::inkling2_attention(q.view({D, Hq, T, B}), r.view({Dr, Hq, T, B}),
                                    sink.view({Hq, T, B}), L.relative_bias, kv, rows_pos,
                                    c_.extent(v.layer), part, c4, s,
                                    observe ? Tensor{} : gate.view({D, Hq, T, B}));
        }
        if (observe) {
            see("kqv_out-0", context);
            ops::sigmoid_mul(gate, context, s);
        }
        see("node_83", context);
        Tensor attn = P(kAttn);
        project(context, L.output, attn, work, s);
        see("node_84", attn);
        const bool start = v.layer % c_.block_size == 0;
        Tensor x         = start ? attn : P(kX);
        {
            Tensor a_rows   = attn.view({H, T, B});
            Tensor residual = cur.view({H, T, B});
            const bool add  = !start && !observe;
            Tensor to       = add ? x.view({H, T, B}) : a_rows;
            ops::inkling2_conv(a_rows, L.output_conv, Tensor(), 1, conv_at(v.slot, 2 * KV), to, s,
                               add ? &residual : nullptr);
        }
        see("ffn_inp-0", attn);

        // A block starts a new stream. Outside a block boundary the filter
        // writes the rounded sum directly, unless an observer needs the branch.
        if (start) {
            blocks.push_back(copy(cur, P(kBlocks + static_cast<std::int32_t>(blocks.size()))));
        } else if (observe) {
            copy(cur, x);
            ops::residual_add(attn, x, s);
        }

        // MoE.
        Tensor f = tmp(H);
        mix(request(blocks, x, L.ffn_query, std::span<Tensor>(&f, 1)));
        Tensor fn;
        if (messages) {
            Tensor pair = tmp(2 * H);
            ops::inkling2_norm_pair(f, msg[3], pair, s);
            const auto& ctrl = L.control[3];
            Tensor z = tmp(c_.gate_rank), gain = tmp(H), forget = tmp(H);
            project(pair, ctrl.down, z, work, s);
            if (ctrl.packed && ops::try_inkling2_control_update(
                                   z, ctrl.gain.weight, ctrl.forget.weight, ctrl.packed->weight, f,
                                   msg[3], gain, forget, work, s)) {
                fn = rms(gain, L.ffn_norm);
            } else {
                const auto c = control(f, msg[3], ctrl, pair, L.ffn_norm, z, true, gain, forget);
                fn           = tmp(H);
                if (!ops::try_inkling2_control_norm({&c, 1}, {&fn, 1}, c_.rms_norm_eps, s)) {
                    f = rounded(c);
                    ops::rmsnorm(f, L.ffn_norm, c_.rms_norm_eps, false, fn, s);
                }
            }
        } else
            fn = rms(f, L.ffn_norm);
        see("node_108", fn);
        Tensor y = tmp(H);
        // The next plane never aliases the current residual.
        stream     = cur.data == P(kCur0).data ? kCur1 : kCur0;
        Tensor out = P(stream);
        {
            auto moe_scope = work.scope();
            WorkspaceArena scratch(work.alloc_bytes(
                std::max<std::size_t>(ops::moe_workspace_bytes(L.moe, L.moe_config, n, n), 256)));
            Tensor residual = x.view({H, T, B}), to = out.view({H, T, B});
            const auto state = conv_at(v.slot, 2 * KV + H);
            if (observe) {
                ops::moe(fn, L.moe, L.moe_config, ops::MoeEpilogue::Store, y, scratch, s);
                see("ffn_moe_out-0", y);
                Tensor y_rows = y.view({H, T, B});
                ops::inkling2_conv(y_rows, L.ffn_conv, Tensor(), 1, state, to, s, &residual);
            } else {
                ops::inkling2_moe_conv(fn, L.moe, L.moe_config, y, scratch, L.ffn_conv, state,
                                       residual, to, s);
            }
        }
        cur = out;
        if (observe) {
            check(cudaStreamSynchronize(s), "observe");
            observe("l_out", visit_index, cur);
        }
        ++visit_index;
    }

    // Output: the depth mix of the blocks and the stream, then the final norm, every column.
    auto scope    = work.scope();
    Tensor mixed  = tmp(H);
    Tensor hidden = P(kHidden);
    mix(request(blocks, cur, W.output_query, std::span<Tensor>(&mixed, 1)));
    ops::rmsnorm(mixed, W.final_norm, c_.rms_norm_eps, false, hidden, s);
    give(visits_.size(), hidden);
    return hidden;
}

void Pass::head(DeviceArena& work, const Tensor& hidden, Tensor& logits, cudaStream_t s,
                const HeadRead& read) const {
    if (!read.project(hidden, logits, c_.softcap, work, s)) {
        project(hidden, model_.weights().output_head, logits, work, s);
    }
    ops::logit_softcap(logits, c_.softcap, s);
}

} // namespace ninferno::models::inkling2
