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

bool Pass::binds(const Bindings& bound, std::int32_t tokens) const {
    const auto slots = [&](std::size_t count) { return count == static_cast<std::size_t>(slots_); };
    if (bound.parts.empty()) {
        return bound.batch >= 1 && tokens % bound.batch == 0 && slots(bound.kv.size()) &&
               slots(bound.conv.size());
    }
    std::int64_t columns = 0;
    for (const PromptPart& part : bound.parts) {
        if (part.pieces.empty() || !slots(part.kv.size())) { return false; }
        for (const ConvPiece& piece : part.pieces) {
            if (piece.columns < 1 || !slots(piece.conv.size())) { return false; }
            columns += piece.columns;
        }
    }
    return columns == tokens && bound.batch == 1 && bound.stored.data == nullptr;
}

Tensor Pass::forward(DeviceArena& work, const Tensor& tokens, const Tensor& positions,
                     const Bindings& bound, cudaStream_t s, const speculation::FeatureTap* tap) {
    const std::int32_t n = tokens.ne[0], B = bound.batch;
    if (n < 1 || positions.ne[0] != n || !binds(bound, n)) {
        throw std::invalid_argument(
            "inkling2: a call takes T * B columns and a binding a visit slot");
    }
    if (tap != nullptr && (tap->slots.size() != visits_.size() + 1 || tap->lanes != nullptr ||
                           tap->sink.ne[1] != n)) {
        throw std::invalid_argument("inkling2: a tap names every visit and the final norm");
    }

    // What keeps a state runs a span of columns at a time: the whole call of B rows, or one prompt
    // of several. Its convolutions run by piece.
    struct Piece {
        std::span<const ops::Inkling2ConvState> conv;
        std::int32_t slot, first, columns; // columns of the call
    };

    struct Span {
        std::span<const ops::Gemma4KvLayer> kv;
        std::vector<Piece> pieces;
        std::int32_t first, columns, row_tokens; // T of its B rows
    };

    std::vector<Span> spans;
    if (bound.parts.empty()) { spans.push_back({bound.kv, {{bound.conv, 0, 0, n}}, 0, n, n / B}); }
    for (std::int32_t at = 0; const PromptPart& part : bound.parts) {
        Span span{part.kv, {}, at, 0, 0};
        for (const ConvPiece& piece : part.pieces) {
            span.pieces.push_back({piece.conv, piece.slot, at, piece.columns});
            at += piece.columns;
        }
        span.columns = span.row_tokens = at - span.first;
        spans.push_back(std::move(span));
    }
    const bool whole = spans.size() == 1 && spans.front().pieces.size() == 1;
    const auto H = c_.hidden_size, D = c_.head_dim, Hq = c_.query_heads, Hkv = c_.kv_heads,
               Dr = c_.rel_width;
    const auto KV = D * Hkv;
    const auto& W = model_.weights();
    using S             = StreamPlanes;
    constexpr int kAttn = S::kAttn, kX = S::kX;
    // The call's stream planes, in `work` for the call (the caller's scope frees them).
    const Tensor planes = work.alloc(DType::BF16, {H, n * (S::kBlocks + max_blocks_ + max_bank_)});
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
    // The slot's convolution state from channel `offset` on, for a piece of this call.
    const auto conv_at = [&](const Piece& piece, std::int32_t slot, std::int32_t offset) {
        ops::Inkling2ConvState st = piece.conv[static_cast<std::size_t>(slot)].from(offset);
        st.positions              = static_cast<const std::int32_t*>(positions.data) + piece.first;
        st.stored                 = static_cast<const std::int32_t*>(bound.stored.data);
        return st;
    };
    // run(piece) over a span's pieces. A later one's ring first takes the `channels` from `offset`
    // on of the ring that the one before it has just left.
    const auto by_piece = [&](const Span& span, std::int32_t slot, std::int32_t offset,
                              std::int32_t channels, const auto& run) {
        const Piece* before = nullptr;
        for (const Piece& piece : span.pieces) {
            if (before != nullptr) {
                const auto from = conv_at(*before, slot, offset), to = conv_at(piece, slot, offset);
                const auto ring = [](const ops::Inkling2ConvState& st, std::int32_t at) {
                    return static_cast<__nv_bfloat16*>(st.data) + st.slot_stride * at;
                };
                check(cudaMemcpy2DAsync(ring(to, piece.slot), std::size_t(to.stride) * 2,
                                        ring(from, before->slot), std::size_t(from.stride) * 2,
                                        std::size_t(channels) * 2, std::size_t(to.rows),
                                        cudaMemcpyDeviceToDevice, s),
                      "convolution history");
            }
            run(piece);
            before = &piece;
        }
    };
    // `rows` values a column of `t`, from column `first` on: [rows, T, B].
    const auto columns_of = [&](const Tensor& t, std::int32_t rows, std::int32_t first,
                                std::int32_t T) {
        const std::int32_t batch = bound.parts.empty() ? B : 1;
        return Tensor(static_cast<__nv_bfloat16*>(t.data) + std::size_t(first) * rows, DType::BF16,
                      {rows, T, batch});
    };
    // A static convolution of x [H, n] with its residual, span by span.
    const auto filter = [&](const Tensor& x, const Tensor& weight, std::int32_t slot,
                            std::int32_t offset, const Tensor& to, const Tensor* residual) {
        for (const Span& span : spans) {
            if (residual && span.pieces.size() >= 2 && span.pieces.size() <= 3) {
                ops::Inkling2Capture cuts[3]{};
                int count = 0;
                for (const Piece& piece : span.pieces) {
                    auto state = conv_at(piece, slot, offset);
                    if (!state.data || piece.slot < 0) {
                        count = 0;
                        break;
                    }
                    // The host and the device slot select the same ring.
                    state.data =
                        static_cast<__nv_bfloat16*>(state.data) + state.slot_stride * piece.slot;
                    state.slots   = nullptr;
                    cuts[count++] = {state, piece.columns};
                }
                Tensor result = columns_of(to, H, span.first, span.columns);
                if (ops::try_inkling2_capture_conv(
                        columns_of(x, H, span.first, span.columns), weight,
                        columns_of(*residual, H, span.first, span.columns),
                        {cuts, static_cast<std::size_t>(count)}, result, s))
                    continue;
            }
            by_piece(span, slot, offset, H, [&](const Piece& piece) {
                const std::int32_t T = whole ? span.row_tokens : piece.columns;
                const Tensor in      = columns_of(x, H, piece.first, T);
                Tensor out           = columns_of(to, H, piece.first, T), skip;
                if (residual != nullptr) { skip = columns_of(*residual, H, piece.first, T); }
                ops::inkling2_conv(in, weight, Tensor(), 1, conv_at(piece, slot, offset), out, s,
                                   residual != nullptr ? &skip : nullptr);
            });
        }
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
    // The first visit opens a block, including with no loop prelude.
    std::int32_t stream = S::kBlocks;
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
                prelude        = cur;
                prelude_blocks = blocks;
            } else {
                // The opening block already holds prelude. Only the
                // subsequent blocks are keys in the previous pass's bank.
                bank.assign(blocks.begin() + static_cast<std::ptrdiff_t>(prelude_blocks.size() + 1),
                            blocks.end());
                bank_out = cur;
                stream   = S::kBlocks + c_.core_start / c_.block_size;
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
        const bool stores =
            !observe && D == 128 && Dr == 16 && Hkv >= 2 && Hkv <= 16; // the prepare may
        Tensor context = tmp(Hq * D), ktaps, vtaps;
        bool joint_kv  = false;
        if (Hkv == 8 && D == 128 && spans.size() >= 4 && spans.size() <= 8) {
            ops::Inkling2KvPrompt rows[8]{};
            std::size_t count = 0;
            for (const auto& span : spans) {
                if (span.pieces.size() != 1 || span.columns < 8 || span.columns > 128) break;
                rows[count++] = {conv_at(span.pieces.front(), v.slot, 0), span.columns};
            }
            if (count == spans.size()) {
                if (full) {
                    ktaps = tmp(Hkv * c_.conv_taps);
                    vtaps = tmp(Hkv * c_.conv_taps);
                    project(hk, L.key_taps, ktaps, work, s);
                    project(hv, L.value_taps, vtaps, work, s);
                }
                joint_kv = ops::try_inkling2_joint_kv(k, L.key_conv, ktaps, vv, L.value_conv, vtaps,
                                                      {rows, count}, s);
            }
        }
        for (const Span& span : spans) {
            const std::int32_t m = span.columns, T = span.row_tokens, batch = m / T;
            // The span's columns of t, [width, heads, m].
            const auto of = [&](const Tensor& t, std::int32_t width, std::int32_t heads) {
                return Tensor(static_cast<__nv_bfloat16*>(t.data) +
                                  std::size_t(span.first) * width * heads,
                              DType::BF16, {width, heads, m});
            };
            Tensor q3 = of(q, D, Hq), k3 = of(k, D, Hkv), v3 = of(vv, D, Hkv), r3 = of(r, Dr, Hq);
            const Tensor at              = positions.slice(0, span.first, m);
            const ops::Gemma4KvLayer& kv = span.kv[static_cast<std::size_t>(v.slot)];
            // Only the observer sees the prepared K/V columns in the frame.
            // Keep the short call's in-place prepare and the filter fusion.
            const bool append = stores && kv.k.dtype == DType::BF16;
            const ops::Inkling2PrepareParams prep{
                c_.qk_clip,         c_.rel_clip, c_.rms_norm_eps,        c_.log_scale_alpha,
                c_.log_scale_floor, full,        append ? &kv : nullptr, T};
            const Piece& all = span.pieces.front();
            if (joint_kv) {
                ops::inkling2_attention_prepare(q3, k3, v3, r3, L.query_clip, L.relative_clip, at,
                                                prep, s);
            } else if (span.pieces.size() > 1 ||
                       !ops::try_inkling2_conv_prepare(
                           q3, k3, v3, r3, L.query_clip, L.relative_clip, at, prep, T, L.key_conv,
                           L.value_conv, conv_at(all, v.slot, 0), conv_at(all, v.slot, KV), s)) {
                if (full && ktaps.data == nullptr) {
                    ktaps = tmp(Hkv * c_.conv_taps), vtaps = tmp(Hkv * c_.conv_taps);
                    project(hk, L.key_taps, ktaps, work, s);
                    project(hv, L.value_taps, vtaps, work, s);
                }
                if (append && m > 128 && span.pieces.size() == 1 && T >= 129 && m <= 65535 &&
                    Hq % 4 == 0) {
                    const auto taps = [&](const Tensor& x) {
                        return full ? columns_of(x, Hkv * c_.conv_taps, span.first, T) : Tensor();
                    };
                    ops::inkling2_filter_to_cache(q3, k3, v3, r3, L.query_clip, L.relative_clip, at,
                                                  prep, L.key_conv, L.value_conv, taps(ktaps),
                                                  taps(vtaps), conv_at(all, v.slot, 0),
                                                  conv_at(all, v.slot, KV), s);
                } else {
                    by_piece(span, v.slot, 0, 2 * KV, [&](const Piece& piece) {
                        const std::int32_t rows = whole ? T : piece.columns;
                        const auto taps         = [&](const Tensor& t) {
                            return full ? columns_of(t, Hkv * c_.conv_taps, piece.first, rows)
                                                : Tensor();
                        };
                        Tensor k_rows = columns_of(k, KV, piece.first, rows),
                               v_rows = columns_of(vv, KV, piece.first, rows);
                        ops::inkling2_conv_pair(k_rows, L.key_conv, taps(ktaps),
                                                conv_at(piece, v.slot, 0), v_rows, L.value_conv,
                                                taps(vtaps), conv_at(piece, v.slot, KV), Hkv, s);
                    });
                    if (append && m > 128) {
                        ops::inkling2_prepare_to_cache(q3, k3, v3, r3, L.query_clip,
                                                       L.relative_clip, at, prep, s);
                    } else {
                        ops::inkling2_attention_prepare(q3, k3, v3, r3, L.query_clip,
                                                        L.relative_clip, at, prep, s);
                    }
                }
            }
            const Tensor rows_pos = at.view({T, batch});
            if (!append)
                ops::gemma4_kv_append(k3.view({D, Hkv, T, batch}), v3.view({D, Hkv, T, batch}),
                                      rows_pos, kv, s);
            Tensor out                = of(context, D, Hq).view({D, Hq, T, batch});
            auto attention_scope      = work.scope();
            const std::size_t scratch = ops::inkling2_attention_scratch_bytes(Hq, Hkv, m);
            const Tensor part =
                scratch == 0 ? Tensor{}
                             : work.alloc(DType::FP32, {static_cast<std::int32_t>(scratch / 4)});
            const Tensor own_gate = of(gate, D, Hq).view({D, Hq, T, batch});
            ops::inkling2_attention(q3.view({D, Hq, T, batch}), r3.view({Dr, Hq, T, batch}),
                                    of(sink, Hq, 1).view({Hq, T, batch}), L.relative_bias, kv,
                                    rows_pos, c_.extent(v.layer), part, out, s,
                                    observe ? Tensor{} : own_gate);
        }
        see("Qcur-0", q);
        see("Kcur-0", k);
        see("Vcur-0", vv);
        see("Rcur-0", r);
        if (observe) {
            see("kqv_out-0", context);
            ops::sigmoid_mul(gate, context, s);
        }
        see("node_83", context);
        Tensor attn = P(kAttn);
        project(context, L.output, attn, work, s);
        see("node_84", attn);
        const bool start = v.layer % c_.block_size == 0;
        // A new block never reads the old kX. Keep attn immutable
        // so every time strip can fetch its preceding three samples.
        const bool split =
            start && !observe && whole &&
            ops::inkling2_conv_tiles(H, spans.front().row_tokens, n / spans.front().row_tokens);
        Tensor x         = start && !split ? attn : P(kX);
        const bool add   = !start && !observe;
        filter(attn, L.output_conv, v.slot, 2 * KV, add || split ? x : attn, add ? &cur : nullptr);
        see("ffn_inp-0", attn);

        // A block starts a new stream. Outside a block boundary the filter
        // writes the rounded sum directly, unless an observer needs the branch.
        if (start) {
            blocks.push_back(cur);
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
        stream     = S::output(c_, v, stream);
        Tensor out = P(stream);
        {
            auto moe_scope = work.scope();
            WorkspaceArena scratch(work.alloc_bytes(
                std::max<std::size_t>(ops::moe_workspace_bytes(L.moe, L.moe_config, n, n), 256)));
            if (observe || !whole) {
                ops::moe(fn, L.moe, L.moe_config, ops::MoeEpilogue::Store, y, scratch, s);
                see("ffn_moe_out-0", y);
                filter(y, L.ffn_conv, v.slot, 2 * KV + H, out, &x);
            } else {
                const Span& all = spans.front();
                const auto rows = all.row_tokens;
                Tensor residual = columns_of(x, H, 0, rows), to = columns_of(out, H, 0, rows);
                ops::inkling2_moe_conv(fn, L.moe, L.moe_config, y, scratch, L.ffn_conv,
                                       conv_at(all.pieces.front(), v.slot, 2 * KV + H), residual,
                                       to, s);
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
    Tensor hidden = P(S::kHidden);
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
