// NemoChonk (Mistral 5, #1608) bindings of models/nemotron_h: the converter's names
// (src/convert/nemochonk.cpp) to GdpWeights, MlpWeights, ShortcutMoe and the wide-residual ports.

#include "models/common/expert_cache.h"
#include "models/common/loading.h"
#include "models/nemotron_h/model.h"

#include "artifact/reader.h"
#include "core/weight_view.h"
#include "ninferno/ops/weight_input.h"

#include <algorithm>
#include <cstdint>
#include <array>
#include <cstdio>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninferno::models::nemotron_h {

using loading::Demands;
using loading::Id;

namespace {

struct PortIds {
    Id read = 0, write = 0, retention = 0;
};

struct ChonkIds {
    PortIds mixer, ffn;
    Id mixer_norm = 0, ffn_norm = 0;
    // GDP
    Id gdp_q = 0, gdp_k = 0, gdp_v = 0, gdp_beta = 0, gdp_decay = 0, gdp_gate = 0;
    Id conv = 0, a_log = 0, dt_bias = 0, out_norm = 0, gdp_out = 0;
    // Attention, and its DSA indexer
    Id query = 0, key = 0, value = 0, output = 0;
    Id ix_query = 0, ix_key = 0, ix_weights = 0, ix_key_norm = 0, ix_key_norm_bias = 0,
       ix_q_norm = 0, ix_q_norm_bias = 0;
    // Dense FFN
    Id mlp_up = 0, mlp_down = 0;
    // Shortcut MoE
    Id sc_read = 0, sc_norm = 0, gate = 0, selection_bias = 0, latent_down = 0, latent_norm = 0,
       latent_up = 0, shared_up = 0, shared_down = 0;
    std::vector<Id> up, down;
};

PortIds port(Demands& d, const std::string& p, std::uint64_t streams) {
    return {d.direct(p + "/read", {streams}, QType::FP32),
            d.direct(p + "/write", {streams}, QType::FP32),
            d.direct(p + "/retention", {streams}, QType::FP32)};
}

WidePort bind(const loading::Prepare& prepare, const PortIds& ids) {
    return {prepare.tensor(ids.read), prepare.tensor(ids.write), prepare.tensor(ids.retention)};
}

} // namespace

void Model::build_nemochonk(Model& model, const artifact::Reader& reader, DeviceContext* device,
                            ActivationProfile profile, const ExpertOffloadLoad& offload) {
    const auto& c  = model.config_;
    const auto h   = static_cast<std::uint64_t>(c.hidden_size);
    const auto v   = static_cast<std::uint64_t>(c.vocab_size);
    const auto d   = static_cast<std::uint64_t>(c.head_dim);
    const auto qr  = std::uint64_t(c.query_heads) * d;
    const auto kvr = std::uint64_t(c.kv_heads) * d;
    const auto& g  = c.gdp;
    const auto e   = static_cast<std::uint64_t>(c.moe.experts);
    const auto f   = static_cast<std::uint64_t>(c.moe.inter);
    const auto lat = static_cast<std::uint64_t>(c.moe.latent);
    const auto fs  = static_cast<std::uint64_t>(c.moe.shared_inter);
    const auto fm  = static_cast<std::uint64_t>(c.mlp_inter);
    const auto ns  = static_cast<std::uint64_t>(c.wide.streams);
    const auto hd  = static_cast<std::uint64_t>(g.heads);
    const auto experts_at =
        offload.mapped ? artifact::Residency::Mapped : artifact::Residency::Device;

    Demands demands(reader);
    const Id embedding  = demands.direct("text/token_embedding", {v, h}, std::nullopt);
    const Id head       = demands.matrix("text/output_head", {v, h}, "text/final_hidden");
    const Id final_norm = demands.direct("text/final_norm", {h}, QType::BF16);
    const Id readout    = demands.direct("text/readout", {ns}, QType::FP32);
    // The attention (and its indexer) and the shortcut MoE: the trunk's and the MTP head's.
    const auto demand_attention = [&](ChonkIds& l, const std::string& p) {
        const std::string in = p + "mixer_input";
        l.query              = demands.matrix(p + "attention/query", {qr, h}, in);
        l.key                = demands.matrix(p + "attention/key", {kvr, h}, in);
        l.value              = demands.matrix(p + "attention/value", {kvr, h}, in);
        l.output      = demands.matrix(p + "attention/output", {h, qr}, p + "attention/context");
        const auto ih = static_cast<std::uint64_t>(c.indexer_heads);
        const auto id = static_cast<std::uint64_t>(c.indexer_dim);
        l.ix_query    = demands.matrix(p + "indexer/query", {ih * id, h}, in);
        l.ix_key      = demands.matrix(p + "indexer/key", {id, h}, in);
        l.ix_weights  = demands.matrix(p + "indexer/weights", {ih, h}, in);
        l.ix_key_norm = demands.direct(p + "indexer/key_norm", {id}, QType::BF16);
        l.ix_key_norm_bias = demands.direct(p + "indexer/key_norm_bias", {id}, QType::BF16);
        l.ix_q_norm        = demands.direct(p + "indexer/query_input_norm", {h}, QType::BF16);
        l.ix_q_norm_bias   = demands.direct(p + "indexer/query_input_norm_bias", {h}, QType::BF16);
    };
    // Routed layers in order (the trunk's shortcut layers, then the MTP head's): the last
    // offload.file_layers of them stay in the file (#1574).
    const bool has_mtp = c.mtp_depth > 0 && demands.has("mtp/eh_proj");
    const auto routed_layers =
        static_cast<std::uint32_t>(std::count(c.shortcut_moe.begin(), c.shortcut_moe.end(), true)) +
        (has_mtp ? 1U : 0U);
    const std::uint32_t first_file =
        offload.file_layers < routed_layers ? routed_layers - offload.file_layers : 0U;
    std::uint32_t routed_index = 0;
    const auto demand_shortcut = [&](ChonkIds& l, const std::string& p, bool ports) {
        const auto at = offload.mapped && routed_index++ >= first_file ? artifact::Residency::Remote
                                                                       : experts_at;
        if (ports) {
            l.ffn     = port(demands, p + "ffn_port", ns);
            l.sc_read = demands.direct(p + "shortcut_read", {ns}, QType::FP32);
        }
        l.ffn_norm       = demands.direct(p + "ffn_norm", {h}, QType::BF16);
        l.sc_norm        = demands.direct(p + "shortcut_norm", {h}, QType::BF16);
        l.gate           = demands.matrix(p + "moe/router", {e, h}, p + "routed_input");
        l.selection_bias = demands.direct(p + "moe/selection_bias", {e}, QType::FP32);
        l.latent_down    = demands.matrix(p + "moe/latent_down", {lat, h}, p + "routed_input");
        l.latent_norm    = demands.direct(p + "moe/latent_norm", {lat}, QType::BF16);
        l.latent_up      = demands.matrix(p + "moe/latent_up", {h, lat}, p + "moe/latent_output");
        for (std::uint64_t x = 0; x < e; ++x) {
            const std::string ep = p + "moe/experts/" + std::to_string(x) + "/";
            l.up.push_back(demands.matrix(ep + "up", {f, lat}, p + "moe/latent", at));
            l.down.push_back(demands.matrix(ep + "down", {lat, f}, p + "moe/expert_product", at));
        }
        l.shared_up   = demands.matrix(p + "moe/shared_up", {fs, h}, p + "ffn_input");
        l.shared_down = demands.matrix(p + "moe/shared_down", {h, fs}, p + "moe/shared_product");
    };
    std::vector<ChonkIds> ids(c.layers);
    for (std::int32_t i = 0; i < c.layers; ++i) {
        const Block kind = c.blocks[i];
        if (kind == Block::Moe) { continue; } // the E half of a shortcut block
        const std::string p  = "text/layers/" + std::to_string(i) + "/";
        const std::string in = p + "mixer_input";
        auto& l              = ids[i];
        if (kind == Block::Mlp) {
            l.ffn      = port(demands, p + "ffn_port", ns);
            l.ffn_norm = demands.direct(p + "ffn_norm", {h}, QType::BF16);
            l.mlp_up   = demands.matrix(p + "mlp/up", {fm, h}, p + "ffn_input");
            l.mlp_down = demands.matrix(p + "mlp/down", {h, fm}, p + "mlp/product");
            continue;
        }
        l.mixer      = port(demands, p + "mixer_port", ns);
        l.mixer_norm = demands.direct(p + "mixer_norm", {h}, QType::BF16);
        if (kind == Block::Gdp) {
            l.gdp_q     = demands.matrix(p + "gdp/query", {std::uint64_t(g.q_rows()), h}, in);
            l.gdp_k     = demands.matrix(p + "gdp/key", {std::uint64_t(g.k_rows()), h}, in);
            l.gdp_v     = demands.matrix(p + "gdp/value", {std::uint64_t(g.v_rows()), h}, in);
            l.gdp_beta  = demands.matrix(p + "gdp/beta", {std::uint64_t(g.beta_rows()), h}, in);
            l.gdp_decay = demands.matrix(p + "gdp/decay", {hd, h}, in);
            l.gdp_gate  = demands.matrix(p + "gdp/gate", {std::uint64_t(g.gate_rows()), h}, in);
            l.conv    = demands.direct(p + "gdp/conv_weight", {std::uint64_t(g.conv_channels()), 4},
                                       QType::BF16);
            l.a_log   = demands.direct(p + "gdp/a_log", {hd}, QType::FP32);
            l.dt_bias = demands.direct(p + "gdp/dt_bias", {hd}, QType::FP32);
            l.out_norm =
                demands.direct(p + "gdp/output_norm", {std::uint64_t(g.gate_rows())}, QType::BF16);
            l.gdp_out = demands.matrix(p + "gdp/output", {h, std::uint64_t(g.gate_rows())},
                                       p + "gdp/gated");
        } else {
            demand_attention(l, p);
        }
        if (c.shortcut_moe[i]) { demand_shortcut(l, p, true); }
    }
    // The embedded MTP head (converter: the "mtp" component), when the artifact has it.
    ChonkIds mtp_ids;
    Id mtp_enorm = 0, mtp_hnorm = 0, mtp_eh = 0, mtp_final = 0;
    if (has_mtp) {
        const std::string p = "mtp/";
        mtp_enorm           = demands.direct(p + "embedding_norm", {h}, QType::BF16);
        mtp_hnorm           = demands.direct(p + "hidden_norm", {h}, QType::BF16);
        mtp_eh              = demands.matrix(p + "eh_proj", {h, 2 * h}, p + "fused");
        mtp_final           = demands.direct(p + "final_norm", {h}, QType::BF16);
        mtp_ids.mixer_norm  = demands.direct(p + "mixer_norm", {h}, QType::BF16);
        demand_attention(mtp_ids, p);
        demand_shortcut(mtp_ids, p, false);
    }
    // The conv taps of q, k and v as one [4, C] tensor: the convolution runs over the packed
    // projection's first C rows (q; k; v).
    model.backing_ = device != nullptr ? demands.materialize(*device) : demands.describe();
    auto& backing  = *model.backing_;
    const loading::Prepare prepare(demands, backing, profile == ActivationProfile::Artifact);
    auto& w           = model.weights_;
    w.token_embedding = native_weight(prepare.view(embedding));
    w.output_head     = prepare.projection(head);
    w.final_norm      = prepare.tensor(final_norm);
    w.readout         = prepare.tensor(readout);
    w.layers.resize(c.layers);
    // The identity router [I | 0]: E rows over the latent's width (ShortcutMoe::moe.router).
    if (lat < e) {
        throw std::invalid_argument("nemochonk: the latent must be at least the expert count");
    }
    if (device != nullptr) {
        model.identity_router_ = DeviceBuffer(e * lat * 2);
        std::vector<std::uint16_t> host(e * lat, 0);
        for (std::uint64_t r = 0; r < e; ++r) { host[r * lat + r] = 0x3F80; } // BF16 1.0
        model.identity_router_.copy_from_host(host.data(), host.size() * 2);
    }
    const auto bind_attention = [&](const ChonkIds& l) {
        AttentionWeights a;
        const std::array qkv{l.query, l.key, l.value};
        a.qkv = prepare.packed(qkv);
        if (!a.qkv) {
            a.query = prepare.projection(l.query);
            a.key   = prepare.projection(l.key);
            a.value = prepare.projection(l.value);
        }
        a.output = prepare.projection(l.output);
        return a;
    };
    const auto bind_indexer = [&](const ChonkIds& l) {
        return IndexerWeights{prepare.projection(l.ix_query),     prepare.projection(l.ix_key),
                              prepare.projection(l.ix_weights),   prepare.tensor(l.ix_key_norm),
                              prepare.tensor(l.ix_key_norm_bias), prepare.tensor(l.ix_q_norm),
                              prepare.tensor(l.ix_q_norm_bias)};
    };
    const auto bind_shortcut = [&](const ChonkIds& l, bool ports) {
        ShortcutMoe s;
        if (ports) { s.read = prepare.tensor(l.sc_read); }
        s.norm          = prepare.tensor(l.sc_norm);
        s.gate          = prepare.projection(l.gate);
        s.latent_down   = prepare.projection(l.latent_down);
        s.latent_norm   = prepare.tensor(l.latent_norm);
        s.latent_up     = prepare.projection(l.latent_up);
        s.shared_up     = prepare.projection(l.shared_up);
        s.shared_down   = prepare.projection(l.shared_down);
        const auto up   = prepare.packed(l.up);
        const auto down = prepare.packed(l.down);
        if (!up || !down) { throw std::runtime_error("an expert bank is not one complete parent"); }
        s.moe.gate_up        = up->weight;
        s.moe.down           = down->weight;
        s.moe.expert_policy  = loading::expert_policy(*up, *down);
        s.moe.selection_bias = prepare.tensor(l.selection_bias);
        // The router: the gate's BF16 form over the identity's bytes and the latent's width.
        Weight router = s.gate.weight;
        router.qtype  = QType::BF16;
        // A described model (no device, the plan without the weights) has no identity bytes: an
        // address never read, as loading::Demands::describe gives its views, so the MoE op's
        // capacity query sees a router (#1608: the plan fell back to its formula without one).
        void* const identity = device != nullptr
                                   ? model.identity_router_.p
                                   : reinterpret_cast<void*>(std::uintptr_t{0xFFFF} << 32);
        router.qdata         = identity;
        router.payload       = identity;
        router.payload_bytes = e * lat * 2;
        router.priced_bytes  = 0;
        router.n             = static_cast<std::int32_t>(e);
        router.k             = static_cast<std::int32_t>(lat);
        router.shape[0] = router.padded_shape[0] = static_cast<std::int32_t>(lat);
        router.shape[1] = router.padded_shape[1] = static_cast<std::int32_t>(e);
        router.scales                            = nullptr;
        s.moe.router                             = router;
        return s;
    };
    std::vector<ops::MoeWeights*> offloaded;
    std::uint32_t gdp_index = 0, attention_index = 0;
    for (std::int32_t i = 0; i < c.layers; ++i) {
        const auto& l = ids[i];
        auto& layer   = w.layers[i];
        layer.kind    = c.blocks[i];
        if (layer.kind == Block::Moe) { continue; }
        try {
            if (layer.kind == Block::Mlp) {
                layer.ffn_port = bind(prepare, l.ffn);
                layer.ffn_norm = prepare.tensor(l.ffn_norm);
                layer.mlp =
                    MlpWeights{prepare.projection(l.mlp_up), prepare.projection(l.mlp_down)};
                continue;
            }
            layer.mixer_port = bind(prepare, l.mixer);
            layer.norm       = prepare.tensor(l.mixer_norm);
            if (layer.kind == Block::Gdp) {
                layer.index = gdp_index++;
                GdpWeights m;
                const std::array packed{l.gdp_q,    l.gdp_k,     l.gdp_v,
                                        l.gdp_beta, l.gdp_decay, l.gdp_gate};
                if (auto joined = prepare.packed(packed)) {
                    m.in_proj = *std::move(joined);
                } else {
                    std::vector<ops::WeightInput> rows;
                    for (const Id id : packed) { rows.push_back(prepare.input(id)); }
                    m.in_proj = ops::prepare_segmented_projection_weights(rows);
                }
                // [C, 4] stored; the Op reads [4, C] (HF's conv1d.weight [C, 1, 4]).
                m.conv_weight = weight_tensor(prepare.view(l.conv), {4, g.conv_channels()});
                m.a_log       = prepare.tensor(l.a_log);
                m.dt_bias     = prepare.tensor(l.dt_bias);
                m.output_norm = prepare.tensor(l.out_norm);
                m.out_proj    = prepare.projection(l.gdp_out);
                layer.gdp     = std::move(m);
            } else {
                layer.index     = attention_index++;
                layer.attention = bind_attention(l);
                layer.indexer   = bind_indexer(l);
            }
            if (c.shortcut_moe[i]) {
                layer.ffn_port = bind(prepare, l.ffn);
                layer.ffn_norm = prepare.tensor(l.ffn_norm);
                layer.shortcut = bind_shortcut(l, true);
            }
        } catch (const std::exception& error) {
            throw std::runtime_error("text/layers/" + std::to_string(i) + ": " + error.what());
        }
    }
    for (auto& layer : w.layers) {
        if (layer.shortcut) { offloaded.push_back(&layer.shortcut->moe); }
    }
    if (has_mtp) {
        MtpWeights m;
        m.enorm             = prepare.tensor(mtp_enorm);
        m.hnorm             = prepare.tensor(mtp_hnorm);
        m.eh_proj           = prepare.projection(mtp_eh);
        m.final_norm        = prepare.tensor(mtp_final);
        m.attn_norm         = prepare.tensor(mtp_ids.mixer_norm);
        m.attention         = bind_attention(mtp_ids);
        m.indexer           = bind_indexer(mtp_ids);
        m.ffn_norm          = prepare.tensor(mtp_ids.ffn_norm);
        m.shortcut          = bind_shortcut(mtp_ids, false);
        m.rms_norm_eps      = c.rms_norm_eps;
        m.layer_norm_eps    = c.rms_norm_eps;
        model.embedded_mtp_ = std::move(m);
        offloaded.push_back(&model.embedded_mtp_->shortcut->moe);
    }
    model.offload_ = offload;
    if (device != nullptr) {
        model.side_ = std::unique_ptr<Model::SideBranch>(
            new Model::SideBranch{CudaStream(*device),
                                  CudaCompletionEvent(*device),
                                  CudaCompletionEvent(*device),
                                  CudaStream(*device),
                                  CudaCompletionEvent(*device),
                                  CudaCompletionEvent(*device),
                                  {CudaCompletionEvent(*device), CudaCompletionEvent(*device)}});
    }
    if (offload.mapped && device != nullptr) {
        model.expert_cache_ = std::make_unique<ExpertCache>(
            std::move(offloaded), std::size_t{offload.cache_mib} << 20, offload.cpu,
            &model.backing_->materialized, true, c.moe.op.relu2_clamp);
        std::fprintf(stderr, "expert cache | %s\n", model.expert_cache_->describe().c_str());
    }
}

} // namespace ninferno::models::nemotron_h
