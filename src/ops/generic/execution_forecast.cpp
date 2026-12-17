#include "ops/generic/execution_analysis.h"

#include "ops/generic/execution_transfer.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace ninferno::ops::route_analyzer {
namespace g = detail::generic;

ExecutionForecast execution_forecast(const ExecutionQuery& q, const Settings& settings,
                                     const ExecutionAnalysis& a) {
    // This is a forecast of the selected call only. Unselected schedules did not
    // enter the training set. They retain their independent physical estimates.
    ExecutionForecast result;
    result.ns = a.cost.ns;
    if (result.ns) result.method = "execution";
    if (!a.finite_launch_ns || !a.execution || !a.device.card) return result;
    const auto& c       = q.call;
    const auto& card    = *a.device.card;
    const auto route    = a.execution->resolved.executed;
    const double finite = std::round(*a.finite_launch_ns);
    if (!(finite > 0) || !std::isfinite(finite)) return result;
    if (!result.ns || finite != std::round(*result.ns)) {
        result.method = "finite_launch";
        result.ns     = finite;
    }
    const auto parent = std::int64_t(c.n) * (c.epilogue == g::Epilogue::SwiGlu ? 2 : 1);
    if (q.lab_timing || q.prefill || c.tokens > kMaxTokens ||
        (q.parent_rows && q.parent_rows != parent) || !a.cost.ns || !a.cold_weight_ns ||
        !(*a.cold_weight_ns > 0) || !(card.sms > 0) || a.execution->resolved.group_sums)
        return result;
    switch (c.qtype) {
    case QType::GGML_Q4_K:
    case QType::GGML_Q5_K:
    case QType::GGML_Q6_K:
    case QType::GGML_Q3_K:
    case QType::GGML_IQ4_XS:
    case QType::Q8_G32_FP16:
        break;
    default:
        return result;
    }

    // Only the five measured families have coefficients. Reference scales are
    // neutral for a feature that does not vary within a family.
    int rows = 16, columns = 8, warps = 4;
    const std::array<double, 42>* beta = nullptr;
    switch (route.family) {
    case g::Family::RegisterMma: {
        const auto s = g::rmma_schedule_info(route.schedule);
        // The Volta path substitutes HMMA or GEMV for a nominal RMMA schedule.
        if (s.cluster != 1 || card.cc == 70) return result;
        rows          = 16 * s.m_tiles * s.warps_m;
        columns       = 8 * s.n_tiles;
        warps         = s.warps_m * s.warps_k;
        result.family = "rmma";
        beta          = &transfer::rmma;
        break;
    }
    case g::Family::R8Mma: {
        const auto s  = g::r8_schedule_info(route.schedule);
        warps         = s.warps;
        rows          = warps * s.rows;
        columns       = 1;
        result.family = "r8";
        beta          = &transfer::r8;
        break;
    }
    case g::Family::W4a8Mma: {
        const auto s = g::w4a8_schedule_info(route.schedule);
        if (s.producers || !a.w4a8_finite_wave) return result;
        rows          = s.block_n / (c.epilogue == g::Epilogue::SwiGlu ? 2 : 1);
        columns       = s.block_m;
        result.family = "w4a8";
        beta          = &transfer::w4a8;
        break;
    }
    case g::Family::GgmlMmq:
        rows          = 128;
        columns       = a.cost.mmq_columns > 0 ? a.cost.mmq_columns : 8;
        result.family = "ggml_mmq";
        beta          = &transfer::ggml_mmq;
        break;
    case g::Family::GgmlVec:
        result.family = "ggml_vec";
        beta          = &transfer::ggml_vec;
        break;
    default:
        return result;
    }

    // Scaled log distances, cold-read fraction, fill and tile geometry. No
    // device IDs, model names, observations or exact problem keys at inference.
    const double t      = c.tokens;
    const double width  = std::log2(c.n / (16.0 * card.sms));
    const double depth  = std::clamp(std::log2(c.k / 2048.0), -2.0, 3.0);
    const double cold   = std::min(*a.cold_weight_ns / finite, 1.0);
    const double excess = std::log2(finite / *a.cold_weight_ns);
    const double passes = std::ceil(t / columns);
    // R8 loops over tokens inside a CTA. Neither a split-K MMQ grid nor a
    // ggml vector grid can be inferred from these tile dimensions.
    const double grid_passes = route.family == g::Family::R8Mma ? 1 : passes;
    const double rounds      = std::ceil(double(c.n) / rows) * grid_passes / card.sms;
    const double fill = route.family == g::Family::GgmlMmq || route.family == g::Family::GgmlVec
                            ? 0
                            : rounds / std::ceil(rounds);
    const double w    = std::log2(warps);
    const double m    = std::log2(rows) - 4;
    const double j    = std::log2(columns);
    const double q6   = c.qtype == QType::GGML_Q6_K;
    const double q3   = c.qtype == QType::GGML_Q3_K;
    // Nine interactions model sustained register-MMA throughput
    // beyond 16..64 row tiles per SM. They vanish on a small grid.
    const double large =
        route.family == g::Family::RegisterMma ? std::clamp((width - 4) / 2, 0.0, 1.0) : 0.0;
    // Normalize nominal DRAM throughput by the concurrent SM clocks. Bound
    // extrapolation on machines outside the one-octave reference interval.
    const auto octave   = [](double x) { return std::clamp(std::log2(x), -1.0, 1.0); };
    const double supply = octave(card.bus / (4 * card.clk * card.sms));
    const double clock  = octave(card.clk / 2.5);
    const double steps  = std::log2(t) / 3;
    result.inputs       = {1.,
                           cold - .6,
                           std::min(0., width) / 3,
                           std::clamp(width, 0., 4.) / 4,
                           std::max(0., width - 4) / 4,
                           std::min(0., depth),
                           std::max(0., depth) / 2,
                           steps,
                           std::max(0., .4 - cold) * 2,
                           std::max(0., cold - .7) * 3,
                           double(c.epilogue == g::Epilogue::SwiGlu),
                           double(c.epilogue == g::Epilogue::AddResidual),
                           q6,
                           double(c.qtype == QType::GGML_IQ4_XS),
                           double(c.qtype == QType::GGML_Q5_K),
                           q3,
                           double(settings.launch == LaunchMode::Stream),
                           fill,
                           w - 2,
                           j - 3,
                           m,
                           1 - t / (passes * columns),
                           std::max(0., excess - 1),
                           std::max(0., excess - 2),
                           std::log2(finite / *a.cost.ns),
                           m * large,
                           m * large * depth,
                           large * excess,
                           large,
                           large * depth,
                           large * q6,
                           large * q3,
                           large * j,
                           large * w,
                           supply,
                           clock,
                           supply * large,
                           clock * large,
                           supply * steps,
                           clock * steps,
                           supply * (j - 3),
                           clock * (j - 3)};
    const double correction =
        std::inner_product(result.inputs.begin(), result.inputs.end(), beta->begin(), 0.0);
    const double limit = std::log(1.6);
    result.ns          = finite * std::exp(std::clamp(correction, -limit, limit));
    result.method      = "transfer";
    return result;
}

} // namespace ninferno::ops::route_analyzer
