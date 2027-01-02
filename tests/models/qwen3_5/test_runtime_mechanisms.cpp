#include "core/layout.h"
#include "models/qwen3_5/state/decoder_state.h"
#include "models/qwen3_5/program/speculative/mtp_alignment.h"
#include "models/qwen3_5/program/round_buffers.h"
#include "models/qwen3_5/program/vision_control.h"

#include "models/qwen3_5/program/prefix_identity.h"
#include "models/qwen3_5/program/planning/neutral_frontier.h"
#include "models/qwen3_5/program/planning/prefill_exact.h"
#include "models/qwen3_5/program/planning/rebuild_work.h"
#include "models/qwen3_5/program/lent_prompt.h"
#include "models/qwen3_5/program/planning/prefill_unit.h"
#include "models/qwen3_5/execution/prefill_calls.h"
#include "models/qwen3_5/program/planning/graph_profiles.h"
#include "ops/softmax_attention/sliding_window/launch.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace q36 = ninferno::models::qwen3_5;
namespace m   = ninferno::models;

int failures = 0;

void expect(bool condition, std::string_view message) {
    if (condition) { return; }
    ++failures;
    std::cerr << "FAIL: " << message << '\n';
}

q36::DecoderStateSpec decoder_spec(ninferno::KvCacheStorage storage, bool mtp) {
    return q36::DecoderStateSpec{
        .full_attention_layers     = 2,
        .mtp_layers                = 1,
        .capacity                  = 129,
        .kv_heads                  = 2,
        .attention_head_dim        = 256,
        .kv_storage                = storage,
        .enable_mtp                = mtp,
        .text_physical_page_groups = 5,
        .mtp_physical_page_groups  = mtp ? 4U : 0U,
    };
}

void test_decoder_layout() {
    ninferno::LayoutBuilder bf16_builder;
    const q36::DecoderStateLayout bf16 = q36::plan_decoder_state(
        bf16_builder, decoder_spec(ninferno::KvCacheStorage::BFloat16, false));
    (void)bf16_builder.finish(256);
    expect(bf16.text_kv.pages.planes.size() == 4, "BF16 Text KV has K/V planes per layer");
    expect(bf16.text_kv.pages.spec.page_group_count == 5 &&
               bf16.text_kv.execution_tables.spec.logical_page_capacity == 3 &&
               bf16.text_kv.execution_tables.spec.table_rows == 1,
           "Text KV separates five physical pages from three logical pages");
    expect(bf16.text_kv.pages.planes[0].geometry.dtype == ninferno::DType::BF16 &&
               bf16.text_kv.pages.planes[1].geometry.dtype == ninferno::DType::FP16 &&
               bf16.text_kv.pages.planes[2].geometry.dtype == ninferno::DType::BF16 &&
               bf16.text_kv.pages.planes[3].geometry.dtype == ninferno::DType::FP16,
           "BF16 KV has BF16 K and FP16 V without scale planes");
    expect(!bf16.mtp_kv.has_value(), "disabled MTP omits KV storage");
    expect(bf16.kv_payload_bytes() == bf16.text_kv.payload_bytes(), "BF16 KV payload accounting");

    ninferno::LayoutBuilder int8_builder;
    const q36::DecoderStateLayout int8 = q36::plan_decoder_state(
        int8_builder, decoder_spec(ninferno::KvCacheStorage::Int8Group64, true));
    (void)int8_builder.finish(256);
    expect(int8.text_kv.pages.planes.size() == 8 &&
               int8.text_kv.pages.planes[2].geometry.dtype == ninferno::DType::FP16 &&
               int8.text_kv.pages.planes[3].geometry.dtype == ninferno::DType::FP16,
           "INT8 Text KV has code and scale planes per layer");
    expect(int8.mtp_kv.has_value() && int8.mtp_kv->layers == 1 &&
               int8.mtp_kv->pages.planes.size() == 4 &&
               int8.mtp_kv->pages.spec.page_group_count == 4 &&
               int8.mtp_kv->execution_tables.spec.logical_page_capacity == 3,
           "enabled MTP has one paged KV layer");
    expect(int8.mtp_kv && int8.mtp_kv->pages.planes[2].geometry.dtype == ninferno::DType::FP16 &&
               int8.mtp_kv->pages.planes[3].geometry.dtype == ninferno::DType::FP16,
           "INT8 MTP KV has scale planes");
    expect(int8.kv_payload_bytes() == int8.text_kv.payload_bytes() + int8.mtp_kv->payload_bytes(),
           "INT8 Text/MTP KV payload accounting");

    q36::DecoderStateSpec fp8_spec = decoder_spec(ninferno::KvCacheStorage::Fp8E4M3Row256, true);
    ninferno::LayoutBuilder fp8_builder;
    const q36::DecoderStateLayout fp8 = q36::plan_decoder_state(fp8_builder, fp8_spec);
    (void)fp8_builder.finish(256);
    expect(fp8.text_kv.pages.planes.size() == 8 &&
               fp8.text_kv.pages.planes[0].geometry.dtype == ninferno::DType::FP8_E4M3FN &&
               fp8.text_kv.pages.planes[2].geometry.dtype == ninferno::DType::FP16 &&
               fp8.text_kv.pages.planes[2].geometry.leading_extent == 1,
           "FP8 Text KV has row-scaled code and scale planes per layer");
    expect(fp8.mtp_kv && fp8.mtp_kv->pages.planes.size() == 4 &&
               fp8.mtp_kv->pages.planes[0].geometry.dtype == ninferno::DType::FP8_E4M3FN &&
               fp8.mtp_kv->pages.planes[2].geometry.leading_extent == 1,
           "FP8 MTP KV has row-scaled code and scale planes");
    expect(fp8.kv_payload_bytes() == fp8.text_kv.payload_bytes() + fp8.mtp_kv->payload_bytes(),
           "FP8 Text/MTP KV payload accounting");

    ninferno::LayoutBuilder nvfp4_builder;
    const q36::DecoderStateLayout nvfp4 = q36::plan_decoder_state(
        nvfp4_builder, decoder_spec(ninferno::KvCacheStorage::Nvfp4Group16, true));
    (void)nvfp4_builder.finish(256);
    expect(nvfp4.text_kv.pages.planes.size() == 8 &&
               nvfp4.text_kv.pages.planes[0].geometry.dtype == ninferno::DType::U8 &&
               nvfp4.text_kv.pages.planes[0].geometry.leading_extent == 128 &&
               nvfp4.text_kv.pages.planes[2].geometry.dtype == ninferno::DType::U8 &&
               nvfp4.text_kv.pages.planes[2].geometry.leading_extent == 16,
           "NVFP4 Text KV has packed E2M1 code and E4M3 scale planes");
    constexpr std::size_t nvfp4_vector_bytes = 128 + 16;
    constexpr std::size_t text_vectors       = 2ULL * 5ULL * 64ULL * 2ULL;
    constexpr std::size_t mtp_vectors        = 1ULL * 4ULL * 64ULL * 2ULL;
    expect(nvfp4.text_kv.payload_bytes() == 2ULL * nvfp4_vector_bytes * text_vectors &&
               nvfp4.mtp_kv &&
               nvfp4.mtp_kv->payload_bytes() == 2ULL * nvfp4_vector_bytes * mtp_vectors,
           "NVFP4 Text/MTP physical payload bytes");

    ninferno::LayoutBuilder k8v4_builder;
    const q36::DecoderStateLayout k8v4 = q36::plan_decoder_state(
        k8v4_builder, decoder_spec(ninferno::KvCacheStorage::Fp8KeyNvfp4Value, true));
    (void)k8v4_builder.finish(256);
    expect(k8v4.text_kv.pages.planes.size() == 8 &&
               k8v4.text_kv.pages.planes[0].geometry.dtype == ninferno::DType::FP8_E4M3FN &&
               k8v4.text_kv.pages.planes[0].geometry.leading_extent == 256 &&
               k8v4.text_kv.pages.planes[1].geometry.dtype == ninferno::DType::U8 &&
               k8v4.text_kv.pages.planes[1].geometry.leading_extent == 128 &&
               k8v4.text_kv.pages.planes[2].geometry.dtype == ninferno::DType::FP16 &&
               k8v4.text_kv.pages.planes[2].geometry.leading_extent == 1 &&
               k8v4.text_kv.pages.planes[3].geometry.dtype == ninferno::DType::U8 &&
               k8v4.text_kv.pages.planes[3].geometry.leading_extent == 16,
           "K8V4 Text KV preserves independent key/value code and scale geometry");
    constexpr std::size_t k8_vector_bytes = 256 + 2;
    constexpr std::size_t v4_vector_bytes = 128 + 16;
    expect(k8v4.text_kv.payload_bytes() == (k8_vector_bytes + v4_vector_bytes) * text_vectors &&
               k8v4.mtp_kv &&
               k8v4.mtp_kv->payload_bytes() == (k8_vector_bytes + v4_vector_bytes) * mtp_vectors,
           "K8V4 Text/MTP asymmetric physical payload bytes");
}

void test_round_layout() {
    ninferno::LayoutBuilder builder;
    q36::RoundStateLayout round = q36::begin_round_state_layout(
        builder, q36::RoundStateSpec{.hidden         = 32,
                                     .output_rows    = 128,
                                     .batch_capacity = 2,
                                     .draft_window   = 5,
                                     .columns        = 12,
                                     .backend        = ninferno::SpeculativeBackend::Mtp});
    const ninferno::TensorRegion exact_prefill =
        builder.add_tensor(ninferno::DType::BF16, {32, 16}, 256, "exact prefill hidden");
    q36::complete_round_state_layout(builder, round);
    (void)builder.finish(256);
    expect(round.complete, "round layout completes");
    expect(round.logits.shape[0] == 128 && round.logits.shape[1] == 1, "round logits shape");
    expect(round.mtp.has_value() && round.mtp->draft_tokens.shape[0] == 5 &&
               round.mtp->target_input_ids.shape[0] == 6,
           "MTP prefill scratch shapes");
    expect(round.logits.region.offset < exact_prefill.region.offset &&
               exact_prefill.region.offset < round.mtp->draft_tokens.region.offset,
           "exact prefill extension retains established round-region order");
    expect(round.mtp.has_value() && round.mtp->position.shape[0] == 1,
           "MTP prefill scratch is explicit");
    expect(round.mtp_decode.has_value() && round.mtp_decode->alignment_ids.shape[0] == 12 &&
               round.mtp_decode->target_logits.shape[1] == 12,
           "MTP decode frame is explicit");
    // Two requests that verify five drafts each may have drafted chains of any depth (#2275).
    expect(round.mtp_decode->ar_positions.shape[0] ==
               2 * static_cast<std::int32_t>(q36::kMtpDecodeMaximumDrafts - 1U),
           "the steps of the deepest chain fit for every row");

    ninferno::LayoutBuilder speculative_builder;
    q36::RoundStateLayout dflash = q36::begin_round_state_layout(
        speculative_builder, q36::RoundStateSpec{.hidden       = 32,
                                                 .output_rows  = 128,
                                                 .draft_window = 15,
                                                 .columns      = 16,
                                                 .backend = ninferno::SpeculativeBackend::DFlash});
    q36::complete_round_state_layout(speculative_builder, dflash);
    (void)speculative_builder.finish(256);
    expect(dflash.logits.shape[1] == 1 && dflash.dflash_prefill.has_value() &&
               dflash.dflash_prefill->local_append_count.shape[0] == 1 &&
               dflash.dflash_decode.has_value() &&
               dflash.dflash_decode->draft_tokens.shape[0] == 16,
           "K=15 DFlash storage is backend-owned");
    expect(!dflash.mtp.has_value() && !dflash.mtp_decode.has_value(),
           "DFlash layout does not allocate MTP storage");

    ninferno::LayoutBuilder scoring_builder;
    auto scoring = q36::begin_round_state_layout(
        scoring_builder, {.hidden = 32, .output_rows = 128, .causal_scoring = true});
    q36::complete_round_state_layout(scoring_builder, scoring);
    expect(scoring.rope_delta.region.bytes != 0 && scoring.text_kv_table_row.region.bytes != 0,
           "scoring keeps its Text prefill controls");
    expect(!scoring.ordinary && !scoring.mtp_decode && !scoring.dflash_decode &&
               scoring.token.region.bytes == 0 && scoring.logits.region.bytes == 0,
           "scoring does not reserve generation frames or sampled output");
}

void test_mtp_alignment() {
    const std::vector<std::int32_t> scatter{2, 4, 7};
    const q36::MtpAlignmentWindow first = q36::plan_mtp_alignment_window(8, 0, 4);
    expect(first.hidden_begin == 0 && first.position_begin == 0 &&
               first.shifted_embedding_begin == 1 && first.columns == 4 &&
               !first.final_column_uses_generated_token,
           "non-final MTP alignment window");
    const q36::MtpVisualOverlap first_visual = q36::shifted_visual_overlap(scatter, 8, first);
    expect(first_visual.source_begin == 0 &&
               first_visual.destination_columns == std::vector<std::int32_t>({1, 3}),
           "non-final shifted visual overlap");

    const q36::MtpAlignmentWindow final = q36::plan_mtp_alignment_window(8, 4, 4);
    expect(final.shifted_embedding_begin == 5 && final.final_column_uses_generated_token,
           "final MTP alignment window");
    const q36::MtpVisualOverlap final_visual = q36::shifted_visual_overlap(scatter, 8, final);
    expect(final_visual.source_begin == 2 &&
               final_visual.destination_columns == std::vector<std::int32_t>({2}),
           "final shifted visual overlap excludes generated-token column");
}

void test_vision_control() {
    q36::PreparedPromptData prompt;
    prompt.token_ids.resize(7);
    prompt.token_types           = {0, static_cast<std::uint8_t>(q36::PromptModality::Image),
                                    0, static_cast<std::uint8_t>(q36::PromptModality::Video),
                                    0, static_cast<std::uint8_t>(q36::PromptModality::Video),
                                    0};
    prompt.prepare.media_items   = 2;
    prompt.prepare.raw_patches   = 12;
    prompt.prepare.vision_tokens = 3;
    prompt.vision_items          = {
        q36::VisionItem{.modality    = q36::PromptModality::Image,
                                 .grid        = {.temporal = 1, .height = 2, .width = 2},
                                 .patch_begin = 0,
                                 .patch_count = 4,
                                 .token_spans = {{.begin = 1, .count = 1}}},
        q36::VisionItem{.modality    = q36::PromptModality::Video,
                                 .grid        = {.temporal = 2, .height = 2, .width = 2},
                                 .patch_begin = 4,
                                 .patch_count = 8,
                                 .token_spans = {{.begin = 3, .count = 1}, {.begin = 5, .count = 1}}},
    };

    const q36::VisionControlPlan plan =
        q36::plan_vision_control(prompt, {.spatial_merge_size = 2, .position_grid_side = 48});
    const q36::VisionControl control = q36::build_vision_control(prompt, plan, 0);
    expect(control.items.size() == 2, "Vision per-item control count");
    expect(control.items[0].patch_begin == 0 && control.items[0].patch_count == 4 &&
               control.items[0].merged_count == 1 && control.items[0].segment_length == 4 &&
               control.items[0].segment_count == 1 &&
               control.items[0].scatter_indices == std::vector<std::int32_t>({1}) &&
               control.items[0].position_ids.size() == 8 &&
               control.items[0].position_table_indices.size() == 16 &&
               control.items[0].position_table_weights.size() == 16,
           "image item control offsets");
    expect(control.items[1].patch_begin == 4 && control.items[1].patch_count == 8 &&
               control.items[1].merged_count == 2 && control.items[1].segment_length == 4 &&
               control.items[1].segment_count == 2 &&
               control.items[1].scatter_indices == std::vector<std::int32_t>({3, 5}) &&
               control.items[1].position_ids.size() == 16 &&
               control.items[1].position_table_indices.size() == 32 &&
               control.items[1].position_table_weights.size() == 32,
           "video item control offsets");

    const q36::VisionControl suffix = q36::build_vision_control(prompt, plan, 1);
    expect(suffix.prepared_item_begin == 1 && suffix.items.size() == 1 &&
               suffix.items[0].patch_begin == control.items[1].patch_begin &&
               suffix.items[0].scatter_indices == control.items[1].scatter_indices &&
               suffix.items[0].position_ids == control.items[1].position_ids,
           "Vision suffix control contents");
}

q36::PreparedPromptData identity_prompt(std::uint8_t digest_byte = 1) {
    q36::PreparedPromptData prompt;
    prompt.token_ids   = {10, 248056, 248056, 11};
    prompt.token_types = {0, static_cast<std::uint8_t>(q36::PromptModality::Image),
                          static_cast<std::uint8_t>(q36::PromptModality::Image), 0};
    prompt.positions   = {0, 1, 1, 3, 0, 1, 1, 3, 0, 1, 2, 3};
    prompt.rope_delta  = 0;
    q36::VisionItem item{.modality    = q36::PromptModality::Image,
                         .grid        = {.temporal = 1, .height = 2, .width = 4},
                         .patch_begin = 0,
                         .patch_count = 8,
                         .token_spans = {{.begin = 1, .count = 2}}};
    item.content_digest.fill(digest_byte);
    prompt.vision_items.push_back(std::move(item));
    return prompt;
}

void append_text_token(q36::PreparedPromptData& prompt, ninferno::TokenId token,
                       std::int32_t position) {
    const std::size_t old_tokens = prompt.token_ids.size();
    std::vector<std::int32_t> positions;
    positions.reserve(3 * (old_tokens + 1));
    for (std::size_t axis = 0; axis < 3; ++axis) {
        const auto begin =
            prompt.positions.begin() + static_cast<std::ptrdiff_t>(axis * old_tokens);
        positions.insert(positions.end(), begin, begin + static_cast<std::ptrdiff_t>(old_tokens));
        positions.push_back(position);
    }
    prompt.token_ids.push_back(token);
    prompt.token_types.push_back(0);
    prompt.positions = std::move(positions);
}

void test_prefix_identity() {
    q36::PreparedPromptData original    = identity_prompt();
    std::vector<ninferno::TokenId> ledger = original.token_ids;
    q36::detail::ResidentPrefixIdentity resident;
    q36::detail::PrefixShortlistDigests digests;
    resident.reserve(16);
    resident.assign(original);
    digests.reserve(16);
    digests.assign(original);

    expect(q36::detail::prefix_matches(original, ledger, resident, original.token_ids.size()),
           "identical multimodal prefix identity");

    q36::PreparedPromptData changed_media = identity_prompt(2);
    expect(!q36::detail::prefix_matches(changed_media, ledger, resident,
                                        changed_media.token_ids.size()),
           "different media content must not reuse placeholder tokens");
    expect(q36::detail::prefix_matches(changed_media, ledger, resident, 1),
           "media wholly after the frontier does not affect prefix identity");
    expect(!q36::detail::prefix_matches(original, ledger, resident, 2),
           "frontier must not divide one Vision item");

    q36::PreparedPromptData changed_position = identity_prompt();
    changed_position.positions[0] += 1;
    expect(!q36::detail::prefix_matches(changed_position, ledger, resident,
                                        changed_position.token_ids.size()),
           "different MRoPE positions must not reuse resident state");

    q36::PreparedPromptData changed_decomposition              = identity_prompt();
    changed_decomposition.identity.rewrite_execution_frontiers = {1};
    expect(!q36::detail::prefix_matches(changed_decomposition, ledger, resident,
                                        changed_decomposition.token_ids.size()),
           "different GDN execution decomposition must not reuse resident state");
    changed_decomposition.identity.rewrite_execution_frontiers = {4};
    expect(q36::detail::prefix_matches(changed_decomposition, ledger, resident, 3),
           "execution decomposition wholly after the frontier changed prefix identity");

    q36::PreparedPromptData resident_future              = identity_prompt();
    resident_future.identity.rewrite_execution_frontiers = {1, 4};
    q36::detail::ResidentPrefixIdentity resident_with_future;
    resident_with_future.assign(resident_future);
    q36::PreparedPromptData incoming_future              = identity_prompt();
    incoming_future.identity.rewrite_execution_frontiers = {1, 3};
    expect(q36::detail::prefix_matches(incoming_future, ledger, resident_with_future, 1),
           "resident execution decomposition after the frontier changed prefix identity");
    expect(!q36::detail::prefix_matches(incoming_future, ledger, resident_with_future, 3),
           "different execution decomposition inside the frontier reused resident state");

    q36::detail::PrefixShortlistDigests future_digest;
    future_digest.assign(resident_future);
    q36::detail::PrefixShortlistDigests incoming_digest;
    incoming_digest.assign(incoming_future);
    expect(future_digest.at(1) == incoming_digest.at(1),
           "future execution boundaries changed an earlier content shortlist");
    expect(future_digest.at(3) != incoming_digest.at(3),
           "different in-prefix execution boundaries shared a shortlist digest");

    resident.append_generated(1, original.rope_delta);
    ledger.push_back(12);
    const std::array<ninferno::TokenId, 1> generated{12};
    digests.append_generated(generated, original.rope_delta);
    append_text_token(original, 12, 4);
    q36::detail::PrefixShortlistDigests rebuilt;
    rebuilt.assign(original);
    expect(digests.at(ledger.size()) == rebuilt.at(ledger.size()),
           "incremental generated-token shortlist diverged from a full rebuild");
    expect(q36::detail::prefix_matches(original, ledger, resident, ledger.size()),
           "generated multimodal continuation identity");

    q36::PreparedPromptData accepted_rebuild = identity_prompt();
    const std::array<ninferno::TokenId, 3> proposed{20, 21, 22};
    const std::span<const ninferno::TokenId> accepted(proposed.data(), 2);
    std::vector<ninferno::TokenId> accepted_ledger = accepted_rebuild.token_ids;
    accepted_ledger.insert(accepted_ledger.end(), accepted.begin(), accepted.end());
    q36::detail::ResidentPrefixIdentity accepted_resident;
    q36::detail::PrefixShortlistDigests accepted_digests;
    accepted_resident.assign(accepted_rebuild);
    accepted_digests.assign(accepted_rebuild);
    accepted_resident.append_generated(accepted.size(), accepted_rebuild.rope_delta, 1);
    accepted_digests.append_generated(accepted, accepted_rebuild.rope_delta, 1);
    append_text_token(accepted_rebuild, accepted[0], 4);
    append_text_token(accepted_rebuild, accepted[1], 5);
    accepted_rebuild.identity.rewrite_execution_frontiers = {5};
    q36::detail::PrefixShortlistDigests rebuilt_accepted_digests;
    rebuilt_accepted_digests.assign(accepted_rebuild);
    expect(q36::detail::prefix_matches(accepted_rebuild, accepted_ledger, accepted_resident,
                                       accepted_ledger.size()) &&
               accepted_digests.at(accepted_ledger.size()) ==
                   rebuilt_accepted_digests.at(accepted_ledger.size()),
           "accepted generated prefix and rebuilt history formed different cache identities");

    const q36::PreparedPromptData prompt_only = identity_prompt();
    resident.truncate(prompt_only.token_ids.size());
    digests.truncate(prompt_only.token_ids.size());
    ledger.resize(prompt_only.token_ids.size());
    q36::detail::PrefixShortlistDigests prompt_digest;
    prompt_digest.assign(prompt_only);
    expect(digests.at(ledger.size()) == prompt_digest.at(ledger.size()),
           "truncated shortlist did not restore the original frontier digest");
    expect(q36::detail::prefix_matches(prompt_only, ledger, resident, ledger.size()),
           "truncated multimodal continuation identity");
}

// All a token brings, its id, its type and its three positions, counts in both lanes of the digest
// from the token on and in none before it, and two of them that change by as much against each
// other do not make up for it.
void test_shortlist_digests_tell_every_field() {
    constexpr std::size_t fields = 5;
    const auto digests_of        = [](const q36::PreparedPromptData& prompt) {
        q36::detail::PrefixShortlistDigests digests;
        digests.assign(prompt);
        return digests;
    };
    const q36::PreparedPromptData prompt = identity_prompt();
    const std::size_t tokens             = prompt.token_ids.size();
    const auto plain                     = digests_of(prompt);
    const auto change = [&](q36::PreparedPromptData& of, std::size_t token, std::size_t field,
                            int by) {
        switch (field) {
        case 0:
            of.token_ids[token] += by;
            break;
        case 1:
            of.token_types[token] = static_cast<std::uint8_t>(of.token_types[token] + by);
            break;
        default:
            of.positions[(field - 2) * tokens + token] += by;
        }
    };
    const auto told = [&](const q36::PreparedPromptData& changed, std::size_t token) {
        const auto other = digests_of(changed);
        for (std::size_t frontier = 0; frontier <= tokens; ++frontier) {
            for (std::size_t lane = 0; lane < 2; ++lane) {
                if ((plain.at(frontier)[lane] == other.at(frontier)[lane]) != (frontier <= token)) {
                    return false;
                }
            }
        }
        return true;
    };
    for (std::size_t token = 0; token < tokens; ++token) {
        for (std::size_t field = 0; field < fields; ++field) {
            const std::string at =
                "token " + std::to_string(token) + ", field " + std::to_string(field);
            q36::PreparedPromptData one = prompt;
            change(one, token, field, 1);
            expect(told(one, token), "a shortlist digest does not tell " + at);
            for (std::size_t other = 0; other < fields; ++other) {
                if (other == field) { continue; }
                q36::PreparedPromptData two = one;
                change(two, token, other, -1);
                expect(told(two, token), "a shortlist digest takes " + at + " and field " +
                                             std::to_string(other) + " for one another");
            }
        }
    }
    // An image counts from its last token on: the item covers the second and the third.
    expect(told(identity_prompt(2), 2), "a shortlist digest does not tell one image from another");
}

void test_rebuild_work_prompt_frontier_boundary() {
    constexpr std::uint32_t prompt_tokens = 100;
    constexpr std::uint32_t prefill_chunk = 2048;
    std::uint32_t tail_begin              = 0;
    q36::runtime_support::include_rebuild_boundary(tail_begin, prompt_tokens, prompt_tokens);
    expect(tail_begin == prompt_tokens,
           "prompt-frontier rebuild boundary was not retained for continuation growth");

    ninferno::runtime::PrefillWork work =
        ninferno::runtime::make_prefill_work(0, prompt_tokens, 0, 0, prefill_chunk);
    q36::runtime_support::advance_segmented_rebuild_work(work, tail_begin, prompt_tokens,
                                                         prompt_tokens + 1, prefill_chunk);
    const ninferno::runtime::PrefillWork exact =
        ninferno::runtime::make_prefill_work(0, prompt_tokens + 1, 0, 0, prefill_chunk);
    expect(work.chunks == 2 && work.tokens == exact.tokens &&
               work.attention_pairs == exact.attention_pairs,
           "continuation growth did not preserve the prompt-frontier rebuild split");
}

// A staged prefill unit sizes its calls toward the next capture frontier inside the prompt: each
// segment up to a frontier then takes ceil(segment / chunk) units, as the admission plan projects,
// and the last one ends on the frontier.
void test_staged_prefill_unit_end() {
    namespace ex = q36::execution;
    namespace rs = q36::runtime_support;
    expect(rs::staged_prefill_unit_end(10, 100, std::nullopt) == 100 &&
               rs::staged_prefill_unit_end(10, 100, 100) == 100 &&
               rs::staged_prefill_unit_end(10, 100, 10) == 100 &&
               rs::staged_prefill_unit_end(10, 100, 60) == 60,
           "staged prefill unit end is not the next capture frontier inside the prompt");
    int mismatches = 0;
    for (const std::uint32_t chunk : {128U, 256U, 512U, 2048U}) {
        for (std::uint32_t cursor = 0; cursor < 300; cursor += 7) {
            for (std::uint32_t frontier = cursor + 1; frontier < cursor + 600; ++frontier) {
                const std::uint32_t prompt = frontier + 1 + frontier % 37;
                const std::uint32_t end    = rs::staged_prefill_unit_end(cursor, prompt, frontier);
                std::uint32_t at           = cursor;
                std::uint64_t units        = 0;
                while (at < end) {
                    at += ex::prefill_call_tokens(chunk, at, end);
                    ++units;
                }
                if (at != frontier || units != 1ULL + (frontier - cursor - 1ULL) / chunk) {
                    if (mismatches++ < 4) {
                        std::cerr << "chunk " << chunk << " cursor " << cursor << " frontier "
                                  << frontier << ": " << units << " units end at " << at << '\n';
                    }
                }
            }
        }
    }
    expect(mismatches == 0, "staged prefill units do not match the projected service work");
}

// Where the model's calls join, a prompt's captures cut it alone, and its last call passes the last
// of them where the rest of the prompt lies on that capture's KV page. Every capture is offered at
// its frontier, and the units (a call, and the step after a passed capture) are no more than the
// admission plan projects: ceil(segment / chunk) for each segment between two captures.
void test_joined_prefill_calls() {
    namespace rs    = q36::runtime_support;
    using Call      = rs::JoinedPrefillCall;
    const auto call = [](std::uint32_t chunk, std::uint32_t cursor, std::uint32_t prompt,
                         std::initializer_list<std::uint32_t> captures) {
        return rs::joined_prefill_call(chunk, cursor, prompt, {captures.begin(), captures.size()});
    };
    expect(call(1024, 0, 28, {21}) == Call{28, 1} && call(1024, 0, 28, {21, 28}) == Call{28, 1},
           "the last call of a short prompt does not pass its turn's capture");
    expect(call(1024, 0, 28, {}) == Call{28, 0} && call(1024, 0, 28, {28}) == Call{28, 0},
           "a prompt without a capture inside it is not one call");
    expect(call(1024, 502, 590, {505, 583}) == Call{590, 2},
           "the call of a turn does not pass its anchor and its end");
    expect(call(1024, 502, 590, {505, 540, 583}) == Call{583, 2} &&
               call(1024, 583, 590, {}) == Call{590, 0},
           "a call passed more captures than the program keeps states for");
    expect(call(1024, 0, 400, {100, 390}) == Call{100, 0} &&
               call(1024, 0, 355, {100, 345}) == Call{355, 2} &&
               call(1024, 0, 356, {100, 345}) == Call{345, 1},
           "a call left more columns past a capture than a ring keeps rows for");
    expect(call(128, 0, 157, {150}) == Call{150, 0} && call(128, 128, 157, {150}) == Call{157, 1},
           "a call passed a capture short of its end");

    std::mt19937 random(1);
    const auto below = [&](std::uint32_t limit) {
        return std::uniform_int_distribution<std::uint32_t>(0, limit - 1)(random);
    };
    int wrong = 0;
    for (int round = 0; round < 20000; ++round) {
        const std::uint32_t chunk = 128U << below(4), prompt = 1 + below(3000);
        const std::uint32_t apart = 1 + below(500);
        std::vector<std::uint32_t> captures;
        for (std::uint32_t at = 1 + below(prompt); at <= prompt; at += 1 + below(apart)) {
            captures.push_back(at);
        }
        std::uint64_t projected = 0, units = 0;
        std::uint32_t begin = 0;
        for (const std::uint32_t capture : captures) {
            if (capture == prompt) { break; }
            projected += 1ULL + (capture - begin - 1ULL) / chunk;
            begin = capture;
        }
        projected += 1ULL + (prompt - begin - 1ULL) / chunk;
        std::size_t next     = 0;
        std::uint32_t cursor = 0;
        while (cursor < prompt && units <= projected) {
            const auto ahead = std::span<const std::uint32_t>(captures).subspan(next);
            const Call step  = rs::joined_prefill_call(chunk, cursor, prompt, ahead);
            // The program names one capture more than a call passes.
            wrong += step != rs::joined_prefill_call(chunk, cursor, prompt,
                                                     ahead.first(std::min<std::size_t>(
                                                         ahead.size(), rs::kPassedCaptures + 1)));
            const std::uint32_t end = std::min(step.end, cursor + chunk);
            if (step.passed != 0) {
                wrong += step.passed > rs::kPassedCaptures || step.passed > ahead.size() ||
                         end != step.end || end - ahead[0] > rs::kPassedColumns;
                next += step.passed;
            }
            // A step for the call, and one for each stop after the first.
            units += 1ULL + step.passed;
            if (end != prompt && next < captures.size() && end == captures[next]) { ++next; }
            wrong += step.passed != 0 && end != prompt && end != captures[next - 1];
            cursor = end;
        }
        // A capture at the prompt's end is offered with the first token's commit.
        next += next < captures.size() && captures[next] == prompt;
        wrong += cursor != prompt || next != captures.size() || units > projected;
    }
    expect(wrong == 0, "joined prefill calls miss a capture or outrun the projected service work");
}

// The joined calls of a recurrence that counts blocks from every execution frontier: a call that
// stops between two frontiers does so whole grid steps after the last one, none is narrow but at a
// capture or the prompt's end, and the calls are no more than one a chunk of every segment between
// two frontiers, as the admission plan projects.
// The width whose calls copy the fewest bytes, the lent experts' two copies among them.
void test_lent_width() {
    namespace qd               = ninferno::models::qwen3_5::detail;
    constexpr std::size_t kGiB = std::size_t{1} << 30;
    const std::vector<qd::LentWidth> widths{
        {8192, 0, kGiB}, {16384, 0, 2 * kGiB}, {32768, 0, 3 * kGiB}};
    const auto chosen = [&](std::size_t missed, std::size_t lendable, std::uint32_t tokens) {
        const qd::LentWidth* w =
            qd::lent_width(widths, {.missed_bytes = missed}, lendable, 4096, tokens);
        return w == nullptr ? 4096U : w->tokens;
    };
    expect(chosen(7 * kGiB, 10 * kGiB, 4096) == 4096,
           "one call of the start's chunk lends nothing");
    expect(chosen(7 * kGiB, 10 * kGiB, 8000) == 8192, "one wide call for two");
    expect(chosen(7 * kGiB, 10 * kGiB, 30000) == 32768, "one wide call for eight");
    // Two of 16384 copy 2 x (7 + 4) GiB, one of 32768 7 + 6.
    expect(chosen(7 * kGiB, 2 * kGiB, 30000) == 16384, "no wider than the cache can lend");
    expect(chosen(7 * kGiB, kGiB / 2, 30000) == 4096, "a cache too small lends nothing");
    // 2 GiB are saved, and 2 x 1 GiB more are copied.
    expect(chosen(2 * kGiB, 10 * kGiB, 8000) == 4096,
           "a cache that holds nearly all lends nothing");
    expect(chosen(0, 10 * kGiB, 30000) == 4096, "with every expert in the cache there is no copy");
    // Qwen4 35B UD-IQ3_XXS, half of its experts in the cache, over one link: an RTX 3060 reads a
    // prompt so slowly that every copy is hidden, an RTX 4070 Ti does not.
    const auto on_board = [&](double prompt_rate) {
        return qd::lent_width(
            widths, {.missed_bytes = 7 * kGiB, .link_rate = 23.6e9, .prompt_rate = prompt_rate},
            10 * kGiB, 4096, 8000);
    };
    expect(on_board(2540) == nullptr, "copies that the computing hides are not worth saving");
    expect(on_board(9085) == &widths[0], "copies that stand out are");
}

void test_joined_calls_on_segment_grid() {
    namespace ex = q36::execution;
    const std::array<std::uint32_t, 3> turn{100, 140, 1000};
    expect(ex::joined_call_end(128, 0, 2000, turn) == 100 &&
               ex::joined_call_end(256, 0, 2000, turn) == 204 &&
               ex::joined_call_end(256, 204, 2000, turn) == 460 &&
               ex::joined_call_end(1024, 0, 1040, turn) == 1000 &&
               ex::joined_call_end(1024, 0, 1024, turn) == 1024 &&
               ex::joined_call_end(128, 0, 140, std::array<std::uint32_t, 1>{10}) == 74,
           "a joined call does not end on the grid of the last frontier inside it");
    std::mt19937 random(2);
    const auto below = [&](std::uint32_t limit) {
        return std::uniform_int_distribution<std::uint32_t>(0, limit - 1)(random);
    };
    int wrong = 0;
    for (int round = 0; round < 20000; ++round) {
        const std::uint32_t chunk = 128U << below(4), prompt = 1 + below(4000);
        std::vector<std::uint32_t> frontiers;
        for (std::uint32_t at = 1 + below(400); at < prompt; at += 1 + below(400)) {
            frontiers.push_back(at);
        }
        std::uint64_t projected = 0, calls = 0;
        std::uint32_t begin = 0;
        for (const std::uint32_t frontier : frontiers) {
            projected += 1ULL + (frontier - begin - 1ULL) / chunk;
            begin = frontier;
        }
        projected += 1ULL + (prompt - begin - 1ULL) / chunk;
        for (std::uint32_t cursor = 0; cursor < prompt; ++calls) {
            const std::uint32_t to      = ex::joined_call_end(chunk, cursor, prompt, frontiers);
            const auto last             = std::upper_bound(frontiers.begin(), frontiers.end(), to);
            const std::uint32_t segment = last == frontiers.begin() ? 0U : *(last - 1);
            wrong +=
                to <= cursor || to - cursor > chunk ||
                (to != prompt && (to - cursor < ex::kPrefillMinTokens || (to - segment) % 16 != 0));
            if (to <= cursor) { break; }
            cursor = to;
        }
        wrong += calls > projected;
    }
    expect(wrong == 0, "joined calls leave the scan's grid, end narrow or outrun the projection");
}

// Every call boundary of a segment lies a multiple of the scan's 16-token chunk after the
// segment's start, for every --prefill-chunk (a multiple of 128) and for a start on the 64-token
// grid or off it (a turn's rewrite frontier), so the Gated DeltaNet scan folds the same chunks
// whatever the chunk size. A segment that starts on the grid stops early where it always did: on
// the absolute grid.
void test_prefill_calls_on_segment_grid() {
    namespace ex       = q36::execution;
    int off_chunk_grid = 0;
    int moved          = 0;
    for (const std::uint32_t start : {0U, 64U, 1000U, 4099U}) {
        for (const std::uint32_t chunk : {128U, 256U, 512U, 1024U, 2048U}) {
            for (std::uint32_t end = start + 1; end < start + 3000; ++end) {
                std::uint32_t at = start;
                while (at < end) {
                    const std::uint32_t next = ex::prefill_call_end(chunk, at, end);
                    if (next != end && (next - start) % 16 != 0) { ++off_chunk_grid; }
                    if (start % ex::kPrefillGridTokens == 0 && next != end && next != at + chunk &&
                        next != (end - ex::kPrefillMinTokens) / ex::kPrefillGridTokens *
                                    ex::kPrefillGridTokens) {
                        ++moved;
                    }
                    at = next;
                }
            }
        }
    }
    expect(off_chunk_grid == 0, "a prefill call boundary divides a scan chunk of its segment");
    expect(moved == 0, "an early stop of a segment on the grid left the absolute grid");
}

} // namespace

// Shared and long-anchor capture and restore frontiers: only where the prefill decomposition of a
// cold run already splits, or where a grid-aligned split leaves every call on the grid and at
// least 17 tokens long.
void test_neutral_prefill_frontier() {
    namespace rs = q36::runtime_support;
    const std::vector<std::uint32_t> none;
    // One static segment [0, 300): grid points up to 300 - 17.
    expect(rs::neutral_prefill_frontier(200, 300, none) == std::optional<std::uint32_t>(192),
           "an off-grid frontier moves down to the grid");
    expect(rs::neutral_prefill_frontier(283, 300, none) == std::optional<std::uint32_t>(256),
           "a grid frontier 17 tokens before the end is neutral");
    expect(rs::neutral_prefill_frontier(290, 300, none) == std::optional<std::uint32_t>(256),
           "a frontier inside the last 16 tokens moves below them");
    expect(rs::neutral_prefill_frontier(270, 280, none) == std::optional<std::uint32_t>(256),
           "the grid point 24 tokens before the end is neutral");
    expect(!rs::neutral_prefill_frontier(6, 15, none),
           "a short prompt has no neutral interior frontier");
    expect(!rs::neutral_prefill_frontier(63, 300, none), "no grid point lies above zero");
    expect(rs::neutral_prefill_frontier(300, 300, none) == std::optional<std::uint32_t>(300),
           "the prompt end is neutral");
    expect(!rs::neutral_prefill_frontier(0, 300, none) && !rs::neutral_prefill_frontier(301, 300, none),
           "frontiers outside the prompt are rejected");
    // Static frontiers 13 and 14 (a turn closure and its assistant header), prompt 20.
    const std::vector<std::uint32_t> turn{13, 14, 18};
    expect(rs::neutral_prefill_frontier(13, 20, turn) == std::optional<std::uint32_t>(13),
           "a static frontier is neutral");
    expect(rs::neutral_prefill_frontier(6, 20, turn) == std::nullopt,
           "a frontier before the first static one has no grid point");
    expect(rs::neutral_prefill_frontier(16, 20, turn) == std::optional<std::uint32_t>(14),
           "a frontier inside an off-grid segment moves to its static start");
    // A long prompt: each segment's grid is counted from its start, wherever that lies.
    const std::vector<std::uint32_t> history{1000, 1003, 2048, 2051};
    expect(rs::neutral_prefill_frontier(1900, 4000, history) ==
               std::optional<std::uint32_t>(1003 + 896),
           "a segment that starts off the grid has one of its own");
    expect(rs::neutral_prefill_frontier(1060, 4000, history) == std::optional<std::uint32_t>(1003),
           "the first tokens of a segment have its start alone");
    expect(rs::neutral_prefill_frontier(2047, 4000, history) ==
               std::optional<std::uint32_t>(1003 + 1024),
           "a grid point of its own stays 17 tokens before the next static frontier");
    expect(rs::neutral_prefill_frontier(900, 4000, history) == std::optional<std::uint32_t>(896),
           "the first segment admits grid points");
    expect(rs::neutral_prefill_frontier(990, 4000, history) == std::optional<std::uint32_t>(960),
           "a grid point stays 17 tokens before the next static frontier");
    expect(rs::is_neutral_prefill_frontier(896, 4000, history) &&
               !rs::is_neutral_prefill_frontier(900, 4000, history) &&
               !rs::is_neutral_prefill_frontier(3968, 3980, history) &&
               rs::is_neutral_prefill_frontier(2051, 4000, history),
           "restore frontiers are neutral exactly where a capture could lie");
}

// A plan's cache opportunities after the neutral rule: frontiers move down, one without a neutral
// point is dropped, and two of a kind that land together merge (the resource manager looks a
// shared candidate up by the frontier its capture uses).
void test_neutral_cache_opportunities() {
    namespace rs = q36::runtime_support;
    struct Opportunity {
        int kind                  = 0;
        std::uint32_t evidence    = 0;
        std::uint32_t frontier    = 0;
        std::uint32_t input_order = 0;
    };
    const std::vector<std::uint32_t> statics{284, 287};
    const std::vector<Opportunity> input{
        {.kind = 0, .evidence = 1, .frontier = 92, .input_order = 3},
        {.kind = 0, .evidence = 2, .frontier = 70, .input_order = 1},
        {.kind = 1, .evidence = 0, .frontier = 92, .input_order = 4},
        {.kind = 0, .evidence = 4, .frontier = 284, .input_order = 5},
        {.kind = 0, .evidence = 8, .frontier = 12, .input_order = 0},
    };
    const std::vector<Opportunity> out = rs::neutral_cache_opportunities(
        std::span<const Opportunity>(input), 289, statics);
    expect(out.size() == 3, "an opportunity without a neutral point is dropped and duplicates merge");
    expect(out.size() == 3 && out[0].kind == 0 && out[0].frontier == 64 && out[0].evidence == 3 &&
               out[0].input_order == 1,
           "two shared opportunities on one neutral frontier merge their evidence and order");
    expect(out.size() == 3 && out[1].kind == 1 && out[1].frontier == 64,
           "opportunities of different kinds stay apart");
    expect(out.size() == 3 && out[2].frontier == 284 && out[2].evidence == 4,
           "a static frontier stays where it is");
    for (const Opportunity& opportunity : out) {
        expect(rs::is_neutral_prefill_frontier(opportunity.frontier, 289, statics),
               "every normalized opportunity lies on a neutral frontier");
    }
}

q36::detail::GraphRules rules_of(m::StateFamily family, std::uint32_t capacity) {
    q36::detail::GraphRules rules;
    rules.model              = {.family           = family,
                                .full_layers      = 8,
                                .kv_heads         = 1,
                                .head_dim         = 512,
                                .sliding_layers   = 40,
                                .sliding_kv_heads = 8,
                                .sliding_head_dim = 256,
                                .window           = 1024,
                                .layers           = 48,
                                .query_heads      = 16};
    rules.capacity           = capacity;
    rules.kv_storage         = ninferno::KvCacheStorage::Fp8E4M3Row256;
    rules.compute_capability = 89;
    rules.multiprocessors    = 128;
    return rules;
}

std::vector<std::uint32_t> classes_of(const q36::detail::GraphRules& rules,
                                      const q36::detail::CapturedRound& round) {
    std::vector<std::uint32_t> out;
    for (const auto& profile : q36::detail::graph_profiles(rules, round)) {
        out.push_back(profile.topology_class);
    }
    return out;
}

// The graphs of a round are of one topology class where their launches are the same along the
// context. The classes below are the shapes captured on boards (decision 187): Gemma 4 12B's copy
// of 63 tokens on an RTX 4090, whose full layers' keys go in one, two and four launches of the
// prompt kernel, and Qwen4's rounds, whose layers select their keys past 2051.
void test_graph_classes_follow_launches() {
    const std::uint32_t capacity = 262'144;
    const auto gemma             = rules_of(m::StateFamily::Gemma4, capacity);
    const std::vector<std::uint32_t> plain(8, 0);
    expect(classes_of(gemma, {}) == plain, "a plain step has one shape at every length");
    expect(classes_of(gemma, {.batch = 4, .drafts = 3, .chain = 3, .steps = 3}) ==
               std::vector<std::uint32_t>(9, 0),
           "a round of the decode kernels' widths has one shape");
    const auto copy = q36::detail::graph_profiles(gemma, {.drafts = 63, .chain = 63});
    expect(copy.size() == 8 && q36::detail::graph_classes(copy) > 1 &&
               copy.back().nodes > copy.front().nodes &&
               copy[0].topology_class == copy[2].topology_class &&
               copy[2].topology_class != copy.back().topology_class,
           "a copy's full layers take more launches as their keys fill more blocks");
    auto older               = gemma;
    for (const int cc : {75, 86}) {
        older.compute_capability = cc;
        expect(q36::detail::graph_classes(
                   q36::detail::graph_profiles(older, {.drafts = 63, .chain = 63})) > 1,
               "and so they do over the INT8 rows of an RTX 20 and 30");
    }
    older.compute_capability = 70;
    expect(classes_of(older, {.drafts = 63, .chain = 63}) == std::vector<std::uint32_t>(8, 0),
           "a card without the prompt kernel has one shape");
    auto exact    = gemma;
    exact.exact   = true;
    exact.backend = ninferno::SpeculativeBackend::Mtp;
    expect(classes_of(exact, {.drafts = 63, .chain = 63}) ==
               std::vector<std::uint32_t>{0, 1, 1, 1, 1, 1, 1, 1},
           "the drafter's step beside a copy is one kernel over a context's first keys alone");

    auto qwen4                     = rules_of(m::StateFamily::Qwen4, capacity);
    qwen4.model.indexer_dense_keys = 2051;
    qwen4.backend                  = ninferno::SpeculativeBackend::Mtp;
    expect(classes_of(qwen4, {.batch = 2}) == std::vector<std::uint32_t>{0, 0, 0, 1, 1, 1, 1, 1},
           "Qwen4 selects its keys past the dense context");
    for (const std::uint32_t k : {1U, 2U, 3U, 4U, 5U, 15U}) {
        const auto profiles =
            q36::detail::graph_profiles(qwen4, {.drafts = k, .chain = k, .steps = k});
        expect(q36::detail::graph_classes(profiles) == 2,
               "a round of Qwen4 has two shapes at K=" + std::to_string(k));
    }
    // NemoChonk: dense attention to 2048 keys, then a selection a column's block, and past some
    // 20,000 keys one in chunks, four kernels more a layer.
    auto chonk                     = rules_of(m::StateFamily::NemotronH, capacity);
    chonk.model.indexer_dense_keys = 2048;
    chonk.model.full_layers        = 9;
    expect(classes_of(chonk, {}) == std::vector<std::uint32_t>{0, 0, 0, 1, 1, 2, 2, 2},
           "NemoChonk's selection goes in chunks over a long history");
    const auto steps = q36::detail::graph_profiles(chonk, {});
    expect(steps.back().nodes == steps.front().nodes + 4 * 9, "and its kernels are counted");
    chonk.multiprocessors = 0;
    expect(classes_of(chonk, {}) == std::vector<std::uint32_t>{0, 0, 0, 1, 1, 1, 1, 1},
           "a plan for no card in particular has none");
    // Every byte the plan keeps is for a class: the plain step's by the driver's law.
    expect(q36::detail::graph_bytes(gemma, q36::detail::graph_profiles(gemma, {})) ==
               3 * (2112U << 10),
           "651 nodes take three steps of the driver's");
    // Beside a companion a round of a masked drafter is two graphs.
    auto drafted          = rules_of(m::StateFamily::DenseDecoder, 8192);
    drafted.backend       = ninferno::SpeculativeBackend::DFlash2;
    drafted.model.drafter = m::DrafterStateShape{.local_layers = 8, .window = 4096};
    const auto bytes      = [&](bool companion) {
        drafted.companion = companion;
        return q36::detail::graph_bytes(
            drafted, q36::detail::graph_profiles(
                         drafted, {.batch = 4, .drafts = 7, .chain = 7, .steps = 1}));
    };
    expect(bytes(false) == 4 * (2112U << 10) && bytes(true) == 5 * (2112U << 10),
           "the 130 nodes of its drafts take a step of their own");
}

// The plan keeps memory for the nodes a start captures, its kernels and up to two copies, and not
// for twice as many. The largest captures of decision 187 where a model's mix of formats, its
// offloaded experts, --activations exact or a card before sm_80 give a layer more kernels than the
// family's other models have.
void test_graph_nodes_cover_captures() {
    using m::StateFamily;
    using ninferno::SpeculativeBackend;
    const auto shape = [](StateFamily family, std::uint32_t full, std::uint32_t sliding,
                          std::int32_t head_dim, bool experts) {
        auto rules                 = rules_of(family, 32'768);
        rules.model.full_layers    = full;
        rules.model.sliding_layers = sliding;
        rules.model.layers         = full + sliding;
        rules.model.head_dim       = head_dim;
        rules.model.kv_heads       = 8;
        rules.model.query_heads    = 48;
        rules.model.experts        = experts;
        return rules;
    };

    struct Capture {
        const char* what;
        q36::detail::GraphRules rules;
        q36::detail::CapturedRound round;
        std::uint32_t kernels;
        bool exact;
        int card = 89;
    };

    const auto glimmer = shape(StateFamily::DenseDecoder, 13, 39, 128, false);
    const auto gptoss  = shape(StateFamily::DenseDecoder, 12, 12, 64, true);
    const auto gemma   = shape(StateFamily::Gemma4, 5, 25, 512, true);
    const auto inkling = shape(StateFamily::Inkling2, 48, 0, 128, true);
    const auto gemma12 = shape(StateFamily::Gemma4, 8, 40, 512, false);
    const auto gemma31 = shape(StateFamily::Gemma4, 10, 50, 512, false);
    auto gemma_e4b     = shape(StateFamily::Gemma4, 4, 20, 512, false);
    auto qwen27        = shape(StateFamily::Qwen35, 16, 0, 256, false);
    auto qwen36        = shape(StateFamily::Qwen35, 10, 0, 256, true);
    auto qwen4         = shape(StateFamily::Qwen4, 40, 0, 128, true);

    gemma_e4b.model.layers         = 42; // eighteen read the rows of others
    gemma_e4b.model.layer_inputs   = true;
    qwen27.model.layers            = 64; // forty-eight have a recurrent state
    qwen36.model.layers            = 40; // and thirty of these
    qwen4.model.indexer_dense_keys = 2051;
    const std::array<Capture, 23> captures{{
        {"Muse Glimmer 30B UD-IQ3_XXS, a step of two rows", glimmer, {.batch = 2}, 999, false},
        {"the same, a round of eight behind DFlash",
         glimmer,
         {.batch = 8, .drafts = 3, .chain = 3, .steps = 3},
         1151,
         false},
        {"the same, exact, a step of one", glimmer, {.batch = 1}, 635, true},
        {"the same, exact, a step of eight", glimmer, {.batch = 8}, 999, true},
        {"the same, exact, a round of four",
         glimmer,
         {.batch = 4, .drafts = 3, .chain = 3, .steps = 3},
         902,
         true},
        {"the same, exact, a round of eight",
         glimmer,
         {.batch = 8, .drafts = 3, .chain = 3, .steps = 3},
         1411,
         true},
        {"gpt-oss 20B, a step of two", gptoss, {.batch = 2}, 320, false},
        {"gpt-oss 20B, exact, a step of eight", gptoss, {.batch = 8}, 441, true},
        {"gpt-oss 20B, exact, a round of eight",
         gptoss,
         {.batch = 8, .drafts = 3, .chain = 3, .steps = 3},
         633,
         true},
        {"Gemma 4 26B, experts offloaded, a step of two", gemma, {.batch = 2}, 493, false},
        {"Inkling 2 Mini, a step", inkling, {.batch = 1}, 1946, false},
        {"Qwen4 35B, experts offloaded, a step of four", qwen4, {.batch = 4}, 999, false},
        {"the same, a round of three",
         qwen4,
         {.batch = 3, .drafts = 15, .chain = 2, .steps = 2},
         1727,
         false},
        {"the same, a copy of 63", qwen4, {.batch = 1, .drafts = 63, .chain = 63}, 1524, false},
        {"Qwen3.8 27B, exact, a copy of 63, RTX 5070 Ti",
         qwen27,
         {.batch = 1, .drafts = 63, .chain = 63},
         2222,
         true,
         120},
        {"the same, GV100", qwen27, {.batch = 1, .drafts = 63, .chain = 63}, 2339, false, 70},
        {"Qwen3.6 35B UD-IQ3_XXS, a step of four, GV100", qwen36, {.batch = 4}, 766, false, 70},
        {"Gemma 4 31B, a round of three, GV100",
         gemma31,
         {.batch = 3, .drafts = 15, .chain = 5, .steps = 5},
         2212,
         false,
         70},
        {"Gemma 4 12B, a round of two, RTX 2080 Ti",
         gemma12,
         {.batch = 2, .drafts = 7, .chain = 5, .steps = 5},
         1398,
         false,
         75},
        {"the same, a copy of 63",
         gemma12,
         {.batch = 1, .drafts = 63, .chain = 63},
         1168,
         false,
         75},
        {"the same, exact, a step of eight", gemma12, {.batch = 8}, 750, true, 75},
        {"Gemma 4 E4B, exact, a step of eight, RTX 2080 Ti",
         gemma_e4b,
         {.batch = 8},
         822,
         true,
         75},
        {"Gemma 4 26B, experts offloaded, a step of two, RTX 2080 Ti",
         gemma,
         {.batch = 2},
         518,
         false,
         75},
    }};
    for (const Capture& c : captures) {
        auto rules               = c.rules;
        rules.exact              = c.exact;
        rules.compute_capability = c.card;
        rules.backend            = c.round.drafts == 0 ? SpeculativeBackend::None
                                   : rules.model.family == StateFamily::DenseDecoder
                                       ? SpeculativeBackend::DFlash
                                       : SpeculativeBackend::Mtp;
        if (rules.backend == SpeculativeBackend::DFlash) {
            rules.model.drafter = m::DrafterStateShape{.local_layers = 8, .window = 4096};
        }
        std::uint32_t planned = 0;
        for (const auto& profile : q36::detail::graph_profiles(rules, c.round)) {
            planned = std::max(planned, profile.nodes);
        }
        expect(planned >= c.kernels + 2 && planned <= 2 * c.kernels,
               std::string(c.what) + ": " + std::to_string(planned) + " nodes planned, " +
                   std::to_string(c.kernels) + " kernels captured");
    }
}

// DFlash graphs of one topology class share one executable, switched by cudaGraphExecUpdate: the
// drafter's sliding attention must take the same route (direct, or split with its reduce kernel) at
// every profile of a class. The Qwen3.6 drafter queries k + 1 columns, the dense drafter its whole
// 16-column block; its local envelope is [0, the profile's max]. The ranges of a DFlash2 round are
// one class.
void test_dflash_graph_classes_follow_sliding_routes(ninferno::SpeculativeBackend backend) {
    namespace ops = ninferno::ops::detail;
    for (const auto family : {m::StateFamily::Qwen35, m::StateFamily::DenseDecoder}) {
        for (const std::uint32_t capacity : {2048U, 8192U}) {
            for (const std::uint32_t window : {2048U, 4096U}) {
                auto rules          = rules_of(family, capacity);
                rules.backend       = backend;
                rules.model.drafter = m::DrafterStateShape{.local_layers = 8, .window = window};
                for (std::uint32_t batch = 1; batch <= 8; ++batch) {
                    for (const std::uint32_t k : {1U, 3U, 7U, 8U, 15U}) {
                        const auto profiles = q36::detail::graph_profiles(
                            rules, {.batch = batch, .drafts = k, .chain = k, .steps = 1});
                        const std::string what = "DFlash capacity " + std::to_string(capacity) +
                                                 " batch " + std::to_string(batch) +
                                                 " K=" + std::to_string(k) + " window " +
                                                 std::to_string(window);
                        expect(q36::detail::graph_classes(profiles) ==
                                   (backend == ninferno::SpeculativeBackend::DFlash2 ? 1U : 2U),
                               what + ": a class for each route its ranges take");
                        const auto tokens = family == m::StateFamily::DenseDecoder
                                                ? 16
                                                : static_cast<std::int32_t>(k + 1);
                        const auto route = [&](const auto& profile) {
                            return ops::sliding_window_attention_resolve_plan(
                                       window, tokens, static_cast<std::int32_t>(batch),
                                       {0, profile.max})
                                .route;
                        };
                        for (const auto& a : profiles) {
                            for (const auto& b : profiles) {
                                expect(a.topology_class != b.topology_class || route(a) == route(b),
                                       what + ": profiles ending " + std::to_string(a.max) +
                                           " and " + std::to_string(b.max) +
                                           " share a topology class across sliding routes");
                            }
                        }
                    }
                }
            }
        }
    }
}

// The prefill-exact frontier follows a sequence from a cold prefill through decode and restores:
// prefill calls extend it only while they start at its end, a restore keeps the source's exact rows
// below its base, and decode rows are never counted.
void test_prefill_exact_frontier_transitions() {
    namespace rs = q36::runtime_support;
    // A root prefills 0 -> 192 -> 300 in two calls; decode then writes rows 300..340.
    std::uint32_t exact = 0;
    std::uint32_t valid = 0;
    for (const std::uint32_t end : {192U, 300U}) {
        exact = rs::prefill_exact_after_call(exact, valid, end);
        valid = end;
    }
    expect(exact == 300, "a root's prefill calls extend the exact region to the prompt end");
    valid = 340; // decode commits do not call the prefill rule
    expect(exact == 300, "decode rows stay outside the exact region");

    // A restore inside the exact region: the fork keeps 256 exact rows and its suffix prefill
    // extends them to the new prompt end.
    std::uint32_t forked = rs::restored_prefill_exact(exact, 256);
    expect(forked == 256, "a restore inside the exact region keeps its rows exact");
    forked = rs::prefill_exact_after_call(forked, 256, 400);
    expect(forked == 400, "the suffix prefill of a restore inside the region extends it");

    // A restore at the endpoint (past the exact region): the decode rows below the base stay
    // counted out, and the suffix prefill does not bridge them.
    std::uint32_t resumed = rs::restored_prefill_exact(exact, 340);
    expect(resumed == 300, "a restore past the exact region keeps the source's value");
    resumed = rs::prefill_exact_after_call(resumed, 340, 500);
    expect(resumed == 300, "a suffix prefill after decode rows does not extend the region");

    // A truncation never raises the value.
    expect(rs::restored_prefill_exact(300, 128) == 128, "truncation below the region clamps it");
    expect(rs::restored_prefill_exact(0, 128) == 0, "an empty region stays empty");
}

// The frontier a truncated endpoint reuse restores at: an attention-only (ungridded) model, so any
// point of the common prefix that leaves a long enough suffix, inside the source's exact rows.
void test_truncated_reuse_frontier() {
    namespace rs = q36::runtime_support;
    const std::span<const std::uint32_t> none;
    // A: a 6000-token prompt, exact to 6000. B shares 5800 tokens and has 7000.
    auto f = rs::truncated_reuse_frontier(5800, 7000, none, 6000, 256);
    expect(f == std::optional<std::uint32_t>(5800), "the common prefix is the frontier, off grid");
    f = rs::truncated_reuse_frontier(5995, 7000, none, 6000, 256);
    expect(f == std::optional<std::uint32_t>(5995), "a divergence near the source's end is kept");
    // The exact region ends before the common prefix: decode rows are not reused.
    f = rs::truncated_reuse_frontier(6500, 7000, none, 6000, 256);
    expect(f == std::optional<std::uint32_t>(6000), "the exact region bounds the frontier");
    // A prompt which is a prefix of the ledger still has a suffix of 17 tokens to prefill.
    f = rs::truncated_reuse_frontier(5000, 5000, none, 6000, 256);
    expect(f == std::optional<std::uint32_t>(4983), "a suffix of 17 tokens remains");
    // Too short a prefix is not worth a restore.
    expect(!rs::truncated_reuse_frontier(200, 7000, none, 6000, 256), "below the minimum");
    // A static frontier of the prompt is neutral by itself; the segment after it keeps 17 tokens.
    const std::array<std::uint32_t, 1> inside{5990};
    f = rs::truncated_reuse_frontier(5995, 7000, inside, 6000, 256);
    expect(f == std::optional<std::uint32_t>(5995), "a restore past a static frontier");
    const std::array<std::uint32_t, 1> ahead{6000};
    f = rs::truncated_reuse_frontier(5995, 7000, ahead, 6100, 256);
    expect(f == std::optional<std::uint32_t>(5983),
           "a restore keeps 17 tokens before the next static frontier");
    // The segment start is the one neutral point left when it is closer than 17 tokens: a chat
    // whose last static frontier is off the grid keeps its whole last turn.
    const std::array<std::uint32_t, 2> turns{5000, 5990};
    f = rs::truncated_reuse_frontier(5995, 6000, turns, 6000, 256);
    expect(f == std::optional<std::uint32_t>(5990), "the last static frontier is a restore point");
    f = rs::truncated_reuse_frontier(5994, 6000, turns, 6000, 256);
    expect(f == std::optional<std::uint32_t>(5990), "a restore past it stays inside the turn");
    // An empty exact region reuses nothing.
    expect(!rs::truncated_reuse_frontier(5800, 7000, none, 0, 256), "no exact rows, no reuse");
    expect(rs::ungridded_neutral_frontier(7000, 7000, none) == std::optional<std::uint32_t>(7000),
           "the prompt end is neutral");
}

int main() {
    test_graph_classes_follow_launches();
    test_graph_nodes_cover_captures();
    test_dflash_graph_classes_follow_sliding_routes(ninferno::SpeculativeBackend::DFlash);
    test_dflash_graph_classes_follow_sliding_routes(ninferno::SpeculativeBackend::DFlash2);
    test_decoder_layout();
    test_round_layout();
    test_mtp_alignment();
    test_vision_control();
    test_prefix_identity();
    test_shortlist_digests_tell_every_field();
    test_rebuild_work_prompt_frontier_boundary();
    test_staged_prefill_unit_end();
    test_joined_prefill_calls();
    test_lent_width();
    test_joined_calls_on_segment_grid();
    test_prefill_calls_on_segment_grid();
    test_neutral_prefill_frontier();
    test_neutral_cache_opportunities();
    test_prefill_exact_frontier_transitions();
    test_truncated_reuse_frontier();
    if (failures != 0) {
        std::cerr << failures << " Qwen3.6 runtime mechanism checks failed\n";
        return 1;
    }
    std::cout << "Qwen3.6 runtime mechanism checks passed\n";
    return 0;
}
