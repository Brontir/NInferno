#include "models/qwen3_5/frontend/prompt_layout.h"

#include <algorithm>
#include <stdexcept>

namespace ninferno::models::qwen3_5::frontend {
namespace {

constexpr std::string_view kStart       = "<|im_start|>";
constexpr std::string_view kVisionStart = "<|vision_start|>";
constexpr std::string_view kVisionEnd   = "<|vision_end|>";

bool template_bytes(const text::TemplateOutput& output, std::size_t begin, std::size_t end) {
    return !text::overlaps(output.literal_spans, begin, end);
}

std::size_t find_marker(const text::TemplateOutput& output, std::string_view marker,
                        std::size_t begin) {
    for (auto pos = output.text.find(marker, begin); pos != std::string::npos;
         pos      = output.text.find(marker, pos + marker.size())) {
        if (template_bytes(output, pos, pos + marker.size())) return pos;
    }
    return std::string::npos;
}

// The last reasoning section the template wrote from `begin` on: the end of its open marker and
// the begin of its close, npos where there is none.
struct ReasoningSection {
    std::size_t open_end = std::string::npos;
    std::size_t close    = std::string::npos;

    [[nodiscard]] bool left_open() const noexcept {
        return open_end != std::string::npos && close == std::string::npos;
    }
};

ReasoningSection last_reasoning_section(const text::TemplateOutput& output,
                                        const chat::ReasoningMarkup& markup, std::size_t begin) {
    ReasoningSection section;
    for (auto at = find_marker(output, markup.open, begin); at != std::string::npos;
         at      = find_marker(output, markup.open, at + markup.open.size())) {
        section.open_end = at + markup.open.size();
    }
    if (section.open_end != std::string::npos) {
        section.close = find_marker(output, markup.close, section.open_end);
    }
    return section;
}

} // namespace

std::optional<text::ByteSpan> unique_output_region(const text::TemplateOutput& output,
                                                   std::uint32_t tag) {
    std::optional<text::ByteSpan> result;
    for (const auto& region : output.regions) {
        if (region.tag != tag) continue;
        if (result) return std::nullopt;
        result = text::ByteSpan{region.begin, region.end};
    }
    return result;
}

std::optional<std::size_t> source_boundary(const text::TemplateOutput& output, std::uint32_t tag,
                                           std::size_t offset) {
    std::optional<std::size_t> result;
    for (const auto& region : output.regions) {
        if (region.tag != tag || !region.source_offset) continue;
        const auto begin = *region.source_offset;
        if (offset < begin || offset - begin > region.end - region.begin) continue;
        const auto mapped = region.begin + offset - begin;
        if (result && *result != mapped) return std::nullopt;
        result = mapped;
    }
    return result;
}

// Leading instructions of this many bytes, about 250 tokens, end at an execution boundary. Shorter
// ones are read again with each chat in less time than the call of their own takes that a family
// without joined calls (ModelTraits::joined_prefill) would make there.
constexpr std::size_t kSharedInstructionBytes = 1024;

// Whether every message so far is a system or developer message.
bool leads(std::span<const MessageLayout> messages) {
    return std::all_of(messages.begin(), messages.end(), [](const MessageLayout& message) {
        return message.role == ChatRole::System || message.role == ChatRole::Developer;
    });
}

PromptLayout inspect_prompt_layout(const text::TemplateOutput& output,
                                   std::span<const Modality> media,
                                   const chat::ChatConventions& conventions) {
    PromptLayout result;
    const std::string_view source = output.text;
    const auto& turns             = conventions.turns;
    const auto& reasoning         = conventions.reasoning;
    const std::string_view start  = turns ? std::string_view(turns->open) : std::string_view{};
    // Whether a request could end with the turn before this one, so that its generation prompt
    // (and its TurnClosure or ResponseReplay checkpoint) opens at this turn's begin.
    bool request_could_end_before = false;
    for (auto pos = turns ? find_marker(output, start, 0) : std::string::npos;
         pos != std::string::npos;) {
        auto header_end = source.find(turns->header_end, pos + start.size());
        if (header_end == std::string::npos) {
            // A generation prompt may end inside the header ("<|start|>assistant" of harmony):
            // the model writes the rest of it (a channel) itself. That turn is the open assistant
            // turn at the end of the prompt, its body empty.
            header_end = source.size();
        }
        const auto body_begin = std::min(source.size(), header_end + turns->header_end.size());
        const auto header     = source.substr(pos + start.size(), header_end - pos - start.size());
        const auto role       = turns->role(header);
        if (!role) {
            // A turn the conventions do not name (a harmony tool call or tool response addressed
            // to a recipient) counts as a tool turn for the replacement-suffix boundary below.
            // The model's own call turn (TurnMarkup::assistant_addressed) opens where the request
            // that wrote it opened its generation prompt, an execution boundary of that request:
            // it splits the prefill here too, or that request's checkpoint (#572) is never
            // restored. It is no message: the rewrite point and the message list stay as they are.
            if (pos > 0 && turns->assistant_addressed(header)) {
                result.execution_boundaries.push_back(pos);
            }
            request_could_end_before = true;
            pos                      = find_marker(output, start, body_begin);
            continue;
        }
        const auto next  = find_marker(output, start, body_begin);
        const auto close = find_marker(output, turns->close, body_begin);
        const bool closed =
            close != std::string::npos && (next == std::string::npos || close < next);
        const auto content_end = closed ? close : next == std::string::npos ? source.size() : next;
        auto end               = closed ? close + turns->close.size() : content_end;
        if (closed && !turns->after_close.empty() &&
            source.substr(end).starts_with(turns->after_close))
            end += turns->after_close.size();
        if (pos > 0 && request_could_end_before && *role != ChatRole::Assistant &&
            *role != ChatRole::Tool) {
            // A request ending with the previous turn holds its TurnClosure or ResponseReplay
            // checkpoint at this byte, where its generation prompt opened. A request that appends
            // a user, system or developer message there instead (a replacement suffix) must split
            // its prefill here too, or its cold decomposition differs from that checkpoint's and
            // the checkpoint can never be restored for it. An assistant turn splits here anyway
            // (below). A tool turn does not: consecutive tool results (one turn each in ChatML,
            // Gemma 4 and Llama 3 ipython) would each pay a short extra prefill call for a branch
            // that replaces a tool result, which almost never reuses. Every rule reads only the
            // turns up to this one, so each prompt sharing the prefix splits it alike.
            result.execution_boundaries.push_back(pos);
        } else if (pos >= kSharedInstructionBytes && *role == ChatRole::User &&
                   !result.messages.empty() && leads(result.messages)) {
            // The end of long leading instructions, where the cache keeps them for other chats: a
            // state kept there is taken as it is, and not up to 80 tokens earlier, on the grid.
            result.execution_boundaries.push_back(pos);
        }
        // A user or tool turn can end a request, and so can a system or developer message after
        // the conversation began (a mid-conversation instruction). The leading instructions do
        // not: every system and developer message before the first other turn (harmony renders
        // a system then a developer message ahead of the first user turn), as no request ends
        // there.
        const bool leading_instruction = leads(result.messages);
        request_could_end_before =
            *role == ChatRole::User || *role == ChatRole::Tool ||
            ((*role == ChatRole::System || *role == ChatRole::Developer) && !leading_instruction);
        result.messages.push_back({*role, pos, body_begin, content_end, end, closed});
        if (*role == ChatRole::Assistant) {
            // The message begin is where a TurnClosure or ResponseReplay checkpoint lies. It is an
            // execution boundary of every rendering of the prompt, so a prefill splits there
            // whether or not the cache captures or restores it, and a restore there is exact.
            if (pos > 0) result.execution_boundaries.push_back(pos);
            result.execution_boundaries.push_back(body_begin);
            const auto body = source.substr(body_begin, content_end - body_begin);
            if (reasoning) {
                const std::string open = reasoning->open + reasoning->open_suffix;
                const std::string_view canonical = reasoning->canonical_close;
                if (body.starts_with(open) &&
                    template_bytes(output, body_begin, body_begin + open.size())) {
                    result.execution_boundaries.push_back(body_begin + open.size());
                    const auto reasoning_close =
                        canonical.empty() ? std::string::npos
                                          : find_marker(output, canonical, body_begin + open.size());
                    if (reasoning_close != std::string::npos && reasoning_close < content_end) {
                        result.execution_boundaries.push_back(reasoning_close + canonical.size());
                    }
                }
            }
            if (!closed && next == std::string::npos) {
                // Only the final assistant prefix controls the initial output channel.
                if (reasoning) {
                    // The template's last reasoning open in the turn: at its start, or after a
                    // tool response, where Gemma 4's template opens the thought channel for the
                    // next step (`<|channel>thought\n` after `<tool_response|>` with thinking on);
                    // the model then writes its reasoning, or closes the channel at once.
                    result.starts_in_reasoning =
                        last_reasoning_section(output, *reasoning, body_begin).left_open();
                    result.reasoning_open_allowed =
                        body.find(reasoning->open) == std::string_view::npos;
                }
            }
        }
        pos = next;
    }
    if (!turns && reasoning) {
        // A template whose turns the conventions do not describe (Mistral's [INST], DeepSeek R1's,
        // Granite's): the reply begins behind what the template wrote after the last message. It
        // starts in the reasoning where that leaves a section open; the model may open one itself
        // unless that ends with a closed section, a template's way to ask for no thoughts.
        const auto section = last_reasoning_section(
            output, *reasoning, output.literal_spans.empty() ? 0 : output.literal_spans.back().end);
        result.starts_in_reasoning = section.left_open();
        result.reasoning_open_allowed =
            section.open_end == std::string::npos ||
            (section.close != std::string::npos &&
             source.find_first_not_of(" \t\r\n", section.close + reasoning->close.size()) !=
                 std::string_view::npos);
    }

    // Each media input contributes one complete placeholder in input order: Qwen's pad inside its
    // vision wrapper, or Gemma 4's bare <|image|> (the processor adds its own delimiters).
    for (std::size_t pos = 0; pos < source.size();) {
        const auto image = find_marker(output, "<|image_pad|>", pos);
        const auto video = find_marker(output, "<|video_pad|>", pos);
        const auto gemma = find_marker(output, "<|image|>", pos);
        if (gemma != std::string::npos && gemma < std::min(image, video)) {
            constexpr std::string_view token = "<|image|>";
            if (!template_bytes(output, gemma, gemma + token.size())) {
                throw std::invalid_argument("chat template media marker is not template text");
            }
            const auto index = result.media_placeholders.size();
            if (index >= media.size() || media[index] != Modality::Image) {
                throw std::invalid_argument(
                    "chat template media placeholders must match input count, type and order");
            }
            result.media_placeholders.push_back(
                {{gemma, gemma + token.size()}, Modality::Image, index, VisionStyle::Gemma4});
            pos = gemma + token.size();
            continue;
        }
        const auto pad = std::min(image, video);
        if (pad == std::string::npos) break;
        const auto modality = pad == image ? Modality::Image : Modality::Video;
        const std::string_view token =
            modality == Modality::Image ? "<|image_pad|>" : "<|video_pad|>";
        if (pad < kVisionStart.size() ||
            source.substr(pad - kVisionStart.size(), kVisionStart.size()) != kVisionStart ||
            source.substr(pad + token.size(), kVisionEnd.size()) != kVisionEnd ||
            !template_bytes(output, pad - kVisionStart.size(),
                            pad + token.size() + kVisionEnd.size())) {
            throw std::invalid_argument(
                "chat template media pad requires a complete Qwen vision wrapper");
        }
        const auto index = result.media_placeholders.size();
        if (index >= media.size() || media[index] != modality) {
            throw std::invalid_argument(
                "chat template media placeholders must match input count, type and order");
        }
        result.media_placeholders.push_back({{pad, pad + token.size()}, modality, index});
        pos = pad + token.size();
    }
    if (result.media_placeholders.size() != media.size()) {
        throw std::invalid_argument("chat template omitted an input media placeholder");
    }
    return result;
}

} // namespace ninferno::models::qwen3_5::frontend
