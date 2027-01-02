// Requests that end before their answer is whole: closed by their clients at any moment, or put
// back into the queue for want of KV, beside others that go on, or failed by a NaN. What they leave
// in the context cache has one owner and lives as long as it does, holds nothing a NaN has touched,
// the other answers are whole, and a prompt sent again goes on from what was read of it. The whole
// engine over a model that is nothing but its state (state_only_engine.h). Then the same of servers
// whose requests share a few pages of sliding rings (EngineOptions::ring_pages): they grow, wait
// for each other, leave their lanes and resume.
//
//   ninferno_qwen3_5_engine_drops_test                      the cases, then forty random servers
//   ninferno_qwen3_5_engine_drops_test SECONDS FIRST_SEED   random servers with ten times the
//                                                           requests, for that long
//   ninferno_qwen3_5_engine_drops_test 0 SEED               one of those, every request told

#include "models/qwen3_5/program/program_impl.h"
#include "state_only_engine.h"
#include "structured/output_constraint.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <initializer_list>
#include <iostream>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace ninferno::models::qwen3_5 {

class ProgramTestAccess {
public:
    static const detail::ProgramImpl& inspect(const Program& program) { return *program.impl_; }
};

} // namespace ninferno::models::qwen3_5

namespace {

using namespace ninferno::test::state_only;
using ninferno::PromptCacheMarkerKind;
using ninferno::SharedCandidateEvidence;
using ninferno::SpeculativeBackend;
using ninferno::TokenId;

// ---- Who holds which StateImage, and the keys below it, between two calls of the model.
void check_images(const detail::ProgramImpl& program) {
    using Role                           = detail::ContinuationSlotRole;
    const detail::StateImageStore& store = *program.state_store;

    struct Image {
        detail::StateImageHandle handle;
        std::uint32_t references = 0; // of checkpoints
        std::uint32_t owners     = 0; // that hold it by none
    };

    struct End {
        detail::StateImageHandle handle;
        std::uint32_t references = 0; // the conversation's own
    };

    std::map<std::uint32_t, Image> images;
    std::vector<End> ends;
    const auto at = [&](detail::StateImageHandle handle, const std::string& holder) -> Image& {
        if (!store.valid(handle)) { throw std::logic_error(holder + " lies in a freed image"); }
        Image& image = images[store.descriptor_index(handle)];
        image.handle = handle;
        return image;
    };
    for (std::size_t slot = 0; slot < program.continuation_slots.size(); ++slot) {
        const Role role = program.continuation_slots[slot].role;
        if (role != Role::Active && role != Role::Catalogued) { continue; }
        const detail::SequenceState& sequence = program.continuation_states[slot];
        const auto& [read, write]             = std::tie(sequence.state.read, sequence.state.write);
        std::uint32_t own                     = 0;
        const std::uint32_t keys =
            sequence.kv ? program.text_kv_addresses->committed_frontier(sequence.kv->text) : 0U;
        const auto point = [&](detail::StateImageHandle state, std::uint32_t frontier,
                               const std::string& name) {
            ++at(state, name).references;
            own += state == read;
            if (frontier > keys) {
                throw std::logic_error(name + " at " + std::to_string(frontier) +
                                       " of a conversation with " + std::to_string(keys) +
                                       " tokens in its keys");
            }
        };
        if (sequence.rewrite_state) {
            point(*sequence.rewrite_state, sequence.rewrite_checkpoint.frontier,
                  "a rewrite checkpoint");
        }
        for (const detail::LongAnchorCheckpoint& anchor : sequence.long_anchors) {
            point(anchor.state, anchor.frontier, "a long anchor");
        }
        if (role == Role::Active) {
            ++at(write, "a running request").owners;
            if (read != write && !sequence.state.borrows_read()) {
                ++at(read, "a running request").owners;
            }
            if (sequence.reserved_state) { ++at(*sequence.reserved_state, "a reserve").owners; }
        } else if (sequence.endpoint_valid) {
            ++at(read, "the end of a conversation").owners;
            ends.push_back({read, own});
        }
    }
    for (std::size_t slot = 0; slot < program.shared_prefix_slots.size(); ++slot) {
        if (program.shared_prefix_slots[slot].role == detail::SharedPrefixSlotRole::Catalogued) {
            ++at(program.shared_prefix_states[slot].state, "a shared prefix").references;
        }
    }
    for (const auto& [index, image] : images) {
        if (store.checkpoint_references(image.handle) != image.references) {
            throw std::logic_error("the store counts other references of an image than there are");
        }
        if (image.owners > 1) { throw std::logic_error("two have one image for their own"); }
    }
    for (const End& end : ends) {
        if (store.checkpoint_references(end.handle) != end.references) {
            throw std::logic_error("a conversation ends in an image that another holds as well");
        }
    }
    if (images.size() != store.occupied()) { throw std::logic_error("nobody holds an image"); }
    detail::DeviceImages held;
    for (const auto& [index, image] : images) {
        held = detail::DeviceImages::both(held, store.device_images(image.handle), std::plus{});
    }
    if (held != store.device_occupied()) {
        throw std::logic_error(
            "the pool counts " + std::to_string(store.device_occupied().ring_pages) +
            " ring pages taken, the images hold " + std::to_string(held.ring_pages));
    }
}

void watch(Served& engine) {
    if (engine.program().has_context_transaction()) { return; }
    try {
        check_images(qwen::ProgramTestAccess::inspect(engine.program()));
    } catch (const std::exception& error) { engine.model().texts.wrong(error.what()); }
}

// Zeros every image nobody holds, `late` from now: what a prompt leaves on the compute stream that
// was closed as it began (#2256). Whoever takes such an image next has to come after it.
void leave_work_on_free_images(Served& engine, std::chrono::microseconds late) {
    const detail::ProgramImpl& program   = qwen::ProgramTestAccess::inspect(engine.program());
    const detail::StateImageStore& store = *program.state_store;
    std::vector<bool> held(program.state_images->slot_count());
    const auto hold = [&](detail::StateImageHandle handle) {
        if (!store.valid(handle)) { return; }
        const detail::StateReplicaResidency at = store.residency(handle);
        if (at == detail::StateReplicaResidency::DeviceOnly ||
            at == detail::StateReplicaResidency::Both) {
            held[static_cast<std::size_t>(store.physical_slot(handle))] = true;
        }
    };
    for (const detail::SequenceState& sequence : program.continuation_states) {
        hold(sequence.state.read);
        hold(sequence.state.write);
        if (sequence.reserved_state) { hold(*sequence.reserved_state); }
        if (sequence.rewrite_state) { hold(*sequence.rewrite_state); }
        for (const detail::LongAnchorCheckpoint& anchor : sequence.long_anchors) {
            hold(anchor.state);
        }
    }
    for (const detail::SharedPrefixState& prefix : program.shared_prefix_states) {
        hold(prefix.state);
    }
    const cudaStream_t stream = program.device.stream;
    CUDA_CHECK(cudaLaunchHostFunc(
        stream,
        [](void* wait) {
            std::this_thread::sleep_for(
                std::chrono::microseconds(reinterpret_cast<std::intptr_t>(wait)));
        },
        reinterpret_cast<void*>(static_cast<std::intptr_t>(late.count()))));
    for (std::size_t slot = 0; slot < held.size(); ++slot) {
        if (!held[slot]) {
            program.state_images->zero_slot(static_cast<std::int32_t>(slot), stream);
        }
    }
}

// ---- What a request is asked, and what it has to answer.
std::vector<TokenId> expected(const std::vector<TokenId>& prompt, std::size_t tokens) {
    Texts texts;
    Text text = 0;
    for (const TokenId token : prompt) { text = texts.after(text, token); }
    std::vector<TokenId> out;
    for (std::size_t i = 0; i < tokens; ++i) {
        out.push_back(answer(text));
        text = texts.after(text, out.back());
    }
    return out;
}

void require(bool right, const std::string& what) {
    if (!right) { throw std::runtime_error(what); }
}

void require_no_fault(Served& engine, const std::string& where) {
    const std::vector<std::string> faults = engine.model().texts.take_faults();
    require(faults.empty(), where + ": " + (faults.empty() ? "" : faults.front()));
    // Those in flight are answered with it, and one that was to be dropped tells nobody.
    require(engine.stats().engine_resets == 0, where + ": the Engine was reset by a failure");
}

// ---- A person sends a prompt and closes the page behind the checkpoint in it, while another
// request is answered. The captured image is that of a shared prefix, of the conversation's own
// anchor, or of both. Then others come, each with a beginning of their own, and push out what the
// cache has no place for.
enum class Checkpoint { Shared, Own, Both };

void dropped_behind_a_capture(std::uint32_t states, std::uint32_t prefixes, Checkpoint checkpoint) {
    constexpr std::uint32_t kAt = 320;
    const std::string where = std::to_string(states) + " kept images, " + std::to_string(prefixes) +
                              " shared prefixes, " +
                              (checkpoint == Checkpoint::Shared ? "a shared prefix"
                               : checkpoint == Checkpoint::Own  ? "an anchor"
                                                                : "both in one image");
    ninferno::EngineOptions options                 = engine_options(2, states);
    options.context_cache.max_shared_prefixes       = prefixes;
    options.context_cache.max_private_continuations = 9;
    Served engine(options);
    const auto question = [&](std::uint32_t person) {
        qwen::PreparedPromptData out =
            checkpoint == Checkpoint::Shared ? prompt(person, 700) : prompt(person, 700, {kAt});
        if (checkpoint != Checkpoint::Own) {
            out.context_cache.opportunities.push_back(
                {.kind        = PromptCacheMarkerKind::SharedStablePrefix,
                 .evidence    = SharedCandidateEvidence::ExplicitBoundary,
                 .frontier    = kAt,
                 .input_order = 1});
        }
        return out;
    };

    // The other request's rounds come between two calls of the prompt. The first of them that finds
    // a lane between two images runs behind the capture. A round waits for a capture unless the
    // prompt has held it up too long already, so the calls take that long.
    std::mutex mutex;
    std::optional<Served::Core::Submission> leaving;
    engine.model().after_call = [&](std::uint32_t, std::uint32_t, std::size_t) {
        watch(engine);
        const std::lock_guard lock(mutex);
        if (leaving) { std::this_thread::sleep_for(kPastTheWait); }
    };
    engine.model().in_decode = [&] {
        watch(engine);
        const std::lock_guard lock(mutex);
        if (leaving && engine.program().has_unsettled_state_fork()) { leaving.reset(); }
    };
    constexpr std::uint32_t kBeside = 300;
    Served::Core::Submission beside = engine.submit(prompt(1, 64), kBeside);
    while (engine.stats().decode_rounds == 0) { std::this_thread::yield(); }
    {
        const std::lock_guard lock(mutex);
        leaving.emplace(engine.submit(question(2), 4));
    }
    for (std::uint32_t person = 3; person <= 11; ++person) {
        const auto asked  = question(person == 11 ? 2 : person);
        const auto ids    = asked.token_ids;
        const auto result = engine.run(asked, 4);
        require(result.generated_token_ids == expected(ids, 4), where + ": a wrong answer");
        // The shared prefix is all that the first request left, and nobody asked for the others.
        require(person != 11 || checkpoint != Checkpoint::Shared ||
                    result.reused_prompt_tokens == kAt,
                where + ": the prompt sent again was read from its beginning");
    }
    {
        const std::lock_guard lock(mutex);
        require(!leaving, where + ": the first request was never dropped");
    }
    require(beside.wait(nullptr, {}).generated_token_ids ==
                expected(prompt(1, 64).token_ids, kBeside),
            where + ": the answer beside it is not whole");
    require_no_fault(engine, where);
}

// ---- The page is closed just as the cache has taken on its `nth` transaction for the prompt and
// has done none of it (#2246). The cache is full of other people's conversations, so a checkpoint
// has to make room for itself first, which it does for a prompt that was asked before. False: there
// was no nth.
bool closed_as_a_transaction_opens(std::uint32_t nth, std::uint32_t states,
                                   std::uint32_t host_states, std::uint32_t prefixes) {
    const std::string where = "transaction " + std::to_string(nth) + ", " + std::to_string(states) +
                              " kept images, " + std::to_string(host_states) + " on the host, " +
                              std::to_string(prefixes) + " shared prefixes";
    ninferno::EngineOptions options                 = engine_options(2, states);
    options.context_cache.host_state_slots          = host_states;
    options.context_cache.host_kv_capacity_bytes    = host_states == 0 ? 0 : 64ULL << 20U;
    options.context_cache.max_shared_prefixes       = prefixes;
    options.context_cache.max_private_continuations = 9;
    Served engine(options);
    std::mutex mutex;
    std::optional<Served::Core::Submission> leaving;
    bool open            = false;
    std::uint32_t opened = 0;
    engine.before_steps([&] {
        if (!std::exchange(open, engine.program().has_context_transaction()) && open) {
            const std::lock_guard lock(mutex);
            if (leaving && opened++ == nth) { leaving.reset(); }
        }
    });
    constexpr std::uint32_t kBefore = 7, kAnswer = 4;
    const auto question = [](std::uint32_t person) { return prompt(person, 1500, {320, 1024}); };
    for (std::uint32_t i = 0; i < kBefore; ++i) { (void)engine.run(question(8U - i), kAnswer); }
    {
        const std::lock_guard lock(mutex);
        leaving.emplace(engine.submit(question(2), kAnswer));
    }
    bool closed = false;
    for (bool ended = false; !closed && !ended; std::this_thread::yield()) {
        const ninferno::RuntimeStats now = engine.stats();
        // An answer's first token comes with its prompt, the others by rounds.
        ended = now.committed_decode_tokens >= (kBefore + 1ULL) * (kAnswer - 1U) &&
                now.running_requests == 0;
        const std::lock_guard lock(mutex);
        closed = !leaving;
        if (ended) { leaving.reset(); }
    }
    const auto ids = question(2).token_ids;
    require(engine.run(question(2), kAnswer).generated_token_ids == expected(ids, kAnswer),
            where + ": a wrong answer to the prompt sent again");
    require_no_fault(engine, where);
    return closed;
}

// ---- Two answers outgrow the KV, and both keep their lanes: one ends where its pages do. It
// may be in a thought whose budget ends just before that, with no room left to close it.
void thought_cut_short() {
    const auto answers = [](std::optional<std::uint32_t> budget) {
        ninferno::EngineOptions options = engine_options(2, 2);
        options.max_context             = 2048;
        options.kv_capacity             = ninferno::KvCapacityPolicy::explicit_capacity(2048);
        options.kv_lease_window         = 256;
        Served engine(options);
        engine.keep_lanes();
        rt::ResolvedRequestOptions request;
        request.execution.thinking.budget = budget;
        std::vector<std::pair<std::vector<TokenId>, Served::Core::Submission>> asked;
        for (std::uint32_t person = 0; person < 2; ++person) {
            auto text                = prompt(person, 300);
            text.starts_in_reasoning = text.thinking_budget_control = true;
            auto ids                                                = text.token_ids;
            asked.emplace_back(std::move(ids), engine.submit(std::move(text), 1500, true, request));
        }
        std::size_t shortest = 1500;
        for (auto& [ids, submission] : asked) {
            const auto got = submission.wait(nullptr, {}).generated_token_ids;
            shortest       = std::min(shortest, got.size());
            require(!got.empty() && (budget || got == expected(ids, got.size())),
                    "a wrong answer on a short pool");
        }
        require_no_fault(engine, "a thought cut short");
        return shortest;
    };
    const std::size_t cut = answers(std::nullopt);
    require(cut < 1500, "both answers had room");
    for (const std::uint32_t before : {1U, 5U, 10U}) { // its close takes ten tokens
        (void)answers(static_cast<std::uint32_t>(cut) - before);
    }
}

// ---- Two answers outgrow the KV, and what each has written so far shapes what it writes next: by
// penalties on tokens it has used, by a grammar, and either with a thought whose budget ends. One
// leaves its lane and resumes from its text. Both are whole, and what they are with room for both.
void shaped_answers_resume() {
    constexpr std::uint32_t kTokensEach = 1500;
    const ninferno::structured::ConstraintCompiler compiler(grammar_vocabulary(), {});
    ninferno::OutputConstraintSpec spec;
    spec.kind       = ninferno::OutputConstraintKind::Regex;
    spec.definition = "([a-m]{3}[n-z]{2}){300}";
    const auto grammar =
        std::make_shared<const ninferno::OutputConstraint>(compiler.compile(spec), &compiler);

    struct Shape {
        std::string name;
        float repetition = 1.0F, presence = 0.0F, frequency = 0.0F;
        bool constrained = false;
        std::optional<std::uint32_t> budget;
    };

    for (const Shape& shape : {
             Shape{.name = "a repetition penalty", .repetition = 1.3F},
             Shape{.name = "a presence penalty", .presence = 2.0F},
             Shape{.name = "a frequency penalty", .frequency = 0.15F},
             Shape{.name = "all three", .repetition = 1.3F, .presence = 1.0F, .frequency = 0.1F},
             Shape{.name = "a frequency penalty and a thought", .frequency = 0.15F, .budget = 200U},
             Shape{.name = "a grammar", .constrained = true},
             Shape{.name = "a grammar and a penalty", .frequency = 0.3F, .constrained = true},
         }) {
        const auto answers = [&](std::uint32_t capacity) {
            ninferno::EngineOptions options = engine_options(2, 2);
            options.max_context             = 2048;
            options.kv_capacity     = ninferno::KvCapacityPolicy::explicit_capacity(capacity);
            options.kv_lease_window = 256;
            Served engine(options);
            rt::ResolvedRequestOptions request;
            request.execution.sampling.repetition_penalty = shape.repetition;
            request.execution.sampling.presence_penalty   = shape.presence;
            request.execution.sampling.frequency_penalty  = shape.frequency;
            request.execution.thinking.budget             = shape.budget;
            if (shape.constrained) { request.constraint.compiled = grammar; }
            std::vector<Served::Core::Submission> asked;
            for (std::uint32_t person = 0; person < 2; ++person) {
                auto text                = prompt(person, 300);
                text.starts_in_reasoning = text.thinking_budget_control = shape.budget.has_value();
                asked.push_back(engine.submit(std::move(text), kTokensEach, true, request));
            }
            std::vector<std::vector<TokenId>> out;
            for (auto& submission : asked) {
                out.push_back(submission.wait(nullptr, {}).generated_token_ids);
            }
            require_no_fault(engine, shape.name + " on a short pool");
            return out;
        };
        const auto roomy = answers(4096), tight = answers(2048);
        for (std::size_t person = 0; person < 2; ++person) {
            require(roomy[person].size() == kTokensEach,
                    shape.name + ": the answer with room has " +
                        std::to_string(roomy[person].size()) + " tokens");
            const auto part = std::ranges::mismatch(roomy[person], tight[person]).in1;
            require(tight[person] == roomy[person],
                    shape.name + ": an answer of " + std::to_string(tight[person].size()) +
                        " tokens on a short pool is another from token " +
                        std::to_string(part - roomy[person].begin()));
        }
    }
}

// ---- What a closed request leaves, by the server's drafter and by whether the request drafts. A
// request that does not decodes plainly beside a drafter, which follows its prompt all the same.
struct Drafting {
    SpeculativeBackend backend = SpeculativeBackend::None;
    bool plain                 = false;

    // Without rounds of a drafter in this model, an answer that would be drafted has one token: it
    // comes with the prompt.
    [[nodiscard]] std::uint32_t answer() const {
        return plain || backend == SpeculativeBackend::None ? 4 : 1;
    }

    void serve(ninferno::EngineOptions& options) const {
        options.speculative.backend      = backend;
        options.speculative.draft_tokens = backend == SpeculativeBackend::None ? 0 : 3;
    }

    [[nodiscard]] rt::ResolvedRequestOptions ask() const {
        rt::ResolvedRequestOptions request;
        if (plain) {
            request.execution.speculation = ninferno::RequestSpeculation{.draft_tokens = 0};
        }
        return request;
    }

    [[nodiscard]] std::string name() const {
        const std::string drafter = backend == SpeculativeBackend::None  ? "no drafter"
                                    : backend == SpeculativeBackend::Mtp ? "MTP heads"
                                                                         : "DFlash";
        return drafter + (plain ? ", not drafting" : "");
    }
};

// Asks `prompt` again and tells whether it goes on from its token `from` with a right answer.
void ask_again(Served& engine, const Drafting& drafting, const qwen::PreparedPromptData& prompt,
               std::uint32_t from, const std::string& where) {
    const auto result = engine.run(prompt, drafting.answer(), true, drafting.ask());
    require_no_fault(engine, where);
    require(result.generated_token_ids == expected(prompt.token_ids, drafting.answer()),
            where + ": a wrong answer");
    require(result.reused_prompt_tokens == from,
            where + ": a prompt of " + std::to_string(prompt.token_ids.size()) +
                " tokens goes on from token " + std::to_string(result.reused_prompt_tokens) +
                ", not " + std::to_string(from));
}

// ---- A person closes the page while a prompt is read, `calls` calls into it, and sends it again.
// Another sends only as much as was read. Nothing in the prompts is marked, so the closed request
// alone keeps what it has read.
void closed_half_read(std::uint32_t calls, const Drafting& drafting) {
    constexpr std::uint32_t kChunk = 256, kPrompt = 1500;
    const std::uint32_t read        = calls * kChunk;
    ninferno::EngineOptions options = engine_options(1, 4);
    options.prefill_chunk           = kChunk;
    drafting.serve(options);
    Served engine(options);
    std::mutex mutex;
    std::optional<Served::Core::Submission> leaving;
    engine.model().after_call = [&](std::uint32_t, std::uint32_t end, std::size_t) {
        watch(engine);
        const std::lock_guard lock(mutex);
        if (leaving && end >= read) { leaving.reset(); }
    };
    for (const std::uint32_t again : {kPrompt, read}) {
        {
            const std::lock_guard lock(mutex);
            leaving.emplace(
                engine.submit(prompt(again, kPrompt), drafting.answer(), true, drafting.ask()));
        }
        for (bool closed = false; !closed; std::this_thread::yield()) {
            const std::lock_guard lock(mutex);
            closed = !leaving;
        }
        ask_again(engine, drafting, prompt(again, again), read, drafting.name());
    }
}

// ---- The next question of a conversation the server keeps is closed `calls` calls into it. It
// took the conversation for its own, and sent again it goes on from all that was read.
void question_closed_half_read(std::uint32_t calls, const Drafting& drafting) {
    constexpr std::uint32_t kChunk = 256, kAsked = 400, kQuestion = 1500;
    ninferno::EngineOptions options = engine_options(1, 4);
    options.prefill_chunk           = kChunk;
    drafting.serve(options);
    Served engine(options);
    qwen::PreparedPromptData asked = prompt(1, kAsked);
    const auto said =
        engine.run(asked, drafting.answer(), true, drafting.ask()).generated_token_ids;
    const auto kept                   = static_cast<std::uint32_t>(kAsked + said.size() - 1U);
    qwen::PreparedPromptData question = prompt(2, kQuestion);
    std::copy(
        said.begin(), said.end(),
        std::copy(asked.token_ids.begin(), asked.token_ids.end(), question.token_ids.begin()));
    const std::uint32_t read = kept + calls * kChunk;
    std::mutex mutex;
    std::optional<Served::Core::Submission> leaving;
    engine.model().after_call = [&](std::uint32_t, std::uint32_t end, std::size_t) {
        watch(engine);
        const std::lock_guard lock(mutex);
        if (leaving && end >= read) { leaving.reset(); }
    };
    {
        const std::lock_guard lock(mutex);
        leaving.emplace(engine.submit(question, drafting.answer(), true, drafting.ask()));
    }
    for (bool closed = false; !closed; std::this_thread::yield()) {
        const std::lock_guard lock(mutex);
        closed = !leaving;
    }
    ask_again(engine, drafting, question, read, drafting.name() + ", a question half read");
}

// ---- A NaN at token `at` of a prompt with checkpoints at 320 and 512, read `chunk` tokens a call.
// The request fails, or its client closes it before anyone has looked. Sent again, the prompt goes
// on from the last checkpoint in front of the NaN and is answered.
void prompt_with_a_nan(std::uint32_t at, std::uint32_t chunk, bool closed, Checkpoint checkpoint,
                       const Drafting& drafting) {
    constexpr std::uint32_t kPrompt = 1500;
    const std::string where         = drafting.name() + ", a NaN at " + std::to_string(at) +
                              " in calls of " + std::to_string(chunk) + (closed ? ", closed" : "");
    ninferno::EngineOptions options           = engine_options(1, 6);
    options.prefill_chunk                     = chunk;
    options.context_cache.max_shared_prefixes = 4;
    drafting.serve(options);
    Served engine(options);
    const auto question = [&] {
        qwen::PreparedPromptData out =
            checkpoint == Checkpoint::Shared ? prompt(1, kPrompt) : prompt(1, kPrompt, {320, 512});
        for (const std::uint32_t frontier : {320U, 512U}) {
            if (checkpoint == Checkpoint::Own) { break; }
            out.context_cache.opportunities.push_back(
                {.kind        = PromptCacheMarkerKind::SharedStablePrefix,
                 .evidence    = SharedCandidateEvidence::ExplicitBoundary,
                 .frontier    = frontier,
                 .input_order = frontier});
        }
        return out;
    };
    std::mutex mutex;
    std::optional<Served::Core::Submission> leaving;
    engine.model().after_call = [&](std::uint32_t, std::uint32_t end, std::size_t) {
        watch(engine);
        const std::lock_guard lock(mutex);
        if (leaving && end > at) { leaving.reset(); }
    };
    engine.model().nan_at = at;
    if (closed) {
        {
            const std::lock_guard lock(mutex);
            leaving.emplace(engine.submit(question(), drafting.answer(), true, drafting.ask()));
        }
        for (bool gone = false; !gone; std::this_thread::yield()) {
            const std::lock_guard lock(mutex);
            gone = !leaving;
        }
    } else {
        bool failed = false;
        try {
            (void)engine.run(question(), drafting.answer(), true, drafting.ask());
        } catch (const ninferno::RequestError& error) {
            failed = error.kind() == ninferno::RequestErrorKind::NumericalFailure;
        }
        require(failed, where + ": the request did not fail for it");
    }
    require_no_fault(engine, where);
    // What a failed request kept for itself went with it.
    const std::uint32_t last = at < 320 ? 0 : at < 512 ? 320 : 512;
    ask_again(engine, drafting, question(), checkpoint == Checkpoint::Own ? 0 : last, where);
}

// ---- A decode round computes a NaN while the cache has a transaction open for another request's
// prompt: it copies a state of 16 MiB to the host or back, which takes longer than a round. That
// row's request fails; the other answer and the prompt's are whole. False: no round ran beside it.
bool nan_beside_a_transaction(std::uint32_t states, std::uint32_t host_states) {
    const std::string where = "a NaN beside a transaction, " + std::to_string(states) +
                              " kept images, " + std::to_string(host_states) + " on the host";
    ninferno::EngineOptions options                 = engine_options(3, states);
    options.context_cache.host_state_slots          = host_states;
    options.context_cache.host_kv_capacity_bytes    = 64ULL << 20U;
    options.context_cache.max_private_continuations = 9;
    Served engine(options, 2048);
    constexpr std::uint32_t kAnswer = 4, kLong = 1200;
    const auto question = [](std::uint32_t person) { return prompt(person, 1500, {320, 1024}); };
    const auto chat     = [](std::uint32_t person) { return prompt(person, 300); };
    for (std::uint32_t person = 8; person > 1; --person) {
        (void)engine.run(question(person), kAnswer);
    }
    std::atomic<bool> asked{false};
    bool hit                 = false; // the engine's thread's, until every answer is in
    engine.model().in_decode = [&] {
        if (asked && !hit && engine.program().has_context_transaction()) {
            hit = engine.model().nan_in_round = true;
        }
    };
    std::vector<std::pair<std::vector<TokenId>, Served::Core::Submission>> running;
    for (const std::uint32_t person : {20U, 21U}) {
        running.emplace_back(chat(person).token_ids, engine.submit(chat(person), kLong));
    }
    asked = true;
    for (std::uint32_t person = 8; person > 1; --person) {
        require(engine.run(question(person), kAnswer).generated_token_ids ==
                    expected(question(person).token_ids, kAnswer),
                where + ": a wrong answer");
    }
    int failed = 0;
    for (auto& [ids, submission] : running) {
        try {
            require(submission.wait(nullptr, {}).generated_token_ids == expected(ids, kLong),
                    where + ": a wrong answer beside it");
        } catch (const ninferno::RequestError& error) {
            require(error.kind() == ninferno::RequestErrorKind::NumericalFailure,
                    where + ": " + error.what());
            ++failed;
        }
    }
    require(failed == (hit ? 1 : 0), where + ": " + std::to_string(failed) + " requests failed");
    require_no_fault(engine, where);
    for (const std::uint32_t person : {20U, 21U}) {
        require(engine.run(chat(person), kLong).generated_token_ids ==
                    expected(chat(person).token_ids, kLong),
                where + ": a wrong answer to the chat sent again");
    }
    require_no_fault(engine, where);
    return hit;
}

// ---- Two long prompts are read in turns, and a person asks the next question of a conversation
// the server keeps. The page is closed while the question has its lane and waits for its first
// call: the conversation is still there for the question sent again.
void closed_before_its_first_call(const Drafting& drafting) {
    constexpr std::uint32_t kPeople = 24;
    ninferno::EngineOptions options = engine_options(3, kPeople);
    options.prefill_chunk           = 128;
    options.concurrent_prefill      = true;
    drafting.serve(options);
    Served engine(options);
    std::mutex mutex;
    std::optional<Served::Core::Submission> leaving;
    std::uint32_t closed      = 0;
    engine.model().after_call = [&](std::uint32_t begin, std::uint32_t, std::size_t) {
        watch(engine);
        const std::lock_guard lock(mutex);
        for (const detail::RequestControl& request :
             qwen::ProgramTestAccess::inspect(engine.program()).requests) {
            // The question's lane, in another one's call. The long prompts go on from nothing.
            if (leaving && request.prefill && request.prefill->base != 0 &&
                request.prefill->cursor == request.prefill->base &&
                request.prefill->base != begin) {
                leaving.reset();
                ++closed;
            }
        }
    };
    // The question's first call comes at once where the last call was the other long prompt's, so
    // people ask after another number of calls each.
    for (std::uint32_t person = 0; person < kPeople && closed < 3; ++person) {
        qwen::PreparedPromptData asked = prompt(100 + person, 400);
        const auto said =
            engine.run(asked, drafting.answer(), true, drafting.ask()).generated_token_ids;
        const auto kept = static_cast<std::uint32_t>(asked.token_ids.size() + said.size() - 1U);
        qwen::PreparedPromptData question = prompt(200 + person, 900);
        std::copy(
            said.begin(), said.end(),
            std::copy(asked.token_ids.begin(), asked.token_ids.end(), question.token_ids.begin()));
        const std::uint32_t before     = closed;
        Served::Core::Submission first = engine.submit(prompt(300 + person, 3000), 1, false);
        Served::Core::Submission other = engine.submit(prompt(400 + person, 3000), 1, false);
        while (engine.stats().prefilling_requests < 2) { std::this_thread::yield(); }
        const std::uint64_t calls = engine.stats().host_work.prefill_units + person % 4U;
        while (engine.stats().host_work.prefill_units < calls) { std::this_thread::yield(); }
        {
            const std::lock_guard lock(mutex);
            leaving.emplace(engine.submit(question, drafting.answer(), true, drafting.ask()));
        }
        (void)first.wait(nullptr, {});
        (void)other.wait(nullptr, {});
        {
            const std::lock_guard lock(mutex);
            if (leaving) {
                (void)leaving->wait(nullptr, {});
                leaving.reset();
            }
        }
        if (closed != before) { ask_again(engine, drafting, question, kept, drafting.name()); }
    }
    require(closed == 3, drafting.name() + ": no question was closed before its first call");
}

// ---- A person closes the page in the middle of a plain answer and asks again. The end of what was
// said is no place to go on from where the drafter did not follow; the anchor in the prompt is.
void closed_in_its_answer(const Drafting& drafting) {
    constexpr std::uint32_t kAt     = 320;
    ninferno::EngineOptions options = engine_options(1, 4);
    drafting.serve(options);
    Served engine(options);
    std::mutex mutex;
    std::optional<Served::Core::Submission> leaving;
    std::uint32_t rounds     = 0;
    engine.model().in_decode = [&] {
        watch(engine);
        const std::lock_guard lock(mutex);
        if (leaving && ++rounds == 5) { leaving.reset(); }
    };
    {
        const std::lock_guard lock(mutex);
        leaving.emplace(engine.submit(prompt(1, 700, {kAt}), 100, true, drafting.ask()));
    }
    for (bool closed = false; !closed; std::this_thread::yield()) {
        const std::lock_guard lock(mutex);
        closed = !leaving;
    }
    ask_again(engine, drafting, prompt(1, 700, {kAt}), kAt, drafting.name());
}

// ---- Two people ask behind one system prompt, then a dozen behind `systems` others, on a server
// whose catalog of shared prefixes is full with `prefixes`. A new prompt's prefix takes the place
// of the first one, and the last conversation that went on from it goes for its image: the pages
// those two shared are free then, more than the prefix held alone.
void prefix_replaced_with_its_conversation(std::uint32_t states, std::uint32_t host_states,
                                           std::uint32_t prefixes, std::uint32_t systems) {
    ninferno::EngineOptions options = engine_options(1, states);
    options.max_context             = 2048;
    options.kv_capacity             = ninferno::KvCapacityPolicy::explicit_capacity(2048);
    options.context_cache.max_private_continuations = 9;
    options.context_cache.max_shared_prefixes       = prefixes;
    options.context_cache.host_state_slots          = host_states;
    options.context_cache.host_kv_capacity_bytes    = std::size_t{64} << 20U;
    Served engine(options);
    engine.model().after_call = [&](std::uint32_t, std::uint32_t, std::size_t) { watch(engine); };
    engine.model().in_decode  = [&] { watch(engine); };
    for (std::uint32_t person = 0; person < 14; ++person) {
        const bool first          = person < 2;
        const std::uint32_t other = (person - 2U) % systems;
        const std::uint32_t mark  = first ? 916 : 413 + 64 * other;
        qwen::PreparedPromptData asked =
            prompt(100 + person, first ? 1203 + 100 * person : 432 + 64 * person);
        const std::vector<TokenId> system = prompt(first ? 1 : 2 + other, mark).token_ids;
        std::copy(system.begin(), system.end(), asked.token_ids.begin());
        asked.context_cache.opportunities.push_back(
            {.kind        = PromptCacheMarkerKind::SharedStablePrefix,
             .evidence    = SharedCandidateEvidence::ExplicitBoundary,
             .frontier    = mark,
             .input_order = 0});
        const auto ids = asked.token_ids;
        require(engine.run(std::move(asked), 4).generated_token_ids == expected(ids, 4),
                "person " + std::to_string(person) + ": a wrong answer");
        require_no_fault(engine, "person " + std::to_string(person));
    }
}

// ---- Eight people share the ring pages of `pages` each, at least one whole ring, on lanes for
// all. Their answers outgrow the pool: every one is whole all the same, and at the end one text
// alone has the pages of a whole ring. Some requests cannot leave their lane.
constexpr std::uint32_t kRingWindow = 320; // six pages with a call of 65 tokens

void rings_run_short(std::uint32_t pages, std::uint32_t states, bool host) {
    const std::string where = std::to_string(pages) + " ring pages a request, " +
                              std::to_string(states) + " kept images" +
                              (host ? " and a Host tier" : "");
    ninferno::EngineOptions options                 = engine_options(8, states);
    options.ring_pages                              = pages;
    options.kv_lease_window                         = 4096;
    options.max_pending_requests                    = 32;
    options.context_cache.max_private_continuations = 16;
    options.context_cache.max_shared_prefixes       = 4;
    if (host) {
        options.context_cache.host_state_slots       = 16;
        options.context_cache.host_kv_capacity_bytes = std::size_t{64} << 20U;
    }
    Served engine(options, 8, kRingWindow);
    std::uint32_t most = 0, whole = 0;
    engine.model().in_decode = [&] {
        watch(engine);
        const auto& store  = *qwen::ProgramTestAccess::inspect(engine.program()).state_store;
        const auto held    = store.device_occupied();
        const auto ceiling = store.device_capacity();
        most               = std::max(most, held.ring_pages);
        whole              = ceiling.ring_pages;
        if (!held.within(ceiling)) { engine.model().texts.wrong("more ring pages than there are"); }
    };
    engine.model().after_call = [&](std::uint32_t, std::uint32_t, std::size_t) { watch(engine); };

    const ninferno::structured::ConstraintCompiler compiler(grammar_vocabulary(), {});
    ninferno::OutputConstraintSpec spec;
    spec.kind       = ninferno::OutputConstraintKind::Regex;
    spec.definition = "[a-z]{250}";
    rt::ResolvedRequestOptions penalised, constrained;
    penalised.execution.sampling.presence_penalty = 0.001F; // too little to turn an answer
    constrained.constraint.compiled =
        std::make_shared<const ninferno::OutputConstraint>(compiler.compile(spec), &compiler);

    struct Asked {
        std::vector<TokenId> prompt;
        std::uint32_t tokens;
        Served::Core::Submission request;
    };

    std::vector<Asked> asked;
    for (std::uint32_t person = 0; person < 20; ++person) {
        const std::uint32_t kind = person % 5U;
        auto text = kind == 1 ? prompt(person, 700, {320}) : prompt(person, 10 + 17 * kind);
        auto ids  = text.token_ids;
        const std::uint32_t tokens = kind == 3 ? 250U : 200U + 20U * (person % 9U);
        asked.push_back({std::move(ids), tokens,
                         engine.submit(std::move(text), tokens, true,
                                       kind == 2   ? penalised
                                       : kind == 3 ? constrained
                                                   : rt::ResolvedRequestOptions{})});
    }
    for (std::size_t person = 0; person < asked.size(); ++person) {
        const std::vector<TokenId> got =
            asked[person].request.wait(nullptr, {}).generated_token_ids;
        require(got == expected(asked[person].prompt, asked[person].tokens),
                where + ": person " + std::to_string(person) + " has a wrong answer of " +
                    std::to_string(got.size()) + " tokens");
        require_no_fault(engine, where);
    }
    // A request whose pages others need is admitted again.
    const ninferno::RuntimeStats stats = engine.stats();
    require(stats.root_selections + stats.private_endpoint_selections +
                    stats.private_long_anchor_selections + stats.shared_stable_prefix_selections >
                asked.size(),
            where + ": no request left its lane");
    require(whole == std::max(6U, pages * (8U + states)) && most + 2U >= whole,
            where + ": " + std::to_string(most) + " of " + std::to_string(whole) +
                " pages were taken at most");
    const auto alone = prompt(100, 1000);
    const auto ids   = alone.token_ids;
    require(engine.run(alone, 100).generated_token_ids == expected(ids, 100),
            where + ": a long text after them has a wrong answer");
    require_no_fault(engine, where + ", at the end");
}

// ---- One person alone on a server with a small ring pool, `others` before them. The checkpoints
// of their own prompt hold pages that the answer needs, and the Host has no room for those, or none
// at all: they are given up, and the answer is whole.
void alone_on_a_small_pool(std::uint32_t lanes, std::uint32_t states, std::uint32_t host,
                           std::uint32_t pages, std::uint32_t others) {
    ninferno::EngineOptions options = engine_options(lanes, states);
    options.max_context             = 2560;
    options.kv_capacity             = ninferno::KvCapacityPolicy::explicit_capacity(2560U * lanes);
    options.ring_pages              = pages;
    options.kv_lease_window         = 4096;
    options.context_cache.max_private_continuations.reset();
    options.context_cache.max_shared_prefixes.reset();
    options.context_cache.max_long_anchors_per_continuation.reset();
    options.context_cache.host_state_slots       = host;
    options.context_cache.host_kv_capacity_bytes = host == 0 ? 0 : std::size_t{64} << 20U;
    Served engine(options, 8, 1024);
    for (std::uint32_t person = 0; person < others; ++person) {
        (void)engine.run(prompt(10 + person, 900, {448, 832}), 4);
    }
    for (const std::uint32_t length : {300U, 600U, 900U, 1000U}) {
        const auto text = length < 500   ? prompt(length, length, {256})
                          : length < 850 ? prompt(length, length, {256, 512})
                                         : prompt(length, length, {448, 832});
        const auto ids  = text.token_ids;
        const auto got  = engine.run(text, 1200).generated_token_ids;
        require(got == expected(ids, 1200),
                std::to_string(lanes) + " lanes, " + std::to_string(states) + " kept images, " +
                    std::to_string(host) + " on the Host, " + std::to_string(pages) +
                    " ring pages, " + std::to_string(others) +
                    " others: " + std::to_string(got.size()) +
                    " tokens of 1,200 after a prompt of " + std::to_string(length));
        require_no_fault(engine, "alone on a small pool");
    }
}

// What a streamed request was shown, against what its result says.
struct Shown final : ninferno::OutputSink {
    std::string text;
    std::uint32_t starts = 0, prompt = 0, tokens = 0;
    bool back = false; // a count went back or past its end

    void start(ninferno::GenerationStart start) override {
        ++starts;
        prompt = start.prompt.prompt_tokens;
    }

    void progress(ninferno::PromptProgress at) override {
        back = back || at.processed_prompt_tokens > at.total_prompt_tokens ||
               at.total_prompt_tokens != prompt;
    }

    void timing(ninferno::GenerationTimingObservation at) override {
        back   = back || at.generated_tokens < tokens;
        tokens = at.generated_tokens;
    }

    void publish(ninferno::OutputDelta delta) override { text += delta.text; }
};

// ---- Random people on random servers.
struct Random {
    std::uint64_t x;

    std::uint64_t next() {
        std::uint64_t z = x += 0x9E3779B97F4A7C15ULL;
        z               = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
        z               = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31U);
    }

    std::uint32_t from(std::uint32_t low, std::uint32_t high) {
        return low + static_cast<std::uint32_t>(next() % (high - low + 1U));
    }

    bool chance(std::uint32_t percent) { return from(1, 100) <= percent; }

    template <class T>
    T of(std::initializer_list<T> values) {
        return *(values.begin() + from(0, static_cast<std::uint32_t>(values.size()) - 1U));
    }

    std::vector<TokenId> words(std::uint32_t low, std::uint32_t high) {
        return prompt(static_cast<std::uint32_t>(next()), from(low, high)).token_ids;
    }
};

struct Chat {
    std::string name;
    bool keyed = false, hands_back = false, marks = false;
    std::vector<TokenId> text; // up to the end of the last question
    std::vector<std::uint32_t>
        ends; // of a system prompt, then of a question and an answer in turns
    std::vector<TokenId> generated;

    void say(const std::vector<TokenId>& words) {
        text.insert(text.end(), words.begin(), words.end());
        ends.push_back(static_cast<std::uint32_t>(text.size()));
    }

    // Takes back the last `messages`.
    void unsay(std::size_t messages) {
        ends.resize(ends.size() - messages);
        text.resize(ends.back());
    }
};

qwen::PreparedPromptData render(Random& random, const Chat& chat) {
    qwen::PreparedPromptData out = prompt(1, static_cast<std::uint32_t>(chat.text.size()) + 4U);
    std::copy(chat.text.begin(), chat.text.end(), out.token_ids.begin());
    std::copy_n("ans:", 4, out.token_ids.end() - 4);
    const std::uint32_t question             = chat.ends.back();
    out.identity.rewrite_execution_frontiers = chat.ends;
    out.identity.rewrite_checkpoint          = qwen::RewriteCheckpointSpec{
                 .kind     = chat.hands_back ? qwen::RewriteCheckpointKind::ResponseReplay
                                             : qwen::RewriteCheckpointKind::TurnClosure,
                 .frontier = question};
    std::map<std::uint32_t, SharedCandidateEvidence> shared;
    if (chat.marks) { // the client's own, anywhere
        for (int i = 0; i < 3; ++i) {
            shared[chat.ends[random.from(0, static_cast<std::uint32_t>(chat.ends.size()) - 1U)]] =
                SharedCandidateEvidence::ExplicitBoundary;
        }
    } else {
        shared[chat.ends.front()] = SharedCandidateEvidence::DefaultAutomatic;
        shared[random.chance(80) ? question : question + 4U] =
            random.of({SharedCandidateEvidence::DefaultAutomatic,
                       SharedCandidateEvidence::RequestedAutomatic});
    }
    std::uint32_t order = 0;
    for (const auto& [at, evidence] : shared) {
        out.context_cache.opportunities.push_back(
            {.kind        = PromptCacheMarkerKind::SharedStablePrefix,
             .evidence    = evidence,
             .frontier    = at,
             .input_order = order++});
    }
    if (chat.ends.size() > 2) {
        out.context_cache.opportunities.push_back({.kind = PromptCacheMarkerKind::PrivateLongAnchor,
                                                   .frontier    = chat.ends[chat.ends.size() - 2U],
                                                   .input_order = order++});
    }
    if (chat.keyed) {
        qwen::PreparedSessionKey key;
        key.size = static_cast<std::uint16_t>(chat.name.size());
        std::copy(chat.name.begin(), chat.name.end(), key.bytes.begin());
        out.context_cache.session_key          = key;
        out.context_cache.retention            = rt::RetentionClass::LiveSession;
        out.context_cache.update_session_index = true;
    }
    return out;
}

// A request closed after so many calls of a prompt, so many rounds, so many steps the engine takes
// into the Program, or in the round that finds a lane between two images for the so many-th time:
// behind a capture, or before its first call.
struct Drop {
    enum When { Calls, Rounds, Forks, Steps, Transactions } when = Calls; // the last: as one opens

    std::uint32_t left = 0;
    std::optional<Served::Core::Submission> request;
};

struct Totals {
    std::uint64_t servers = 0, requests = 0, dropped = 0, captures = 0, cut = 0;
};

void random_server(std::uint64_t seed, std::uint32_t most_steps, Totals& totals, bool loud,
                   bool rings) {
    Random random{seed * 0x9E3779B97F4A7C15ULL};
    const auto lanes = rings ? random.of({1U, 2U, 3U, 4U, 8U}) : random.of({1U, 2U, 2U, 3U});
    ninferno::EngineOptions options = engine_options(lanes, random.of({1U, 2U, 2U, 3U, 4U, 6U}));
    // Short texts and long answers, which outgrow a pool of rings.
    const bool grows                = rings && random.chance(75);
    options.max_context             = grows ? 2048U : random.of({2048U, 4096U, 8192U});
    options.kv_capacity             = ninferno::KvCapacityPolicy::explicit_capacity(
        options.max_context + 64U * random.from(0, options.max_context / 64U * (lanes - 1U)));
    options.prefill_chunk                  = random.of({128U, 256U, 1024U, 4096U});
    options.concurrent_prefill             = random.chance(30);
    options.kv_lease_window                = random.of({0U, 64U, 256U});
    options.max_pending_requests           = 16;
    options.context_cache.host_state_slots = random.chance(60) ? 0U : random.of({1U, 4U, 18U});
    options.context_cache.host_kv_capacity_bytes =
        options.context_cache.host_state_slots == 0 ? 0U : std::size_t{64} << 20U;
    if (random.chance(50)) { // a server's defaults, or catalogs that fill up
        options.context_cache.max_private_continuations.reset();
        options.context_cache.max_shared_prefixes.reset();
        options.context_cache.max_long_anchors_per_continuation.reset();
    } else {
        options.context_cache.max_private_continuations         = lanes + random.from(0, 8);
        options.context_cache.max_shared_prefixes               = random.from(0, 3);
        options.context_cache.max_long_anchors_per_continuation = random.from(0, 3);
    }
    // This model has no rounds of a drafter, so no request drafts.
    const std::uint32_t kind = random.from(1, 100);
    Drafting drafting;
    if (kind <= 20) { drafting = {SpeculativeBackend::DFlash, true}; }
    if (kind > 80) { drafting = {SpeculativeBackend::Mtp, true}; }
    if (rings) {
        drafting                = {};
        options.kv_lease_window = random.of({256U, 4096U});
        options.ring_pages      = random.of({1U, 1U, 2U, 3U, 5U, 12U});
    }
    drafting.serve(options);
    rt::ResolvedRequestOptions request = drafting.ask();
    if (random.chance(20)) { request.execution.sampling.presence_penalty = 0.001F; }
    // A request that can resume from its text is never cut, whatever the others hold.
    const bool resumes = !rings || !random.chance(20);
    Served engine(options, 8,
                  !rings  ? 0U
                  : grows ? random.of({kRingWindow, 448U, 1024U, 1024U})
                          : random.of({64U, 127U, 128U, kRingWindow, 321U, 1024U}));
    if (!resumes) { engine.keep_lanes(); }
    ++totals.servers;

    std::mutex mutex;
    std::vector<Drop> drops;
    const auto step = [&](Drop::When when) {
        watch(engine);
        const std::lock_guard lock(mutex);
        for (Drop& drop : drops) {
            if (drop.when == when && drop.left-- == 0) { drop.request.reset(); }
        }
        std::erase_if(drops, [](const Drop& drop) { return !drop.request; });
    };
    engine.model().after_call = [&](std::uint32_t, std::uint32_t, std::size_t) {
        step(Drop::Calls);
    };
    engine.model().in_decode = [&] {
        step(Drop::Rounds);
        if (engine.program().has_unsettled_state_fork()) { step(Drop::Forks); }
    };

    bool open = false;
    engine.before_steps([&] {
        step(Drop::Steps);
        if (std::exchange(open, engine.program().has_context_transaction()) || !open) { return; }
        leave_work_on_free_images(engine, std::chrono::microseconds(200));
        const std::lock_guard lock(mutex);
        // Whose it is cannot be seen from here: all of them go.
        std::erase_if(drops, [](const Drop& drop) { return drop.when == Drop::Transactions; });
    });

    const std::uint32_t most_words       = grows ? 60U : options.max_context / 4U;
    const std::vector<TokenId> systems[] = {random.words(20, most_words),
                                            random.words(20, most_words)};
    std::uint32_t named                  = 0;
    const auto new_chat                  = [&] {
        Chat chat{.name       = "chat " + std::to_string(++named),
                                   .keyed      = random.chance(50),
                                   .hands_back = random.chance(30),
                                   .marks      = random.chance(40)};
        chat.say(systems[random.from(0, 1)]);
        chat.say(random.words(1, 200));
        return chat;
    };
    // Goes on with the chat in one of the ways people do, and says which.
    const auto go_on = [&](Chat& chat) -> std::string {
        const std::uint32_t way = random.from(1, 100);
        const bool long_words   = !grows && random.chance(30);
        const auto question     = [&] { return random.words(1, long_words ? 900 : 200); };
        if (way <= 60) {
            std::vector<TokenId> said{'a', 'n', 's', ':'};
            const std::vector<TokenId> words =
                chat.hands_back && !chat.generated.empty() ? chat.generated : random.words(1, 60);
            said.insert(said.end(), words.begin(), words.end());
            chat.say(said);
            chat.say(question());
            return "a next turn";
        }
        if (way <= 75) { return "the same again"; }
        if (way <= 95) {
            // Of the system prompt and the turns after it, one question at least is taken back.
            const auto turns = static_cast<std::uint32_t>(chat.ends.size() / 2U) - 1U;
            chat.unsay(1U + 2U * (random.chance(60) ? 0U : random.from(0, std::min(turns, 3U))));
            chat.say(question());
            return "a question in other words";
        }
        chat = new_chat();
        return "a new chat";
    };

    struct Asked {
        std::size_t chat;
        std::vector<TokenId> prompt;
        std::uint32_t tokens;
        std::string stop;
        bool streamed;
        Served::Core::Submission request;
    };

    std::vector<Chat> chats;
    for (std::uint32_t i = random.from(1, 4); i > 0; --i) { chats.push_back(new_chat()); }
    const std::uint32_t steps = random.from(10, most_steps);
    for (std::uint32_t at = 0; at < steps; ++at) {
        std::vector<Asked> asked;
        for (std::uint32_t i = random.from(1, lanes + 1U); i > 0; --i) {
            const std::size_t who = random.from(0, static_cast<std::uint32_t>(chats.size()) - 1U);
            const std::string how = go_on(chats[who]);
            const auto tokens     = grows ? random.of({15U, 65U, 130U, 300U, 500U, 700U})
                                    : random.chance(80) ? random.from(1, 12)
                                                        : random.from(13, 90);
            if (chats[who].text.size() + tokens + 12U > options.max_context) {
                chats[who] = new_chat();
            }
            qwen::PreparedPromptData data = render(random, chats[who]);
            std::vector<TokenId> ids      = data.token_ids;
            const bool leaves             = random.chance(30);
            if (loud) {
                std::cout << "  " << at << ": " << chats[who].name << ", " << how << ", "
                          << ids.size() << " tokens, answer " << tokens
                          << (leaves ? ", to be dropped" : "") << std::endl;
            }
            chats[who].generated.clear();
            ++totals.requests;
            if (leaves) {
                ++totals.dropped;
                Drop drop{.when = random.of({Drop::Calls, Drop::Rounds, Drop::Forks,
                                             Drop::Transactions, Drop::Steps})};
                drop.left = random.from(0, drop.when == Drop::Steps ? 400 : 4);
                const std::lock_guard lock(mutex);
                drop.request.emplace(engine.submit(std::move(data), tokens, true, request));
                drops.push_back(std::move(drop));
            } else {
                rt::ResolvedRequestOptions own = request;
                std::string stop;
                if (tokens > 4 && random.chance(30)) { // two letters that the answer comes to
                    const std::vector<TokenId> whole = expected(ids, tokens);
                    const std::uint32_t place        = random.from(1, tokens - 3U);
                    stop = {static_cast<char>(whole[place]), static_cast<char>(whole[place + 1U])};
                    own.stop.strings.push_back({.text = stop});
                }
                const bool streamed = random.chance(50);
                auto submission     = engine.submit(std::move(data), tokens, true, own, streamed);
                asked.push_back({who, std::move(ids), tokens, std::move(stop), streamed,
                                 std::move(submission)});
            }
        }
        const std::string where = "step " + std::to_string(at);
        for (Asked& one : asked) {
            Shown shown;
            const ninferno::GenerationResult result =
                one.request.wait(one.streamed ? &shown : nullptr, {});
            const std::vector<TokenId>& got = result.generated_token_ids;
            const std::string said          = where + ": " + std::to_string(one.prompt.size()) +
                                     " tokens in, " + std::to_string(one.tokens) + " asked, " +
                                     std::to_string(got.size()) + " came after " +
                                     std::to_string(result.reused_prompt_tokens) + " reused ones: ";
            const std::vector<TokenId> whole = expected(one.prompt, one.tokens);
            std::string text(whole.begin(), whole.end());
            const std::size_t stop = one.stop.empty() ? std::string::npos : text.find(one.stop);
            const bool stops       = stop != std::string::npos;
            std::size_t want       = stops ? stop + 2U : one.tokens;
            if (stops) { text.resize(stop); }
            // Where every running request lacks pages and none can resume, the newest ends early,
            // and says so.
            const bool cut = got.size() < want;
            if (cut) {
                ++totals.cut;
                require(!resumes && lanes > 1 && !got.empty() &&
                            result.finish_reason == ninferno::FinishReason::DeviceMemory,
                        said + "the answer is cut");
                want = got.size();
                text = std::string(got.begin(), got.end());
            }
            require(got.size() == want && std::equal(got.begin(), got.end(), whole.begin()),
                    said + "wrong tokens");
            require(result.content == text,
                    said + "the content is '" + result.content + "' and not '" + text + "'");
            require(cut || result.finish_reason == (stops ? ninferno::FinishReason::StopString
                                                          : ninferno::FinishReason::OutputLimit),
                    said + "a wrong finish reason");
            require(result.prompt.prompt_tokens == one.prompt.size(),
                    said + "a wrong prompt count");
            require(!one.streamed || (shown.text == text && shown.starts == 1 &&
                                      shown.prompt == one.prompt.size() && !shown.back &&
                                      shown.tokens <= got.size()),
                    said + "the stream showed something else");
            chats[one.chat].generated = got;
        }
        // Whoever was to be dropped and is not yet, now.
        {
            const std::lock_guard lock(mutex);
            drops.clear();
        }
        require_no_fault(engine, where);
    }
    // Nothing keeps memory that nobody holds: a prompt of the whole context has room.
    for (int i = 0; i < 2; ++i) {
        const auto whole =
            prompt(static_cast<std::uint32_t>(random.next()), options.max_context - 4U);
        const auto ids = whole.token_ids;
        require(engine.run(whole, 4, true, request).generated_token_ids == expected(ids, 4),
                "a prompt of the whole context: a wrong answer");
    }
    require_no_fault(engine, "at the end");
    totals.captures += engine.stats().active_captures_completed;
}

} // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::cout << "SKIP: no CUDA device\n";
        return 77;
    }
    using Clock     = std::chrono::steady_clock;
    int failed      = 0;
    const auto test = [&](const std::string& what, const auto& run) {
        try {
            run();
        } catch (const std::exception& error) {
            ++failed;
            std::cout << "FAIL: " << what << ": " << error.what() << std::endl;
        }
    };
    const bool cases = argc < 3;
    if (cases) {
        for (const Checkpoint checkpoint :
             {Checkpoint::Shared, Checkpoint::Own, Checkpoint::Both}) {
            for (const std::uint32_t states : {2U, 3U, 6U}) {
                for (const std::uint32_t prefixes : {1U, 2U, 7U}) {
                    test("a request dropped behind a capture",
                         [&] { dropped_behind_a_capture(states, prefixes, checkpoint); });
                }
            }
        }
        for (const std::uint32_t states : {1U, 2U, 3U}) {
            for (const std::uint32_t host_states : {0U, 2U}) {
                for (const std::uint32_t prefixes : {0U, 2U}) {
                    test("a page closed as a transaction opens", [&] {
                        std::uint32_t nth = 0;
                        while (closed_as_a_transaction_opens(nth, states, host_states, prefixes)) {
                            ++nth;
                        }
                        require(nth != 0, "the prompt had no transaction");
                    });
                }
            }
        }
        test("a NaN beside a transaction", [&] {
            int hits = 0;
            for (const std::uint32_t states : {1U, 2U, 3U}) {
                for (const std::uint32_t host_states : {2U, 6U}) {
                    hits += nan_beside_a_transaction(states, host_states) ? 1 : 0;
                }
            }
            require(hits != 0, "no round ran beside a transaction");
        });
        test("a thought cut short", [&] { thought_cut_short(); });
        test("what an answer has written shapes it", [&] { shaped_answers_resume(); });
        using enum SpeculativeBackend;
        for (const Drafting& drafting :
             {Drafting{None}, {DFlash}, {DFlash, true}, {Mtp}, {Mtp, true}}) {
            for (const std::uint32_t calls : {1U, 2U, 5U}) {
                test("a prompt closed half read", [&] { closed_half_read(calls, drafting); });
            }
            for (const std::uint32_t at : {100U, 400U, 700U}) {
                for (const std::uint32_t chunk : {128U, 1024U}) {
                    for (const Checkpoint checkpoint :
                         {Checkpoint::Shared, Checkpoint::Own, Checkpoint::Both}) {
                        test("a prompt with a NaN",
                             [&] { prompt_with_a_nan(at, chunk, false, checkpoint, drafting); });
                    }
                    test("a prompt with a NaN",
                         [&] { prompt_with_a_nan(at, chunk, true, Checkpoint::Shared, drafting); });
                }
            }
            if (!drafting.plain) { // whose finished answers have no end to go on from
                for (const std::uint32_t calls : {1U, 3U}) {
                    test("a question closed half read",
                         [&] { question_closed_half_read(calls, drafting); });
                }
                test("a question closed before its first call",
                     [&] { closed_before_its_first_call(drafting); });
            }
            if (drafting.answer() > 1) {
                test("an answer closed halfway", [&] { closed_in_its_answer(drafting); });
            }
        }
        for (const bool host : {false, true}) {
            for (const std::uint32_t states : {0U, 3U}) {
                if (!host && states == 0) { continue; } // no place for a checkpoint at all
                for (const std::uint32_t pages : {1U, 2U}) {
                    test("ring pages run short", [&] { rings_run_short(pages, states, host); });
                }
            }
        }
        // Lanes, kept images, images on the Host, ring pages, others before.
        const std::uint32_t pools[][5] = {{1, 1, 0, 1, 0},    {1, 1, 0, 17, 0},  {1, 1, 1, 2, 3},
                                          {2, 0, 16, 12, 24}, {2, 2, 16, 8, 24}, {4, 0, 4, 5, 12},
                                          {8, 2, 0, 1, 4}};
        for (const auto& [lanes, states, host, pages, others] : pools) {
            test("alone on a small pool",
                 [&] { alone_on_a_small_pool(lanes, states, host, pages, others); });
        }
        // Kept images, images on the host, shared prefixes, system prompts after the first.
        const std::uint32_t servers[][4] = {{1, 1, 1, 1}, {1, 1, 1, 2}, {1, 2, 2, 2}, {2, 1, 2, 2}};
        for (const auto& [states, host_states, prefixes, systems] : servers) {
            test("a shared prefix replaced with its conversation", [&] {
                prefix_replaced_with_its_conversation(states, host_states, prefixes, systems);
            });
        }
    }
    const int seconds   = cases ? 0 : std::atoi(argv[1]);
    const bool one      = !cases && seconds == 0;
    std::uint64_t seed  = cases ? 1U : std::strtoull(argv[2], nullptr, 10);
    const auto last     = seed + (one ? 0U : 29U);
    const auto deadline = Clock::now() + std::chrono::seconds(seconds);
    Totals totals;
    for (; cases || one ? seed <= last : Clock::now() < deadline; ++seed) {
        for (const bool rings : {false, true}) {
            if (rings && cases && seed % 3U != 0) { continue; }
            test("random server " + std::to_string(seed) + (rings ? " with rings" : ""),
                 [&] { random_server(seed, cases ? 40 : 400, totals, one, rings); });
        }
    }
    std::cout << totals.servers << " random servers, " << totals.requests << " requests, "
              << totals.dropped << " of them to be dropped, " << totals.captures << " captures, "
              << totals.cut << " answers cut, " << failed << " failures\n";
    return failed == 0 ? 0 : 1;
}
