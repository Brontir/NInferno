// What the turns of a conversation compute on a server with few states: the engine, the scheduler
// and the context cache over a model that is nothing but its state (state_only_engine.h), which
// finds every wrong state itself. One lane, the two kept states a server of one lane gets, no host
// memory: one person on a small card.
//
// The prompts are those of a chat template that writes an answer into the history another way than
// it was generated, as Qwen3.5's does. So the next turn goes on from the end of the last question,
// and an edited question from the point before it.

#include "state_only_engine.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
#include <initializer_list>
#include <iostream>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace ninferno::test::state_only;
using ninferno::PromptCacheMarkerKind;
using ninferno::SharedCandidateEvidence;
using ninferno::TokenId;

constexpr std::uint32_t kAnswer = 200; // tokens generated a turn, more than most questions have

struct Text {
    std::uint32_t seed   = 0;
    std::uint32_t tokens = 0;
};

Text new_text(std::uint32_t tokens) {
    static std::uint32_t seed = 0;
    return {.seed = ++seed * 7919U, .tokens = tokens};
}

struct Chat {
    std::uint32_t id     = 0;
    bool keyed           = false; // the client names its conversations
    std::uint32_t system = 0;     // tokens of a system prompt that every chat begins with
    std::vector<Text> texts;      // a question and an answer in turns, the last one a question
    // Of the prompt asked last: its length, where its last question ends and where that begins.
    std::uint32_t prompt = 0, question = 0, before = 0;

    void question_of(std::uint32_t tokens) {
        if (!texts.empty()) { texts.push_back(new_text(90)); }
        texts.push_back(new_text(tokens));
    }

    void other_question_of(std::uint32_t tokens) { texts.back() = new_text(tokens); }
};

// The chat as the frontend hands it over with the marks the server sets: the end of the system
// prompt, the end of the prompt, and the point before the last question.
qwen::PreparedPromptData render(Chat& chat) {
    qwen::PreparedPromptData out;
    const auto append = [&](const std::vector<TokenId>& tokens) {
        out.token_ids.insert(out.token_ids.end(), tokens.begin(), tokens.end());
        out.identity.rewrite_execution_frontiers.push_back(
            static_cast<std::uint32_t>(out.token_ids.size()));
    };
    std::uint32_t order = 0;
    const auto mark     = [&](PromptCacheMarkerKind kind, std::uint32_t frontier) {
        out.context_cache.opportunities.push_back(
            {.kind        = kind,
                 .evidence    = kind == PromptCacheMarkerKind::SharedStablePrefix
                                    ? SharedCandidateEvidence::DefaultAutomatic
                                    : SharedCandidateEvidence::None,
                 .frontier    = frontier,
                 .input_order = order++});
    };
    const std::vector<TokenId> turn_end{'<', '|', '>'};
    if (chat.system != 0) {
        append(prompt(1, chat.system).token_ids);
        append(turn_end);
        mark(PromptCacheMarkerKind::SharedStablePrefix,
             static_cast<std::uint32_t>(out.token_ids.size()));
    }
    for (const Text& text : chat.texts) {
        chat.before = static_cast<std::uint32_t>(out.token_ids.size());
        append(prompt(text.seed, text.tokens).token_ids);
        chat.question = static_cast<std::uint32_t>(out.token_ids.size());
        append(turn_end);
    }
    out.token_ids.insert(out.token_ids.end(), {'a', 'n', 's', ':'});
    chat.prompt = static_cast<std::uint32_t>(out.token_ids.size());
    out.token_types.assign(chat.prompt, 0);
    for (int axis = 0; axis < 3; ++axis) {
        for (std::uint32_t i = 0; i < chat.prompt; ++i) {
            out.positions.push_back(static_cast<std::int32_t>(i));
        }
    }
    out.identity.rewrite_checkpoint = qwen::RewriteCheckpointSpec{
        .kind = qwen::RewriteCheckpointKind::TurnClosure, .frontier = chat.question};
    mark(PromptCacheMarkerKind::SharedStablePrefix, chat.question);
    if (chat.texts.size() > 1) { mark(PromptCacheMarkerKind::PrivateLongAnchor, chat.before); }
    if (chat.keyed) {
        const std::string name = "chat " + std::to_string(chat.id);
        qwen::PreparedSessionKey key;
        key.size = static_cast<std::uint16_t>(name.size());
        std::copy(name.begin(), name.end(), key.bytes.begin());
        out.context_cache.session_key = key;
        out.context_cache.retention   = rt::RetentionClass::LiveSession;
    }
    return out;
}

ninferno::EngineOptions small_server(std::uint32_t lanes, std::uint32_t states,
                                     std::uint32_t host_states = 0) {
    ninferno::EngineOptions options = engine_options(lanes, states);
    options.max_context             = 16384;
    options.kv_capacity             = ninferno::KvCapacityPolicy::explicit_capacity(lanes * 16384U);
    options.context_cache.max_private_continuations = 9;
    options.context_cache.max_shared_prefixes       = 7;
    options.context_cache.host_state_slots          = host_states;
    options.context_cache.host_kv_capacity_bytes    = host_states != 0 ? 64U << 20U : 0U;
    return options;
}

// A server, and what a turn on it computes of its prompt.
class Server {
public:
    explicit Server(std::string name, ninferno::EngineOptions options,
                    std::uint32_t answer = kAnswer, std::int32_t state_dim = 8)
        : name_(std::move(name)), answer_(answer), engine_(std::move(options), state_dim) {}

    // Asks the chat's last question; `known` tokens of its prompt at least need no computing.
    void ask(Chat& chat, std::uint32_t known, const char* what) {
        check(chat, engine_.run(render(chat), answer_), known, what);
    }

    // The tokens it computes of the chat's prompt.
    std::uint32_t computed(Chat& chat, const char* what) {
        const ninferno::GenerationResult answer = engine_.run(render(chat), answer_);
        check(chat, answer, 0, what);
        return chat.prompt - answer.reused_prompt_tokens;
    }

    void next(Chat& chat, std::uint32_t tokens) {
        const std::uint32_t known = chat.question;
        chat.question_of(tokens);
        ask(chat, known, "a next turn");
    }

    // Where states are short a brief question may be read again: the point before it serves an
    // edit too.
    void next_or_question_again(Chat& chat, std::uint32_t tokens) {
        const std::uint32_t known = chat.before;
        chat.question_of(tokens);
        ask(chat, known, "a next turn");
    }

    // The same of two chats at once.
    void next_or_question_again(Chat& one, std::uint32_t tokens, Chat& other,
                                std::uint32_t other_tokens) {
        const std::uint32_t known = one.before, other_known = other.before;
        one.question_of(tokens);
        other.question_of(other_tokens);
        auto first  = engine_.submit(render(one), answer_);
        auto second = engine_.submit(render(other), answer_);
        check(one, first.wait(nullptr, {}), known, "a next turn");
        check(other, second.wait(nullptr, {}), other_known, "a next turn beside it");
    }

    void again(Chat& chat) { ask(chat, chat.question, "the same question again"); }

    void edit(Chat& chat, std::uint32_t tokens) {
        const std::uint32_t known = chat.before;
        chat.other_question_of(tokens);
        ask(chat, known, "the question in other words");
    }

    [[nodiscard]] ninferno::RuntimeStats stats() const { return engine_.stats(); }

private:
    void check(const Chat& chat, const ninferno::GenerationResult& answer, std::uint32_t known,
               const char* what) {
        ++turn_;
        if (answer.reused_prompt_tokens < known) {
            throw std::runtime_error(
                name_ + ", request " + std::to_string(turn_) + ", " + what + ": " +
                std::to_string(chat.prompt - answer.reused_prompt_tokens) + " tokens computed of " +
                std::to_string(chat.prompt) + ", not " + std::to_string(chat.prompt - known));
        }
        const std::vector<std::string> faults = engine_.model().texts.take_faults();
        if (!faults.empty()) { throw std::runtime_error(name_ + ": " + faults.front()); }
    }

    std::string name_;
    std::uint32_t answer_;
    Served engine_;
    int turn_ = 0;
};

constexpr std::initializer_list<std::uint32_t> kQuestions = {400, 120, 40,  300, 60,  900,
                                                             45,  80,  200, 35,  150, 60};

std::string with(const std::string& name, bool keyed) {
    return name + (keyed ? " with a session key" : " without a session key");
}

// Twelve turns, some asked again and some edited: each goes on from the nearest point there was.
void test_one_person(bool keyed) {
    Server server(with("one person", keyed), small_server(1, 2));
    Chat chat{.id = 1, .keyed = keyed};
    for (const std::uint32_t tokens : kQuestions) { server.next(chat, tokens); }
    server.again(chat);
    server.again(chat);
    server.next(chat, 70);
    server.edit(chat, 90);
    server.edit(chat, 60);
    server.next(chat, 110);
    server.again(chat);
    server.next(chat, 50);
    server.edit(chat, 130);
}

// Two conversations in turns, one long and one short: each keeps the state its next turn needs.
void test_two_people(bool keyed) {
    Server server(with("two people", keyed), small_server(1, 2));
    Chat one{.id = 1, .keyed = keyed}, other{.id = 2, .keyed = keyed};
    for (const std::uint32_t tokens : kQuestions) {
        server.next_or_question_again(one, tokens);
        server.next_or_question_again(other, 30U + tokens / 10U);
    }
}

// A long system prompt and two chats, one after the other: the second begins behind the prompt.
void test_new_chat(bool keyed) {
    Server server(with("a new chat", keyed), small_server(1, 2));
    Chat first{.id = 1, .keyed = keyed, .system = 4000},
        second{.id = 2, .keyed = keyed, .system = 4000};
    for (const std::uint32_t tokens : kQuestions) { server.next_or_question_again(first, tokens); }
    second.question_of(150);
    server.ask(second, 4003, "the first turn of a new chat");
}

// Several people in turns behind one system prompt, longer than what any of them adds to it, and
// more people than there are states for. Whoever has no state of their own left goes on from the
// prompt's end: nobody reads it again.
void test_shared_prompt(bool keyed) {
    for (const std::uint32_t people : {2U, 3U}) {
        Server server(
            with(people == 2 ? "two behind one system prompt" : "three behind one system prompt",
                 keyed),
            small_server(1, 2));
        std::vector<Chat> chats;
        for (std::uint32_t person = 0; person < people; ++person) {
            chats.push_back({.id = person + 1, .keyed = keyed, .system = 6000});
        }
        for (const std::uint32_t tokens : kQuestions) {
            for (Chat& chat : chats) {
                const bool first = chat.id == 1 && chat.texts.empty();
                chat.question_of(tokens + 17 * chat.id);
                server.ask(chat, first ? 0U : 6003U, "a turn");
            }
        }
    }
}

// Three and four people in turns, behind a system prompt shorter than what they come to say. Two of
// them have a state, or one beside the prompt's, and it is the same ones at every turn: a server
// that keeps nothing but the system prompt computes more.
void test_people_in_turns(bool keyed) {
    for (const std::uint32_t people : {3U, 4U}) {
        for (const std::uint32_t system : {300U, 1500U}) {
            const std::string name = std::to_string(people) + " people in turns behind " +
                                     std::to_string(system) + " tokens";
            Server server(with(name.c_str(), keyed), small_server(1, 2), 16);
            std::vector<Chat> chats;
            for (std::uint32_t person = 0; person < people; ++person) {
                chats.push_back({.id = person + 1, .keyed = keyed, .system = system});
            }
            std::uint32_t computed = 0, behind_the_prompt = 0;
            for (const std::uint32_t tokens : kQuestions) {
                for (Chat& chat : chats) {
                    chat.question_of(tokens + 7U * chat.id);
                    computed += server.computed(chat, "a turn");
                    behind_the_prompt += chat.prompt - system - 3U;
                }
            }
            if (computed > behind_the_prompt / 10U * 9U) {
                throw std::runtime_error(with(name.c_str(), keyed) + ": " +
                                         std::to_string(computed) + " tokens computed, " +
                                         std::to_string(behind_the_prompt) +
                                         " with the prompt's state alone");
            }
        }
    }
}

// The same two at once, on two lanes with two kept states each.
void test_two_lanes(bool keyed) {
    Server server(with("two people at once", keyed), small_server(2, 4));
    Chat one{.id = 1, .keyed = keyed}, other{.id = 2, .keyed = keyed};
    for (const std::uint32_t tokens : kQuestions) {
        server.next_or_question_again(one, tokens, other, 30U + tokens / 10U);
    }
}

// Forty chats of two turns, the first of four and then their second ones, on a server with the
// places that one of four requests gets. After some twenty requests all are taken; the states of
// each new chat then take those of a chat that is over, and no second turn is read from the start.
void test_forty_chats(bool keyed) {
    ninferno::EngineOptions options                 = small_server(4, 5, 24);
    options.context_cache.max_private_continuations = 12;
    options.context_cache.max_shared_prefixes       = 32;
    Server server(with("forty chats", keyed), options, 16);
    constexpr std::array<std::uint32_t, 3> kFirst{520, 1700, 3390};
    for (std::uint32_t begun = 0; begun < 40; begun += 4) {
        std::vector<Chat> chats;
        for (std::uint32_t id = begun; id < begun + 4; ++id) {
            chats.push_back({.id = id + 1, .keyed = keyed});
            chats.back().question_of(kFirst[id % 3]);
            server.ask(chats.back(), 0, "a first turn");
        }
        for (Chat& chat : chats) { server.next(chat, 40); }
    }
}

// A text fills the KV memory, and nearly all of it is a shared prefix too. The next text leaves it
// early and has room only without that prefix. The pages of both are free when both have let go, no
// sooner: the plan has to count them, or the engine stops at what it did not expect.
void test_both_let_go(bool keyed) {
    ninferno::EngineOptions options = small_server(1, 4);
    options.max_context             = 2048;
    options.kv_capacity             = ninferno::KvCapacityPolicy::explicit_capacity(2048);
    Served engine(options);
    const auto text = [&](std::uint32_t seed, std::uint32_t tokens) {
        qwen::PreparedPromptData out = prompt(seed, tokens, {384});
        if (keyed) { out.context_cache.session_key.emplace().size = 1; }
        out.context_cache.update_session_index = keyed;
        return out;
    };
    auto first = text(7000, 1940), second = text(7001, 500);
    first.context_cache.opportunities.push_back(
        {.kind        = PromptCacheMarkerKind::SharedStablePrefix,
         .evidence    = SharedCandidateEvidence::ExplicitBoundary,
         .frontier    = 1930,
         .input_order = 1});
    first.identity.rewrite_execution_frontiers = {1930};
    std::copy_n(first.token_ids.begin(), 394, second.token_ids.begin());
    (void)engine.run(first, 8);
    const std::uint32_t reused = engine.run(second, 8).reused_prompt_tokens;
    if (reused != 384) {
        throw std::runtime_error(with("both let go", keyed) + ": the text went on from " +
                                 std::to_string(reused) + ", not 384");
    }
    const std::vector<std::string> faults = engine.model().texts.take_faults();
    if (!faults.empty()) { throw std::runtime_error("both let go: " + faults.front()); }
}

// A long question of somebody else sends a conversation's pages to the Host. Then its last question
// is asked in other words, from a point inside a page that the old question's shared prefix holds
// too. The prefix gives way, and the page is the turn's alone, but on the Host: it has to be
// restored and copied, not cut where it lies.
void test_page_on_the_host(bool keyed) {
    ninferno::EngineOptions options           = small_server(1, 2, 8);
    options.max_context                       = 2048;
    options.kv_capacity                       = ninferno::KvCapacityPolicy::explicit_capacity(2048);
    options.context_cache.max_shared_prefixes = 2;
    Server server(with("a page on the Host", keyed), options);
    Chat chat{.id = 1, .keyed = keyed, .system = 300},
        other{.id = 2, .keyed = keyed, .system = 300};
    chat.question_of(505);
    (void)server.computed(chat, "the first turn");
    chat.question_of(413);
    (void)server.computed(chat, "a next turn");
    other.question_of(1098);
    (void)server.computed(other, "somebody else");
    server.edit(chat, 70);
}

// More people than there are Device images, one after another and then all of them again: each
// request takes the image of whoever was here longest ago, and so does what is kept of its prompt.
// Those states are on Host by then, so nobody waits for a copy out, and they are the right ones
// when their turn comes again.
void test_copied_ahead(bool keyed) {
    constexpr std::uint32_t kPeople = 7;
    Server server(with("one after another", keyed), small_server(1, 2, 2 * kPeople), 40);
    std::vector<Chat> chats;
    for (std::uint32_t person = 0; person < kPeople; ++person) {
        chats.push_back({.id = person + 1, .keyed = keyed});
        chats.back().question_of(300 + 20 * person);
        server.ask(chats.back(), 0, "a first turn");
    }
    for (Chat& chat : chats) { server.next(chat, 60); }
    const ninferno::RuntimeStats stats = server.stats();
    const std::uint64_t waited         = stats.state_d2h_count - stats.state_d2h_ahead_count;
    if (stats.state_d2h_count < 2 * kPeople || stats.state_h2d_count < kPeople || waited != 0) {
        throw std::runtime_error(with("one after another", keyed) + ": of " +
                                 std::to_string(stats.state_d2h_count) + " states copied to Host " +
                                 std::to_string(waited) + " were waited for, " +
                                 std::to_string(stats.state_h2d_count) + " came back");
    }
}

// One Device image, so nothing can be copied beside a request: the state that an answer leaves goes
// to Host while the server idles. The requests come after a pause, and it is enough that one of
// them found its copy.
void test_copied_while_idle(bool keyed) {
    Server server(with("one image", keyed), small_server(1, 0, 16), 4);
    for (std::uint32_t person = 0; person < 8; ++person) {
        Chat chat{.id = person + 1, .keyed = keyed};
        chat.question_of(100 + 20 * person);
        server.ask(chat, 0, "a first turn");
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    const ninferno::RuntimeStats stats = server.stats();
    if (stats.state_d2h_ahead_count == 0) {
        throw std::runtime_error(with("one image", keyed) + ": all of the " +
                                 std::to_string(stats.state_d2h_count) +
                                 " states copied to Host were waited for");
    }
}

// Four long chats, two at a time, take all four Device images, and the state of a system prompt
// goes to Host. The people who come after them, one at a time, all go on from it: the first copies
// it from there, and then it is on the card again.
void test_back_on_the_card(bool keyed) {
    constexpr std::uint32_t kPeople = 12;
    Server server(with("back on the card", keyed), small_server(4, 0, 16), 4);
    std::uint32_t id = 0;
    const auto visit = [&](std::uint32_t known) {
        Chat chat{.id = ++id, .keyed = keyed, .system = 600};
        chat.question_of(60 + 5 * id);
        server.ask(chat, known, "a question behind the system prompt");
    };
    visit(0);
    visit(600);
    std::array<Chat, 4> chats;
    for (Chat& chat : chats) {
        chat.id    = ++id;
        chat.keyed = keyed;
    }
    for (const std::uint32_t tokens : {400U, 300U, 500U}) {
        server.next_or_question_again(chats[0], tokens, chats[1], tokens + 50U);
        server.next_or_question_again(chats[2], tokens + 20U, chats[3], tokens + 70U);
    }
    const std::uint64_t before = server.stats().state_h2d_count;
    for (std::uint32_t person = 0; person < kPeople; ++person) { visit(600); }
    const std::uint64_t copies = server.stats().state_h2d_count - before;
    if (copies == 0 || copies > kPeople / 4) {
        throw std::runtime_error(with("back on the card", keyed) + ": " + std::to_string(copies) +
                                 " of " + std::to_string(kPeople) +
                                 " requests copied the system prompt's state from Host");
    }
}

// People with one question each behind the same system prompt, two long chats at once among the
// first of them, on a server that keeps few states. The system prompt's is the one that each of
// them goes on from: it outlasts the ends of the chats nobody comes back to, and a long chat gives
// up an old point of its own before it.
void system_prompt_outlasts(bool keyed, std::uint32_t host_states, std::uint32_t turns) {
    Server server(with("a system prompt, " + std::to_string(host_states) +
                           " Host states and chats of " + std::to_string(turns) + " turns",
                       keyed),
                  small_server(2, 0, host_states), 4);
    std::uint32_t id = 0;
    const auto visit = [&](std::uint32_t known) {
        Chat chat{.id = ++id, .keyed = keyed, .system = 600};
        chat.question_of(60 + 5 * id);
        server.ask(chat, known, "a question behind the system prompt");
    };
    visit(0);
    visit(600);
    Chat one{.id = ++id, .keyed = keyed}, other{.id = ++id, .keyed = keyed};
    for (std::uint32_t turn = 0; turn < turns; ++turn) {
        const std::uint32_t tokens = 300U + 100U * (turn % 3U);
        server.next_or_question_again(one, tokens, other, tokens + 50U);
    }
    for (std::uint32_t person = 0; person < 20; ++person) { visit(600); }
}

template <std::uint32_t HostStates, std::uint32_t Turns>
void test_system_prompt_outlasts(bool keyed) {
    system_prompt_outlasts(keyed, HostStates, Turns);
}

// One person whose chat outgrows what a server keeps, its states or its places for shared prefixes.
// A turn gives up one end of a turn, not every one there is (#2307) and not the newest, and those
// that are left lie further apart the older they are. So the question `back` turns ago can be put
// in other words, and what is read again is a share of the turns after it.
void long_chat(bool keyed, std::uint32_t lanes, std::uint32_t states, std::uint32_t prefixes,
               std::uint32_t back) {
    constexpr std::uint32_t kTurns = 45, kTurn = 300;
    ninferno::EngineOptions options           = small_server(lanes, 2, states - 2);
    options.context_cache.max_shared_prefixes = prefixes;
    Server server(with("a long chat", keyed), options, 8);
    Chat chat{.id = 1, .keyed = keyed};
    std::uint32_t kept = 0;
    for (std::uint32_t turn = 1; turn <= kTurns; ++turn) {
        chat.question_of(100 + turn);
        (void)server.computed(chat, "a turn");
        const ninferno::RuntimeStats stats = server.stats();
        const std::uint32_t now =
            stats.device_state_occupied_slots + stats.host_state_occupied_slots;
        if (now + 2U < kept) {
            throw std::runtime_error(with("a long chat", keyed) + ": turn " + std::to_string(turn) +
                                     " leaves " + std::to_string(now) + " states of " +
                                     std::to_string(kept));
        }
        kept = std::max(kept, now);
    }
    chat.texts.resize(chat.texts.size() - 2U * back);
    chat.other_question_of(80);
    const std::uint32_t computed = server.computed(chat, "an earlier question in other words");
    if (computed > kTurn * (1U + back / 3U)) {
        throw std::runtime_error(with("a long chat", keyed) + ": the question " +
                                 std::to_string(back) + " turns back computes " +
                                 std::to_string(computed) + " of " + std::to_string(chat.prompt) +
                                 " tokens");
    }
}

void test_long_chat(bool keyed) {
    for (const std::uint32_t back : {6U, 30U}) {
        long_chat(keyed, 1, 10, 20, back);
        long_chat(keyed, 1, 20, 20, back);
        long_chat(keyed, 4, 26, 32, back);
        long_chat(keyed, 4, 10, 9, back);
    }
}

// The same person goes back three questions every five turns, and on from there or on from where
// they were: at most two turns are read again. A named session keeps the branches it has left, as
// conversations that may come back, and those fill the server.
void edits_in_a_long_chat(bool goes_on) {
    constexpr std::uint32_t kTurn             = 300;
    ninferno::EngineOptions options           = small_server(1, 2, goes_on ? 8 : 18);
    options.context_cache.max_shared_prefixes = 20;
    const std::string name = goes_on ? "edits in a long chat" : "questions aside in a long chat";
    Server server(name, options, 8);
    Chat chat{.id = 1};
    const auto at_most = [&](Chat& asked, std::uint32_t most, std::uint32_t turn) {
        const std::uint32_t computed = server.computed(asked, "a turn");
        if (turn > 1 && computed > most) {
            throw std::runtime_error(name + ": at turn " + std::to_string(turn) + " one computes " +
                                     std::to_string(computed) + " of " +
                                     std::to_string(asked.prompt) + " tokens");
        }
    };
    for (std::uint32_t turn = 1; turn <= 60; ++turn) {
        chat.question_of(100 + turn);
        at_most(chat, kTurn, turn);
        if (turn < 10 || turn % 5 != 0) { continue; }
        Chat edited = chat;
        edited.texts.resize(edited.texts.size() - 6U);
        edited.other_question_of(80);
        at_most(edited, 2U * kTurn, turn);
        if (goes_on) { chat = edited; }
    }
}

void test_edits_in_a_long_chat(bool keyed) {
    if (keyed) { return; }
    edits_in_a_long_chat(true);
    edits_in_a_long_chat(false);
}

// One person is silent while one or three others ask their last question again and again in other
// words, for so long that what the silent one's state is expected to save has fallen below a copy
// of it. It is the oldest state there is, and is still kept before the ends that nobody asks for,
// which take every place many times over.
void test_silent_beside_others(bool keyed) {
    if (keyed) { return; } // as above: a branch that a named session has left may come back
    for (const std::uint32_t others : {1U, 3U}) {
        ninferno::EngineOptions options           = small_server(1, 2, 8);
        options.context_cache.max_shared_prefixes = 20;
        Server server("silent beside " + std::to_string(others), options, 8, 4096);
        Chat silent{.id = 1};
        std::vector<Chat> busy;
        for (std::uint32_t i = 0; i < others; ++i) { busy.push_back({.id = i + 2}); }
        for (const std::uint32_t tokens : {90U, 60U}) {
            silent.question_of(tokens);
            (void)server.computed(silent, "a turn of the silent one");
        }
        const std::uint32_t known = silent.question;
        for (std::uint32_t turn = 0; turn < 500; ++turn) {
            Chat& chat = busy[turn % others];
            if (chat.texts.size() < 5U) {
                chat.question_of(100);
            } else {
                chat.other_question_of(100);
            }
            (void)server.computed(chat, "a question of a busy one");
        }
        silent.question_of(70);
        server.ask(silent, known, "the silent one's next turn");
    }
}

// The same with states of 256 MiB, no pause and texts that go on from their answers: a request
// comes while the state it displaces, where its owner goes on, is still on its way to Host. It
// takes the image only when that copy has ended, so everyone's next turn finds what their last one
// left.
void test_displaced_while_it_copies(bool keyed) {
    Served engine(small_server(1, 0, 3), 8192);
    std::vector<std::vector<TokenId>> texts;
    const auto turn = [&](std::uint8_t person) {
        std::vector<TokenId>& text   = texts[person];
        qwen::PreparedPromptData out = prompt(0, static_cast<std::uint32_t>(text.size()));
        out.token_ids                = text;
        if (keyed) {
            qwen::PreparedSessionKey& key = out.context_cache.session_key.emplace();
            key.size                      = 1;
            key.bytes[0]                  = static_cast<char>('a' + person);
        }
        out.context_cache.update_session_index = keyed;
        const auto answer                      = engine.run(std::move(out), 4);
        text.insert(text.end(), answer.generated_token_ids.begin(),
                    answer.generated_token_ids.end());
        return answer.reused_prompt_tokens;
    };
    for (std::uint8_t person = 0; person < 3; ++person) {
        texts.push_back(prompt(person + 1U, 100U + 20U * person).token_ids);
        (void)turn(person);
    }
    for (std::uint8_t person = 0; person < 3; ++person) {
        const auto before = static_cast<std::uint32_t>(texts[person].size()) - 1U;
        const auto more   = prompt(person + 11U, 60).token_ids;
        texts[person].insert(texts[person].end(), more.begin(), more.end());
        const std::uint32_t reused            = turn(person);
        const std::string name                = with("a copy that still runs", keyed);
        const std::vector<std::string> faults = engine.model().texts.take_faults();
        if (!faults.empty()) { throw std::runtime_error(name + ": " + faults.front()); }
        if (reused != before) {
            throw std::runtime_error(name + ": the text went on from " + std::to_string(reused) +
                                     ", not " + std::to_string(before));
        }
    }
}

// A client marks its prompt where the server puts the conversation's anchor. The conversation has
// as many anchors as it may keep and the server as many shared prefixes, so one capture takes the
// place of one of each: it frees two images, and the plan of the capture counts both.
void test_mark_on_the_anchor(bool keyed) {
    for (const std::uint32_t anchors : {1U, 2U}) {
        ninferno::EngineOptions options                         = small_server(1, 6);
        options.context_cache.max_shared_prefixes               = 1;
        options.context_cache.max_long_anchors_per_continuation = anchors;
        Served engine(options);
        std::vector<TokenId> text = prompt(9000, 700).token_ids;
        const auto turn           = [&](PromptCacheMarkerKind kind, std::uint32_t frontier,
                              bool shared_too = false) {
            qwen::PreparedPromptData out = prompt(9000, static_cast<std::uint32_t>(text.size()));
            out.token_ids                = text;
            const auto mark              = [&](PromptCacheMarkerKind at, std::uint32_t order) {
                out.context_cache.opportunities.push_back(
                    {.kind        = at,
                                            .evidence    = at == PromptCacheMarkerKind::SharedStablePrefix
                                                               ? SharedCandidateEvidence::ExplicitBoundary
                                                               : SharedCandidateEvidence::None,
                                            .frontier    = frontier,
                                            .input_order = order});
            };
            mark(kind, 0);
            if (shared_too) { mark(PromptCacheMarkerKind::SharedStablePrefix, 1); }
            if (keyed) { out.context_cache.session_key.emplace().size = 1; }
            out.context_cache.update_session_index = keyed;
            const auto answer                      = engine.run(std::move(out), 4);
            text.insert(text.end(), answer.generated_token_ids.begin(),
                                  answer.generated_token_ids.end());
            const auto more = prompt(static_cast<std::uint32_t>(text.size()), 400).token_ids;
            text.insert(text.end(), more.begin(), more.end());
            return answer.reused_prompt_tokens;
        };
        (void)turn(PromptCacheMarkerKind::SharedStablePrefix, 320);
        for (std::uint32_t kept = 0; kept < anchors; ++kept) {
            (void)turn(PromptCacheMarkerKind::PrivateLongAnchor, 704U + 448U * kept);
        }
        const auto before = static_cast<std::uint32_t>(text.size()) - 401U;
        const std::uint32_t reused =
            turn(PromptCacheMarkerKind::PrivateLongAnchor, (before + 63U) / 64U * 64U, true);
        if (reused != before) {
            throw std::runtime_error(with("a mark on the anchor", keyed) +
                                     ": the turn went on from " + std::to_string(reused) +
                                     ", not " + std::to_string(before));
        }
        const std::vector<std::string> faults = engine.model().texts.take_faults();
        if (!faults.empty()) {
            throw std::runtime_error("a mark on the anchor: " + faults.front());
        }
    }
}

// A conversation that keeps one anchor. The next turn's takes the image of the old one, and
// somebody closes the page while that capture is made, beside another's answer: the old anchor
// comes back as it was, the rows of the drafter's sliding layer too, and the question behind it,
// asked in other words, goes on from there.
void test_closed_in_a_capture(bool keyed) {
    ninferno::EngineOptions options                         = small_server(2, 4);
    options.context_cache.max_long_anchors_per_continuation = 1;
    options.speculative.backend                             = ninferno::SpeculativeBackend::DFlash;
    options.speculative.draft_tokens                        = 3;
    rt::ResolvedRequestOptions request; // the model drafts nothing
    request.execution.speculation = ninferno::RequestSpeculation{.draft_tokens = 0};
    Served engine(options);
    std::mutex mutex;
    std::optional<Served::Core::Submission> leaving;
    bool in_capture          = false; // closed before the capture was whole
    engine.model().in_decode = [&] {  // the other's rounds come between two steps of a capture
        const std::lock_guard lock(mutex);
        if (leaving && engine.program().has_unsettled_state_fork()) {
            in_capture = engine.program().has_context_transaction();
            leaving.reset();
        }
    };
    // A round waits for a capture unless the prompt has held it up too long already.
    engine.model().after_call = [&](std::uint32_t, std::uint32_t, std::size_t) {
        const std::lock_guard lock(mutex);
        if (leaving) { std::this_thread::sleep_for(kPastTheWait); }
    };
    const Served::Core::Submission beside = engine.submit(prompt(1, 64), 300, true, request);
    while (engine.stats().decode_rounds == 0) { std::this_thread::yield(); }
    const auto ask = [&](Chat& chat) {
        return engine.run(render(chat), 4, true, request).reused_prompt_tokens;
    };
    Chat chat{.id = 1, .keyed = keyed};
    chat.question_of(400);
    (void)ask(chat);
    chat.question_of(300);
    (void)ask(chat);
    Chat next = chat;
    next.question_of(200);
    auto asked = render(next);
    // A shared prefix there as well: its page is a copy to wait for.
    asked.context_cache.opportunities.push_back(
        {.kind        = PromptCacheMarkerKind::SharedStablePrefix,
         .evidence    = SharedCandidateEvidence::ExplicitBoundary,
         .frontier    = next.before,
         .input_order = 9});
    {
        const std::lock_guard lock(mutex);
        leaving.emplace(engine.submit(std::move(asked), 4, true, request));
    }
    chat.other_question_of(250);
    const std::uint32_t reused = ask(chat);
    const std::lock_guard lock(mutex);
    const std::string name = with("closed in a capture", keyed);
    if (leaving) { throw std::runtime_error(name + ": no round came between"); }
    if (in_capture && reused != chat.before) {
        throw std::runtime_error(name + ": the other question went on from " +
                                 std::to_string(reused) + ", not " + std::to_string(chat.before));
    }
    const std::vector<std::string> faults = engine.model().texts.take_faults();
    if (!faults.empty()) { throw std::runtime_error(name + ": " + faults.front()); }
}

// The last question sent again while somebody else's answer runs and every state is in use: the
// turn may have to go on from an anchor well before it, and what the conversation holds past that
// anchor goes. The page is closed before the question is read again. The next one has to find a
// conversation that is whole: no point of it past its keys.
void test_closed_on_the_way_back(bool keyed) {
    ninferno::EngineOptions options                         = small_server(2, 4);
    options.prefill_chunk                                   = 128;
    options.context_cache.max_long_anchors_per_continuation = 2;
    Served engine(options);
    std::mutex mutex;
    std::optional<Served::Core::Submission> leaving;
    engine.model().after_call = [&](std::uint32_t, std::uint32_t, std::size_t) {
        const std::lock_guard lock(mutex);
        leaving.reset();
    };
    const auto ask = [&](Chat& chat) { return engine.run(render(chat), 4).reused_prompt_tokens; };
    Chat chat{.id = 1, .keyed = keyed}, other{.id = 2, .keyed = keyed};
    chat.question_of(900);
    (void)ask(chat);
    chat.question_of(300);
    (void)ask(chat);
    for (const std::uint32_t tokens : {290U, 280U}) {
        chat.other_question_of(tokens);
        (void)ask(chat);
    }
    const std::uint32_t anchor = chat.before;
    chat.question_of(10);
    (void)ask(chat);
    other.question_of(300);
    (void)ask(other);
    const std::uint64_t rounds            = engine.stats().decode_rounds;
    const Served::Core::Submission beside = engine.submit(render(other), 4000);
    while (engine.stats().decode_rounds < rounds + 2U) { std::this_thread::yield(); }
    {
        const std::lock_guard lock(mutex);
        leaving.emplace(engine.submit(render(chat), 4));
    }
    chat.question_of(50);
    const std::uint32_t reused = ask(chat);
    const std::string name     = with("closed on the way back", keyed);
    if (reused < anchor) {
        throw std::runtime_error(name + ": the next turn went on from " + std::to_string(reused) +
                                 ", not from " + std::to_string(anchor) + " at least");
    }
    const std::vector<std::string> faults = engine.model().texts.take_faults();
    if (!faults.empty()) { throw std::runtime_error(name + ": " + faults.front()); }
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::cout << "SKIP: no CUDA device\n";
        return 77;
    }
    int failed      = 0;
    const auto test = [&](void (*body)(bool)) {
        for (const bool keyed : {true, false}) {
            try {
                body(keyed);
            } catch (const std::exception& error) {
                std::cerr << "FAIL " << error.what() << "\n";
                ++failed;
            }
        }
    };
    test(test_one_person);
    test(test_two_people);
    test(test_new_chat);
    test(test_shared_prompt);
    test(test_people_in_turns);
    test(test_two_lanes);
    test(test_forty_chats);
    test(test_both_let_go);
    test(test_page_on_the_host);
    test(test_copied_ahead);
    test(test_copied_while_idle);
    test(test_back_on_the_card);
    test(test_system_prompt_outlasts<4, 3>);
    test(test_system_prompt_outlasts<4, 4>);
    test(test_system_prompt_outlasts<4, 5>);
    test(test_system_prompt_outlasts<4, 6>);
    test(test_system_prompt_outlasts<4, 8>);
    test(test_system_prompt_outlasts<6, 3>);
    test(test_system_prompt_outlasts<6, 4>);
    test(test_system_prompt_outlasts<6, 5>);
    test(test_system_prompt_outlasts<6, 6>);
    test(test_system_prompt_outlasts<6, 8>);
    test(test_system_prompt_outlasts<8, 3>);
    test(test_system_prompt_outlasts<8, 4>);
    test(test_system_prompt_outlasts<8, 5>);
    test(test_system_prompt_outlasts<8, 6>);
    test(test_system_prompt_outlasts<8, 8>);
    test(test_long_chat);
    test(test_edits_in_a_long_chat);
    test(test_silent_beside_others);
    test(test_displaced_while_it_copies);
    test(test_mark_on_the_anchor);
    test(test_closed_in_a_capture);
    test(test_closed_on_the_way_back);
    if (failed == 0) { std::cout << "OK conversations\n"; }
    return failed == 0 ? 0 : 1;
}
