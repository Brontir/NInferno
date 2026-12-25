#pragma once

#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>

namespace ninferno::text {

// The last T built of a tokenizer's three files, kept for the next caller with the same ones: a
// start counts a tokenizer's ids for its plan, has it built beside its other work and then loads
// it. A caller that comes while it is being built waits for it. T owns everything it decoded (no
// view into the files). Keyed by the bytes themselves, compared whole, so another file of the same
// size is never mistaken for it; one entry, replaced by the next distinct files. Its cost: the
// files' bytes (about 13 MB) and one T stay for the process, also after their model unloads
// (ninferno-ui), until others replace them.
template <class T>
class KeptBuild {
public:
    // The T of the three files, by `build` where it is not kept. A build that throws is not kept.
    template <class Build>
    std::shared_ptr<const T> of(std::string_view json, std::string_view config,
                                std::string_view generation, Build&& build) {
        std::promise<std::shared_ptr<const T>> built;
        std::shared_ptr<Entry> own;
        std::shared_ptr<Entry> kept;
        {
            const std::lock_guard lock(mutex_);
            if (kept_ && kept_->json == json && kept_->config == config &&
                kept_->generation == generation) {
                kept = kept_;
            } else {
                own   = std::make_shared<Entry>(Entry{std::string(json), std::string(config),
                                                    std::string(generation),
                                                    built.get_future().share()});
                kept_ = own;
            }
        }
        if (kept) { return kept->value.get(); }
        try {
            built.set_value(build());
        } catch (...) {
            built.set_exception(std::current_exception());
            const std::lock_guard lock(mutex_);
            if (kept_ == own) { kept_.reset(); }
        }
        return own->value.get();
    }

private:
    struct Entry {
        std::string json, config, generation;
        std::shared_future<std::shared_ptr<const T>> value;
    };

    std::mutex mutex_;
    std::shared_ptr<Entry> kept_;
};

} // namespace ninferno::text
