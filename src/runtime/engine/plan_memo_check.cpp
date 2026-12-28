#include "runtime/engine/plan_dry_run.h"

#include <cstdlib>
#include <string_view>

namespace ninferno::runtime {

// Apart from plan_dry_run.cpp, which decides and so reads no environment
// (tools/audit/decision_inputs.sh): the check changes no plan.
bool plan_memo_checked() noexcept {
    static const bool on = [] {
        const char* value = std::getenv("NINFERNO_PLAN_MEMO_CHECK");
        return value != nullptr && std::string_view(value) == "1";
    }();
    return on;
}

} // namespace ninferno::runtime
