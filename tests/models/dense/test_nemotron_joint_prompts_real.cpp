// The prompts of several requests in one call on a real NemotronH with its MTP head: the answers
// of a request alone (joint_prompts_real.h). NINFERNO_TEST_NEMOTRON_ARTIFACT names the artifact,
// NINFERNO_TEST_NEMOTRON_MTP_ARTIFACT the head's, if it is a file of its own; without the first
// the test skips.

#include "../joint_prompts_real.h"

#include <cstdlib>
#include <exception>
#include <iostream>

int main() {
    using namespace ninferno::test::engine_exact;
    const char* artifact = std::getenv("NINFERNO_TEST_NEMOTRON_ARTIFACT");
    if (artifact == nullptr || *artifact == 0) {
        std::cout << "SKIP: set NINFERNO_TEST_NEMOTRON_ARTIFACT\n";
        return 77;
    }
    const char* head = std::getenv("NINFERNO_TEST_NEMOTRON_MTP_ARTIFACT");
    try {
        check_joint_prompts(artifact, "nemotron_h");
        if (head != nullptr && *head != 0) {
            check_joint_prompts(artifact, "nemotron_h with MTP", ninferno::SpeculativeBackend::Mtp,
                                head);
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    return failures == 0 ? 0 : 1;
}
