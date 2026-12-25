// How ninferno-serve ends (core/sys.h, leave): its own work is over while a thread nobody waits for
// is still at work, here in OpenSSL, where the check for a newer release was when a stopped server
// died of a segmentation fault (#1715). Every time the exit code is the program's, and what it
// wrote is in its log. No exit handler runs, except under nsys. No network.

#include "core/sys.h"
#include "product/update/update_check.h"
#include "support/posix.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>

#ifndef _WIN32
#    include <sys/wait.h>
#endif

namespace {

constexpr int kCode  = 7;
constexpr int kTimes = 20;

constexpr int kThreads = 4;

// The server at its end: `log` and `log`.out keep what it wrote and never flushed.
[[noreturn]] void end(const std::string& log, bool profiled) {
    std::FILE* const own = std::fopen(log.c_str(), "w");
    if (own == nullptr || std::freopen((log + ".out").c_str(), "w", stdout) == nullptr) {
        ninferno::sys::leave(1);
    }
    static std::atomic<int> at_work{0};
    const int threads = profiled ? 0 : kThreads; // under exit() they would end it, as in #1715
    for (int i = 0; i < threads; ++i) {
        std::thread([] {
            for (bool first = true;; first = false) {
                (void)ninferno::update::verify_signature("{}", "c2lnbmF0dXJl",
                                                         ninferno::update::release_key());
                if (first) { ++at_work; }
            }
        }).detach();
    }
    while (at_work < threads) { std::this_thread::yield(); }
    (void)std::atexit([] { std::cout << ", its records handed over"; });
    std::fprintf(own, "server ");
    std::cout << "stopped";
    ninferno::sys::leave(kCode);
}

std::string read(const std::string& path) {
    std::stringstream text;
    text << std::ifstream(path).rdbuf();
    return text.str();
}

// A command's exit code, 128 and the signal's number for one a signal ended.
int code_of(const std::string& command) {
    const int status = std::system(command.c_str());
#ifdef _WIN32
    return status;
#else
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
#endif
}

} // namespace

int main(int argc, char** argv) {
    if (argc >= 2) { end(argv[1], argc == 3); }
    std::string directory =
        (std::filesystem::temp_directory_path() / "ninferno-leave-XXXXXX").string();
    if (mkdtemp(directory.data()) == nullptr) {
        std::cerr << "FAIL: no temporary directory\n";
        return 1;
    }
    const std::string log     = (std::filesystem::path(directory) / "log").string();
    const std::string command = '"' + ninferno::sys::self_exe().string() + "\" " + log;
    int failures              = 0;
    const auto expect         = [&](const std::string& run, const std::string& want) {
        const int code            = code_of(run);
        const std::string written = read(log) + read(log + ".out");
        if (code == kCode && written == want) { return; }
        std::cerr << "FAIL: the end left code " << code << " (want " << kCode << ") and wrote '"
                  << written << "' (want '" << want << "')\n";
        ++failures;
    };
    for (int time = 0; time < kTimes; ++time) { expect(command, "server stopped"); }
    setenv("CUDA_INJECTION64_PATH", "none", 1); // as nsys starts a program
    expect(command + " profiled", "server stopped, its records handed over");
    std::filesystem::remove_all(directory);
    std::cout << (failures == 0 ? "leave: all passed\n" : "leave: failed\n");
    return failures == 0 ? 0 : 1;
}
