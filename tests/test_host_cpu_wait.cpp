// The rule by which a launching thread sleeps or spins (core/host_cpu_wait.h), over readings of the
// time it waited for a core: a free host never makes it sleep, a stray turn of another program
// neither; every core busy makes it sleep within a window, and it stays asleep through pauses until
// the host has been free for two seconds.

#include "core/host_cpu_wait.h"

#include <cstdint>
#include <iostream>

namespace {

using ninferno::HostCpuWait;
using Clock = HostCpuWait::Clock;

int failures = 0;

void check(bool condition, const char* message) {
    if (condition) { return; }
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
}

// A thread that reads whenever a reading is due, waiting `share` of the time for a core.
struct Host {
    HostCpuWait rule;
    double now    = 1000.0;
    double waited = 0.0;
    int readings  = 0;

    void run(double seconds, double share, double round = 0.005) {
        for (const double end = now + seconds; now < end;) {
            now += round;
            waited += round * share;
            const Clock::time_point at{
                std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(now))};
            if (!rule.due(at)) { continue; }
            rule.read(static_cast<std::uint64_t>(waited * 1e9), at);
            ++readings;
        }
    }
};

} // namespace

int main() {
    {
        Host host;
        host.run(60.0, 0.0002);
        check(!host.rule.sleeps(), "a host with cores to spare makes the thread sleep");
        check(host.readings <= 241, "the file is read more than four times a second");
        host.waited += 0.003; // one turn of another program
        host.run(1.0, 0.0002);
        check(!host.rule.sleeps(), "a single turn of another program makes it sleep");
    }
    {
        Host host;
        host.run(5.0, 0.0);
        host.run(0.6, 0.05);
        check(host.rule.sleeps(), "it spins on while every core is busy");
        host.run(30.0, 0.008); // what a sleeping thread still waits there
        check(host.rule.sleeps(), "it goes back to spinning under the same load");
        host.now += 600.0; // no request
        host.run(0.3, 0.0);
        check(host.rule.sleeps(), "a pause without requests ends the sleep");
        host.run(1.0, 0.0);
        check(host.rule.sleeps(), "it spins again after a second");
        host.run(1.5, 0.0);
        check(!host.rule.sleeps(), "it sleeps on although the host is free");
    }
    {
        // Another thread's count starts elsewhere: the first reading only sets where it begins.
        Host host;
        host.run(1.0, 0.0);
        host.rule.another_thread();
        host.waited += 5.0;
        host.run(0.6, 0.0);
        check(!host.rule.sleeps(), "the time another thread waited counts");
    }
    std::cout << (failures ? "FAIL" : "OK") << " host_cpu_wait\n";
    return failures ? 1 : 0;
}
