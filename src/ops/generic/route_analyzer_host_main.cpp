// ninferno_route_analyzer_host: `ninferno-serve route-analyzer` (route_analyzer_tool.h) on the
// host library, no CUDA (#1291): the exam and lab scripts price cells on any machine, and the
// decisions build runs the analyzer's checks. `route-analyzer` as the first argument is skipped,
// so the command line reads as ninferno-serve's.
#include "ops/generic/route_analyzer_tool.h"

#include <cstring>

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "route-analyzer") == 0) {
        return ninferno::tools::route_analyzer_main(argc - 1, argv + 1);
    }
    return ninferno::tools::route_analyzer_main(argc, argv);
}
