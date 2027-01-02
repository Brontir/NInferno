from pathlib import Path
import sys
s=(Path(sys.argv[1])/'tests/ops/test_speculative_draft_columns.cpp').read_text(encoding="utf-8")
s=s[s.index('#include "models/qwen3_5'):].replace('#include "ops/op_tester.h"','').replace('using namespace ninferno::test;','').replace('constexpr ops::SpeculativeChoiceLaw kLaw','constexpr struct { float sharpness,cover; } kLaw')
s=s[:s.index('    DeviceBuffer d_choices')]+'    return failures;\n}\n}\nint main(){\n'+s[s.index('    int failures       = 0;\n    std::uint32_t seed = 1;'):]
s=s[:s.index('    for (const int gap :')]+s[s.index('    std::cout << "side drafts:'): ]
s=s.replace('            const plan::DraftColumns got', '            ++comparisons;\n            const plan::DraftColumns got').replace('int g_sides =','int comparisons = 0;\nint g_sides =').replace('    std::cout << "side drafts:', '    std::cout << "comparisons=" << comparisons << "\\n";\n    std::cout << "side drafts:')
Path("host.cpp").write_text(s,encoding="utf-8")
