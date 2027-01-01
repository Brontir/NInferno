// Compare the Python fold to the converter's exact production arithmetic.
#include "convert/numerics.h"
#include <iostream>
#include <fstream>
#include <utility>
#include <vector>
#include <limits>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <algorithm>
using namespace ninferno::convert;
std::vector<char> read(const std::string& path, size_t n) {
    std::ifstream f(path, std::ios::binary);
    std::vector<char> v(n);
    if (!f.read(v.data(), n) || f.peek() != EOF) throw std::runtime_error(path);
    return v;
}
int main(int argc, char** argv) {
    if (argc != 2) throw std::invalid_argument("pass directory with raw and folded matrices");
    const auto dir = std::string(argv[1]) + "/";
    const auto scales = read(dir + "scales.bin", 512);
    constexpr int groups = 1152 * 9;
    for (const auto* name : {"gate", "up"}) {
        const auto src = read(dir + name + ".bin", 128 * groups * 98);
        auto dst = src;
        const auto expected = read(dir + name + ".folded", src.size());
        float mn=std::numeric_limits<float>::max(),mx=0;
        for(int e=0;e<128;++e) {
            float sc;
            std::memcpy(&sc,scales.data() + e*4,4);
            for (int j=e*groups;j<(e+1)*groups;++j) {
                std::uint16_t h;
                std::memcpy(&h,src.data()+j*98,2);
                h=f32_to_f16(f16_to_f32(h)*sc);
                const auto v=std::abs(f16_to_f32(h));
                if (!std::isfinite(v)) return 3;
                mn=std::min(mn,v);mx=std::max(mx,v);
                std::memcpy(dst.data()+j*98,&h,2);
            }
        }
        if(dst!=expected)return 1;
        std::cout << name << " exact " << dst.size() << " bytes " << mn << " to " << mx << "\n";
    }
}
