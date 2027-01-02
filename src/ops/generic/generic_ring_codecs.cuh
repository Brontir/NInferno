#pragma once

// The weight codecs of the int8 ring tile (generic_ring.cuh), and the lane geometry they share.
//
// A codec copies the raw blocks of one 256-value stage into shared memory (AsyncCopies) and decodes
// them after their load, in registers: nothing decoded is written back. It reads of the launch's
// arguments `a` only a.codes, a.high, a.scales, a.k and a.row(r), the weight row behind row r of
// the grid of tiles: neighbouring grid rows need not be neighbours in the weight (SwiGLU
// interleaves its gate and up rows in eights, and the rows past the last repeat it).
//
// What a codec states:
//   kRow      shared bytes a stage holds for one weight row;
//   kGroup    values that share a scale (32, or 16: two MMAs of 16 values instead of one of 32);
//   kPair     which two 32-value blocks lie in the same code bytes and are decoded together:
//             1, blocks 2j and 2j + 1; 2, blocks 4 (j / 2) + j % 2 and that + 2;
//   kMins     the groups of a superblock with a min, 8 of 32 values or 16 of 16; none, 0. Their
//             product with the activation's group sums is a second, BF16 matrix product:
//             whole_min2(x, i, c) has the mins of groups 2c and 2c + 1 in row i, integers, and
//             St::dmin the superblock's -dmin a row, which multiplies the product;
//   kOrder    which values of a 32-value block a lane multiplies, in the two words of its operands:
//             0, values 4c .. 4c + 3 and 16 + 4c .. 19 + 4c (the K-quants' nibbles); 1, values 8c
//             .. 8c + 7 (a grid index is eight values). The quantizer lays the activation out
//             alike;
//   kTable    bytes of the codec's tables, a multiple of 128 at the start of the CTA's shared
//             memory, and tables(tid, threads), a thread's part of filling them (NoTable: none);
//   stage     the copies one thread of the half issues for a stage, through `copies`;
//   Scale     the type of a group's scale: int, the integer that times the superblock's d
//             (St::d) is the unit of the group's codes; float, that unit, where a group has a d of
//             its own;
//   St, begin the lane's scales and what else it keeps for a stage;
//   pair      blocks pair j of the lane's two rows as int8 MMA operands, and the scales of block
//             g's group e in row i, scales[g][e][i].
//
// Every load of shared memory is a plain dereference and every MMA an asm without volatile, so the
// compiler schedules them over each other; a local array is never indexed by a variable (it would
// go to the stack and cost a quarter of the speed).
//
// What a decode costs (SM cycles a warp instruction, the same on Ampere, Ada and Blackwell): a load
// of shared memory 2.4 whatever its width, of a table of 256 words and more 3.5, an ldmatrix of
// four chunks 4.5, integer and FP arithmetic 0.33, a byte permute or an int to float 0.6, the int8
// MMA 4.8. So a decode pays for its loads, and a table that saves arithmetic loses. Every weight
// byte comes by a 16-byte copy past L1: one 8-byte copy through L1 in each row of IQ3_S cost 2 to
// 6 % of the kernel's time at 8 tokens and up to 21 % at 32.

#include "ops/generic/generic_gemm.cuh"
#include "ops/generic/generic_ring_e4m3.cuh"
#include "ops/generic/ggml_iq_tables.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninferno::ops::detail::generic::ring {

// It begins at a multiple of 1024, for entry_address: a tile has no shared memory of its own
// (tables_aligned). Not by its declaration: the linker gives a kernel that has some the largest
// alignment of any such array of the program, and Gemma 4's attention took 1024 bytes a CTA for
// 128.
extern __shared__ __align__(128) std::uint8_t ring_smem[];

__device__ __forceinline__ unsigned shared_address(unsigned offset) {
    return offset + static_cast<unsigned>(__cvta_generic_to_shared(ring_smem));
}

// A thread's copies from global into shared memory, issued under the arithmetic of the unit before
// and waited for at once: all a codec and the kernel know of how the bytes get there (cp.async; an
// architecture without it holds them in registers and stores them in wait).
struct AsyncCopies {
    __device__ __forceinline__ void copy16(unsigned to, const void* from) {
        asm volatile(
            "cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" ::"r"(shared_address(to)),
            "l"(from));
    }

    // The same through L1: bytes that every CTA of the SM copies.
    __device__ __forceinline__ void copy16_cached(unsigned to, const void* from) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(shared_address(to)),
                     "l"(from));
    }

    // A word that lies apart from its row's chunks.
    __device__ __forceinline__ void copy4(unsigned to, const void* from) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(shared_address(to)),
                     "l"(from));
    }

    // Such a word whose sector no neighbouring unit reads.
    __device__ __forceinline__ void copy4_apart(unsigned to, const void* from) { copy4(to, from); }

    __device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;\n" ::); }

    __device__ __forceinline__ void wait() { asm volatile("cp.async.wait_group 0;\n" ::); }
};

// The copies of a unit still to come, as far as the L2: a prefetch for each 32-byte sector their
// chunks begin.
struct SectorReads {
    __device__ __forceinline__ void copy16(unsigned /*to*/, const void* from) const {
        if ((reinterpret_cast<std::uintptr_t>(from) & 16U) == 0) {
            asm volatile("prefetch.global.L2 [%0];\n" ::"l"(from));
        }
    }

    // Eight units' words are one sector.
    __device__ __forceinline__ void copy4(unsigned /*to*/, const void* /*from*/) const {}

    __device__ __forceinline__ void copy4_apart(unsigned /*to*/, const void* from) const {
        asm volatile("prefetch.global.L2 [%0];\n" ::"l"(from));
    }
};

template <class T>
__device__ __forceinline__ T shared_load(unsigned offset) {
    return *reinterpret_cast<const T*>(ring_smem + offset);
}

// The address of a table's entry whose index are the bits `mask` of `word` turned down by `turn`:
// two instructions, where a shift, a mask and the add of the table's place are three. `table` is
// the shared address of the table, a multiple of its size, 1024 at most: ring_smem begins at 0, and
// from sm_100 on behind the 1024 bytes the driver keeps.
__device__ __forceinline__ unsigned entry_address(unsigned word, unsigned turn, unsigned mask,
                                                  unsigned table) {
    return (__funnelshift_r(word, word, turn) & mask) | table;
}

// The entry `At` bytes past such an address. A table does not change once it is filled, so the
// load is free to move (no volatile, no clobber).
template <int At>
__device__ __forceinline__ unsigned table_word(unsigned address) {
    unsigned entry;
    asm("ld.shared.u32 %0, [%1+%2];\n" : "=r"(entry) : "r"(address), "n"(At));
    return entry;
}

__device__ __forceinline__ unsigned table_half(unsigned address) {
    unsigned entry;
    asm("ld.shared.u16 %0, [%1];\n" : "=r"(entry) : "r"(address));
    return entry;
}

__device__ __forceinline__ uint4 ldmatrix4(unsigned offset) {
    uint4 r;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "r"(shared_address(offset)));
    return r;
}

__device__ __forceinline__ float half_value(unsigned bits) {
    return __half2float(*reinterpret_cast<const __half*>(&bits));
}

__device__ __forceinline__ unsigned byte_of(unsigned word, int i) {
    return (word >> (8 * i)) & 255U;
}

// The FP16 d of a block where the scale plane holds two bytes a block: out of the aligned word a
// stage copies of it.
__device__ __forceinline__ float block_d(unsigned word, int block) {
    return half_value(((block & 1) != 0 ? word >> 16 : word) & 0xffffU);
}

// A lane's place in its half of the CTA (two threads a tile row): `tid` the thread there, q its row
// of its warp's eight-row matrices, c its column there. The lane holds the values of tile rows
// 16 warp + q and that + 8.
struct Lane {
    int tid, lane, warp, q, c;
};

__device__ __forceinline__ Lane lane_of(int tid) {
    const int lane = tid & 31;
    return {tid, lane, tid >> 5, lane >> 2, lane & 3};
}

// A plane holds Chunks 16-byte chunks a row and stage. Chunk ch of row r lies at place
// ch ^ bank_shift(r) of its row, so the eight rows of one chunk that an ldmatrix reads fall in
// eight bank groups.
template <int Chunks>
__device__ __forceinline__ int bank_shift(int row) {
    return Chunks == 8 ? row & 7 : Chunks == 4 ? (row >> 1) & 3 : Chunks == 2 ? (row >> 2) & 1 : 0;
}

template <int Chunks>
__device__ __forceinline__ unsigned chunk_at(int row, int chunk) {
    return row * 16 * Chunks + ((chunk ^ bank_shift<Chunks>(row)) << 4);
}

// The superblock s of grid row `row` in a row-major plane of superblocks.
template <class Args>
__device__ __forceinline__ unsigned block_of(const Args& a, int row, int s) {
    return static_cast<unsigned>(a.row(row)) * static_cast<unsigned>(a.k / 256) + s;
}

// One thread's copies of a plane's stage, two threads a row: grid row row0 + r from
// `from + weight row * stride` to shared offset `to`. The products are of 32 bits by 32: an address
// is one instruction then.
template <int Chunks, class Copies, class Args>
__device__ __forceinline__ void stage_plane(Copies& copies, const Args& a, const std::uint8_t* from,
                                            std::size_t stride, int row0, unsigned to, int tid,
                                            int rows) {
    const auto source = [&](const std::uint8_t* plane, unsigned r) {
        return plane + static_cast<std::size_t>(static_cast<unsigned>(a.row(row0 + r))) *
                           static_cast<unsigned>(stride);
    };
    if constexpr (Chunks == 1) {
        if (tid < rows) copies.copy16(to + tid * 16, source(from, tid));
    } else {
        // The same chunk of every (2 rows / Chunks)-th row.
        const unsigned chunk = static_cast<unsigned>(tid) % Chunks;
        const unsigned first = static_cast<unsigned>(tid) / Chunks;
#pragma unroll
        for (int i = 0; i < Chunks / 2; ++i) {
            const unsigned r = first + i * (2 * rows / Chunks);
            copies.copy16(to + chunk_at<Chunks>(r, chunk), source(from + chunk * 16, r));
        }
    }
}

// Chunks ch and ch + 1 (ch even) of the warp's 16 rows of a plane: words x and y are rows q and
// q + 8 of chunk ch, z and w those of chunk ch + 1, bytes 4c .. 4c + 3 of each.
template <int Chunks>
__device__ __forceinline__ uint4 load_chunks(unsigned plane, const Lane& l, int chunk) {
    const int r         = l.warp * 16 + ((l.lane >> 3) & 1) * 8 + (l.lane & 7);
    const unsigned mine = r * 16 * Chunks + (((l.lane >> 4) ^ bank_shift<Chunks>(r)) << 4);
    return ldmatrix4((plane + mine) ^ (chunk << 4));
}

// A codec whose codes are the values themselves.
struct NoTable {
    using Scale                 = int;
    static constexpr int kOrder = 0, kTable = 0;

    __device__ __forceinline__ static void tables(int /*tid*/, int /*threads*/) {}
};

// Q4_K / Q5_K: superblocks of 16 bytes of head (d, dmin, the 6-bit scales and mins), Q5_K's 32
// bytes of high bits, 128 bytes of low nibbles.
template <int Bits>
struct Q45K : NoTable {
    static constexpr int kGroup = 32, kPair = 1;
    // Its 16-bit tiles that quantize their own activation wait with their loads (multiply): left
    // alone Q4_K's keep in the frame what a unit reads back (sm_89: 1 value at 56 columns, 3 and
    // 5 at 64).
    static constexpr bool kDirectWaits = true;
    static constexpr int kMins = 8;
    static constexpr int kHigh = Bits == 5 ? 32 : 0;
    static constexpr int kRow  = 16 + kHigh + 128;

    // Rows q (0) and q + 8 (1): eight 6-bit scales and mins in bytes, d and -dmin.
    struct St {
        unsigned scale[2][2], min[2][2];
        float d[2], dmin[2];
        uint4 high;
    };

    template <class Copies, class Args>
    __device__ __forceinline__ static void stage(Copies& copies, const Args& a, int row0, int s,
                                                 unsigned to, int tid, int rows) {
        const std::uint8_t* block = a.codes + static_cast<std::size_t>(s) * kRow;
        const std::size_t stride  = static_cast<std::size_t>(a.k / 256) * kRow;
        stage_plane<8>(copies, a, block + 16 + kHigh, stride, row0, to, tid, rows);
        if constexpr (Bits == 5) {
            stage_plane<2>(copies, a, block + 16, stride, row0, to + rows * 128, tid, rows);
        }
        stage_plane<1>(copies, a, block, stride, row0, to + rows * (128 + kHigh), tid, rows);
    }

    __device__ __forceinline__ static void head(uint4 h, int i, St& x) {
        x.d[i]        = half_value(h.x & 0xffffU);
        x.dmin[i]     = -half_value(h.x >> 16);
        x.scale[i][0] = h.y & 0x3f3f3f3fU;
        x.scale[i][1] = (h.w & 0x0f0f0f0fU) | ((h.y >> 2) & 0x30303030U);
        x.min[i][0]   = h.z & 0x3f3f3f3fU;
        x.min[i][1]   = ((h.w >> 4) & 0x0f0f0f0fU) | ((h.z >> 2) & 0x30303030U);
    }

    template <class Args>
    __device__ __forceinline__ static void begin(const Args&, int /*row0*/, int /*s*/, unsigned at,
                                                 int rows, const Lane& l, St& x) {
        const unsigned heads = at + rows * (128 + kHigh) + (l.warp * 16 + l.q) * 16;
        head(shared_load<uint4>(heads), 0, x);
        head(shared_load<uint4>(heads + 128), 1, x);
        if constexpr (Bits == 5) x.high = load_chunks<2>(at + rows * 128, l, 0);
    }

    // The mins of groups 2c and 2c + 1 of the lane's row i, six bits each, in two BF16.
    __device__ __forceinline__ static unsigned whole_min2(const St& x, int i, int c) {
        const unsigned w = ((c & 2) != 0 ? x.min[i][1] : x.min[i][0]) >> (16 * (c & 1));
        return __byte_perm(__float_as_uint(static_cast<float>(w & 255U)),
                           __float_as_uint(static_cast<float>((w >> 8) & 255U)), 0x7632);
    }

    __device__ __forceinline__ static void pair(unsigned at, int /*rows*/, const Lane& l, int j,
                                                St& x, unsigned (&codes)[2][4],
                                                Scale (&scales)[2][2][2]) {
        const uint4 low       = load_chunks<8>(at, l, 2 * j);
        const unsigned v[4]   = {low.x, low.y, low.z, low.w};
        const unsigned bit[4] = {x.high.x, x.high.y, x.high.z, x.high.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            codes[0][i] = v[i] & 0x0f0f0f0fU;
            codes[1][i] = (v[i] >> 4) & 0x0f0f0f0fU;
            if constexpr (Bits == 5) {
                codes[0][i] |= ((bit[i] >> (2 * j)) & 0x01010101U) << 4;
                codes[1][i] |= ((bit[i] >> (2 * j + 1)) & 0x01010101U) << 4;
            }
        }
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            scales[g][0][0] = byte_of(x.scale[0][j >> 1], 2 * (j & 1) + g);
            scales[g][0][1] = byte_of(x.scale[1][j >> 1], 2 * (j & 1) + g);
        }
    }
};

// Q6_K: 128 bytes of low nibbles and 64 of high bit pairs a superblock (codes), 16 int8 scales
// (high), an FP16 d (scales, two bytes a block: copied by the aligned word that holds it).
struct Q6K : NoTable {
    static constexpr int kGroup = 16, kPair = 2;
    static constexpr int kMins = 0;
    static constexpr int kRow  = 128 + 64 + 16 + 4;

    struct St {
        uint4 scale[2];
        float d[2];
        uint4 high;
    };

    template <class Copies, class Args>
    __device__ __forceinline__ static void stage(Copies& copies, const Args& a, int row0, int s,
                                                 unsigned to, int tid, int rows) {
        const auto blocks         = static_cast<std::size_t>(a.k / 256);
        const std::uint8_t* block = a.codes + static_cast<std::size_t>(s) * 192;
        stage_plane<8>(copies, a, block, blocks * 192, row0, to, tid, rows);
        stage_plane<4>(copies, a, block + 128, blocks * 192, row0, to + rows * 128, tid, rows);
        stage_plane<1>(copies, a, a.high + static_cast<std::size_t>(s) * 16, blocks * 16, row0,
                       to + rows * 192, tid, rows);
        if (tid < rows) {
            const std::size_t b = block_of(a, row0 + tid, s);
            copies.copy4(to + rows * 208 + tid * 4, a.scales + ((b * 2) & ~std::size_t{3}));
        }
    }

    template <class Args>
    __device__ __forceinline__ static void begin(const Args& a, int row0, int s, unsigned at,
                                                 int rows, const Lane& l, St& x) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r     = l.warp * 16 + l.q + 8 * i;
            const int block = a.row(row0 + r) * (a.k / 256) + s;
            x.scale[i]      = shared_load<uint4>(at + rows * 192 + r * 16);
            x.d[i]          = block_d(shared_load<unsigned>(at + rows * 208 + r * 4), block);
        }
    }

    // Four codes less 32, as signed bytes: bit 5 flipped is the sign, and v + 6 (v & 0x20) copies
    // it into bits 6 and 7.
    __device__ __forceinline__ static unsigned code(unsigned low, unsigned high, int low_at,
                                                    int high_at) {
        const unsigned v =
            (((low >> low_at) & 0x0f0f0f0fU) | (((high >> high_at) & 0x03030303U) << 4)) ^
            0x20202020U;
        return v + (v & 0x20202020U) * 6U;
    }

    __device__ __forceinline__ static int scale(const St& x, int i, int group) {
        const unsigned w[4] = {x.scale[i].x, x.scale[i].y, x.scale[i].z, x.scale[i].w};
        return static_cast<int>(w[group >> 2] << (24 - 8 * (group & 3))) >> 24;
    }

    __device__ __forceinline__ static void pair(unsigned at, int rows, const Lane& l, int j, St& x,
                                                unsigned (&codes)[2][4], Scale (&scales)[2][2][2]) {
        const int half = j >> 1, u = j & 1;
        if (u == 0) x.high = load_chunks<4>(at + rows * 128, l, 2 * half);
        const uint4 low       = load_chunks<8>(at, l, 2 * j);
        const unsigned v[4]   = {low.x, low.y, low.z, low.w};
        const unsigned bit[4] = {x.high.x, x.high.y, x.high.z, x.high.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            codes[0][i] = code(v[i], bit[i], 0, 2 * u);
            codes[1][i] = code(v[i], bit[i], 4, 2 * u + 4);
        }
#pragma unroll
        for (int g = 0; g < 2; ++g) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int group = 8 * half + 2 * (u + 2 * g) + e;
                scales[g][e][0] = scale(x, 0, group);
                scales[g][e][1] = scale(x, 1, group);
            }
        }
    }
};

// kvalues_iq4nl of four nibbles held in bytes: a byte permute picks among the eight values of each
// half of the table, a second the half by the nibble's top bit.
__device__ __forceinline__ unsigned iq4nl_values(unsigned nibbles) {
    const unsigned t = nibbles | (nibbles >> 4), c = __byte_perm(t, 0U, 0x4420U);
    const unsigned pick = c & 0x7777U, half = ((c & 0x8888U) >> 1) | 0x3210U;
    return __byte_perm(__byte_perm(0xbfad9881U, 0xf6eaddcfU, pick),
                       __byte_perm(0x26190d01U, 0x71594535U, pick), half);
}

// The codes of two blocks whose bytes hold a nibble into kvalues_iq4nl a value: the first block is
// words x and y (its values 0 .. 15 the low nibbles, 16 .. 31 the high ones), the second z and w.
__device__ __forceinline__ void nibble_codes(const uint4& w, unsigned (&codes)[2][4]) {
    codes[0][0] = iq4nl_values(w.x & 0x0f0f0f0fU);
    codes[0][1] = iq4nl_values(w.y & 0x0f0f0f0fU);
    codes[0][2] = iq4nl_values((w.x >> 4) & 0x0f0f0f0fU);
    codes[0][3] = iq4nl_values((w.y >> 4) & 0x0f0f0f0fU);
    codes[1][0] = iq4nl_values(w.z & 0x0f0f0f0fU);
    codes[1][1] = iq4nl_values(w.w & 0x0f0f0f0fU);
    codes[1][2] = iq4nl_values((w.z >> 4) & 0x0f0f0f0fU);
    codes[1][3] = iq4nl_values((w.w >> 4) & 0x0f0f0f0fU);
}

// The FP16 d of block 2j + g out of a row's eight, where a block has a d of its own.
__device__ __forceinline__ float block_d_of(const uint4& d, int j, int g) {
    const unsigned w = j < 2 ? (j == 0 ? d.x : d.y) : (j == 2 ? d.z : d.w);
    return half_value((w >> (16 * g)) & 0xffffU);
}

// IQ4_XS: 128 bytes of nibbles into ggml's kvalues_iq4nl a superblock (codes), the low four bits of
// its eight scales (high), its FP16 d and the scales' two high bits (scales).
struct Iq4Xs : NoTable {
    static constexpr int kGroup = 32, kPair = 1;
    static constexpr int kMins = 0;
    static constexpr int kRow  = 128 + 8;

    struct St {
        unsigned low[2], d_high[2];
        float d[2];
    };

    template <class Copies, class Args>
    __device__ __forceinline__ static void stage(Copies& copies, const Args& a, int row0, int s,
                                                 unsigned to, int tid, int rows) {
        const auto blocks = static_cast<std::size_t>(a.k / 256);
        stage_plane<8>(copies, a, a.codes + static_cast<std::size_t>(s) * 128, blocks * 128, row0,
                       to, tid, rows);
        if (tid < rows) {
            const std::size_t b = block_of(a, row0 + tid, s);
            copies.copy4(to + rows * 128 + tid * 8, a.high + b * 4);
            copies.copy4(to + rows * 128 + tid * 8 + 4, a.scales + b * 4);
        }
    }

    template <class Args>
    __device__ __forceinline__ static void begin(const Args&, int /*row0*/, int /*s*/, unsigned at,
                                                 int rows, const Lane& l, St& x) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const unsigned p = at + rows * 128 + (l.warp * 16 + l.q + 8 * i) * 8;
            x.low[i]         = shared_load<unsigned>(p);
            x.d_high[i]      = shared_load<unsigned>(p + 4);
            x.d[i]           = half_value(x.d_high[i] & 0xffffU);
        }
    }

    __device__ __forceinline__ static void pair(unsigned at, int /*rows*/, const Lane& l, int j,
                                                St& x, unsigned (&codes)[2][4],
                                                Scale (&scales)[2][2][2]) {
        nibble_codes(load_chunks<8>(at, l, 2 * j), codes);
#pragma unroll
        for (int g = 0; g < 2; ++g) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int b     = 2 * j + g;
                const int scale = static_cast<int>(((x.low[i] >> (4 * b)) & 15U) |
                                                   (((x.d_high[i] >> (16 + 2 * b)) & 3U) << 4));
                scales[g][0][i] = scale - 32;
            }
        }
    }
};

// Q8_0 (q8_g32): a 32-value block is its 32 int8 codes (codes) and an FP16 d (scales, two bytes a
// block). A superblock's 256 bytes of codes are two planes of eight chunks: a block is two chunks
// of one of them, which an ldmatrix hands the lanes as the MMA takes them. There is nothing to
// decode.
struct Q8 : NoTable {
    using Scale                 = float;
    static constexpr int kGroup = 32, kPair = 1;
    static constexpr int kMins = 0;
    static constexpr int kRow  = 256 + 16;

    // Rows q (0) and q + 8 (1): the d of the row's eight blocks.
    struct St {
        uint4 d[2];
    };

    template <class Copies, class Args>
    __device__ __forceinline__ static void stage(Copies& copies, const Args& a, int row0, int s,
                                                 unsigned to, int tid, int rows) {
        const auto blocks         = static_cast<std::size_t>(a.k / 256);
        const std::uint8_t* block = a.codes + static_cast<std::size_t>(s) * 256;
        stage_plane<8>(copies, a, block, blocks * 256, row0, to, tid, rows);
        stage_plane<8>(copies, a, block + 128, blocks * 256, row0, to + rows * 128, tid, rows);
        stage_plane<1>(copies, a, a.scales + static_cast<std::size_t>(s) * 16, blocks * 16, row0,
                       to + rows * 256, tid, rows);
    }

    template <class Args>
    __device__ __forceinline__ static void begin(const Args&, int /*row0*/, int /*s*/, unsigned at,
                                                 int rows, const Lane& l, St& x) {
        const unsigned d = at + rows * 256 + (l.warp * 16 + l.q) * 16;
        x.d[0]           = shared_load<uint4>(d);
        x.d[1]           = shared_load<uint4>(d + 128);
    }

    // Blocks 2j and 2j + 1: chunks 4 (j % 2) .. + 3 of plane j / 2.
    __device__ __forceinline__ static void pair(unsigned at, int rows, const Lane& l, int j, St& x,
                                                unsigned (&codes)[2][4], Scale (&scales)[2][2][2]) {
        const unsigned plane = at + (j >> 1) * rows * 128;
        const uint4 first    = load_chunks<8>(plane, l, 4 * (j & 1));
        const uint4 second   = load_chunks<8>(plane, l, 4 * (j & 1) + 2);
        codes[0][0]          = first.x;
        codes[0][1]          = first.y;
        codes[0][2]          = first.z;
        codes[0][3]          = first.w;
        codes[1][0]          = second.x;
        codes[1][1]          = second.y;
        codes[1][2]          = second.z;
        codes[1][3]          = second.w;
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            scales[g][0][0] = block_d_of(x.d[0], j, g);
            scales[g][0][1] = block_d_of(x.d[1], j, g);
        }
    }
};

// IQ4_NL: a 32-value block is 16 bytes of nibbles into ggml's kvalues_iq4nl (codes: value j the low
// nibble of byte j, value 16 + j the high one, so a superblock's 128 bytes lie as IQ4_XS's) and an
// FP16 d (scales, two bytes a block: a chunk a superblock).
struct Iq4Nl : NoTable {
    using Scale                 = float;
    static constexpr int kGroup = 32, kPair = 1;
    static constexpr int kMins = 0;
    static constexpr int kRow  = 128 + 16;

    // Rows q (0) and q + 8 (1): the d of the row's eight blocks.
    struct St {
        uint4 d[2];
    };

    template <class Copies, class Args>
    __device__ __forceinline__ static void stage(Copies& copies, const Args& a, int row0, int s,
                                                 unsigned to, int tid, int rows) {
        const auto blocks = static_cast<std::size_t>(a.k / 256);
        stage_plane<8>(copies, a, a.codes + static_cast<std::size_t>(s) * 128, blocks * 128, row0,
                       to, tid, rows);
        stage_plane<1>(copies, a, a.scales + static_cast<std::size_t>(s) * 16, blocks * 16, row0,
                       to + rows * 128, tid, rows);
    }

    template <class Args>
    __device__ __forceinline__ static void begin(const Args&, int /*row0*/, int /*s*/, unsigned at,
                                                 int rows, const Lane& l, St& x) {
        const unsigned d = at + rows * 128 + (l.warp * 16 + l.q) * 16;
        x.d[0]           = shared_load<uint4>(d);
        x.d[1]           = shared_load<uint4>(d + 128);
    }

    __device__ __forceinline__ static void pair(unsigned at, int /*rows*/, const Lane& l, int j,
                                                St& x, unsigned (&codes)[2][4],
                                                Scale (&scales)[2][2][2]) {
        nibble_codes(load_chunks<8>(at, l, 2 * j), codes);
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            scales[g][0][0] = block_d_of(x.d[0], j, g);
            scales[g][0][1] = block_d_of(x.d[1], j, g);
        }
    }
};

// Q4_0: IQ4_NL's blocks, the value a nibble less 8. The nibble stays in the top half of its byte,
// where it lies or shifted there, so the code is 16 (q - 8), an int8, of a sixteenth of d: a shift
// and one logic operation a word, where q - 8 in the low half takes three and a shift.
struct Q40 : Iq4Nl {
    static constexpr bool kDirectWaits = true; // as Q45K's (sm_89: 3 to 6 values at 56 and at 64)
    __device__ __forceinline__ static void pair(unsigned at, int /*rows*/, const Lane& l, int j,
                                                St& x, unsigned (&codes)[2][4],
                                                Scale (&scales)[2][2][2]) {
        const auto top = [](unsigned w) { return (w ^ 0x80808080U) & 0xf0f0f0f0U; };
        const uint4 w  = load_chunks<8>(at, l, 2 * j);
        codes[0][0]    = top(w.x << 4);
        codes[0][1]    = top(w.y << 4);
        codes[0][2]    = top(w.x);
        codes[0][3]    = top(w.y);
        codes[1][0]    = top(w.z << 4);
        codes[1][1]    = top(w.w << 4);
        codes[1][2]    = top(w.z);
        codes[1][3]    = top(w.w);
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            scales[g][0][0] = block_d_of(x.d[0], j, g) * 0.0625F;
            scales[g][0][1] = block_d_of(x.d[1], j, g) * 0.0625F;
        }
    }
};

// Q4_G64: the signed nibbles of 64 values in their order (codes) and an FP16 d for each 64 (scales:
// two superblocks a chunk, copied with either). Pair j of blocks is group j. A lane's word is eight
// consecutive values, whose nibbles go to the top halves of its two operand words' bytes: 16 times
// the code, of a sixteenth of d.
struct Q4 : NoTable {
    using Scale                 = float;
    static constexpr int kGroup = 32, kPair = 1, kOrder = 1;
    static constexpr int kMins = 0;
    static constexpr int kRow  = 128 + 16;

    // Rows q (0) and q + 8 (1): a sixteenth of the four groups' d, two a word.
    struct St {
        uint2 d[2];
    };

    template <class Copies, class Args>
    __device__ __forceinline__ static void stage(Copies& copies, const Args& a, int row0, int s,
                                                 unsigned to, int tid, int rows) {
        stage_plane<8>(copies, a, a.codes + static_cast<std::size_t>(s) * 128,
                       static_cast<std::size_t>(a.k / 2), row0, to, tid, rows);
        if (tid < rows) {
            const std::size_t chunk = block_of(a, row0 + tid, s) >> 1;
            copies.copy16(to + rows * 128 + tid * 16, a.scales + chunk * 16);
        }
    }

    template <class Args>
    __device__ __forceinline__ static void begin(const Args& a, int row0, int s, unsigned at,
                                                 int rows, const Lane& l, St& x) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int row = l.warp * 16 + l.q + 8 * i;
            x.d[i]        = shared_load<uint2>(at + rows * 128 + row * 16 +
                                               (block_of(a, row0 + row, s) & 1U) * 8);
        }
    }

    __device__ __forceinline__ static void pair(unsigned at, int /*rows*/, const Lane& l, int j,
                                                St& x, unsigned (&codes)[2][4],
                                                Scale (&scales)[2][2][2]) {
        const uint4 w       = load_chunks<8>(at, l, 2 * j);
        const unsigned v[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned even = (v[i] << 4) & 0xf0f0f0f0U, odd = v[i] & 0xf0f0f0f0U;
            codes[i >> 1][i & 1]       = __byte_perm(even, odd, 0x5140);
            codes[i >> 1][2 + (i & 1)] = __byte_perm(even, odd, 0x7362);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float d =
                half_value(((j & 2) != 0 ? x.d[i].y : x.d[i].x) >> (16 * (j & 1)) & 0xffffU) *
                0.0625F;
            scales[0][0][i] = scales[1][0][i] = d;
        }
    }
};

// The published int4 weights of AWQ, GPTQ and compressed-tensors: nibbles of consecutive values, as
// Q4_G64's (codes), and for each Group values an FP16 scale (scales) and a zero point, a byte under
// 128 (high). The code is the nibble less its zero, an int8. Of the planes beside the codes a chunk
// serves several superblocks where they have less than 16 bytes each, copied with each of them.
template <int Group>
struct U4Zp : NoTable {
    static_assert(Group == 32 || Group == 128);
    using Scale                 = float;
    static constexpr int kGroup = 32, kPair = 1, kOrder = 1;
    static constexpr int kMins = 0;
    static constexpr int kRow  = 128 + 16 + 16;
    // The superblocks a chunk of the scales serves, and of the zeros.
    static constexpr unsigned kScaled = Group / 32, kZeroed = Group / 16;

    // Rows q (0) and q + 8 (1): the scales and the zeros of the superblock's groups.
    struct St {
        unsigned d[2][128 / Group], zero[2][Group == 32 ? 2 : 1]; // two scales a word, four zeros
    };

    template <class Copies, class Args>
    __device__ __forceinline__ static void stage(Copies& copies, const Args& a, int row0, int s,
                                                 unsigned to, int tid, int rows) {
        stage_plane<8>(copies, a, a.codes + static_cast<std::size_t>(s) * 128,
                       static_cast<std::size_t>(a.k / 2), row0, to, tid, rows);
        if (tid < rows) {
            const std::size_t block = block_of(a, row0 + tid, s);
            copies.copy16(to + rows * 128 + tid * 16, a.scales + block / kScaled * 16);
            copies.copy16(to + rows * 144 + tid * 16, a.high + block / kZeroed * 16);
        }
    }

    template <class Args>
    __device__ __forceinline__ static void begin(const Args& a, int row0, int s, unsigned at,
                                                 int rows, const Lane& l, St& x) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int row        = l.warp * 16 + l.q + 8 * i;
            const unsigned block = block_of(a, row0 + row, s);
            const unsigned d = at + rows * 128 + row * 16, zero = at + rows * 144 + row * 16;
            if constexpr (Group == 32) {
                const uint4 scales = shared_load<uint4>(d);
                const uint2 zeros  = shared_load<uint2>(zero + block % kZeroed * 8);
                x.d[i][0]          = scales.x;
                x.d[i][1]          = scales.y;
                x.d[i][2]          = scales.z;
                x.d[i][3]          = scales.w;
                x.zero[i][0]       = zeros.x;
                x.zero[i][1]       = zeros.y;
            } else {
                x.d[i][0]    = shared_load<unsigned>(d + block % kScaled * 4);
                x.zero[i][0] = shared_load<std::uint16_t>(zero + block % kZeroed * 2);
            }
        }
    }

    // Four nibbles in bytes, less the zero of each: the sign bit set holds the borrow in its byte.
    __device__ __forceinline__ static unsigned less(unsigned nibbles, unsigned zeros) {
        return (((nibbles & 0x0f0f0f0fU) | 0x80808080U) - zeros) ^ 0x80808080U;
    }

    __device__ __forceinline__ static void pair(unsigned at, int /*rows*/, const Lane& l, int j,
                                                St& x, unsigned (&codes)[2][4],
                                                Scale (&scales)[2][2][2]) {
        const uint4 w       = load_chunks<8>(at, l, 2 * j);
        const unsigned v[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int group = (2 * j + g) * 32 / Group;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const unsigned word = v[2 * g + i];
                const unsigned zeros =
                    __byte_perm(x.zero[i][group >> 2], 0U, 0x1111U * (group & 3));
                const unsigned even = less(word, zeros), odd = less(word >> 4, zeros);
                codes[g][i]     = __byte_perm(even, odd, 0x5140);
                codes[g][2 + i] = __byte_perm(even, odd, 0x7362);
                scales[g][0][i] = half_value((x.d[i][group >> 1] >> (16 * (group & 1))) & 0xffffU);
            }
        }
    }
};

// NVFP4: 128 bytes of E2M1 codes a superblock (codes), two consecutive values a byte, and an E4M3
// scale a 16 values (scales) in tiles of 128 rows by four groups (nvfp4_scale_offset); a row's
// divisor beside them. A 16-byte chunk is a block of 32 values, so a lane's word of it is eight
// consecutive ones (kOrder 1) and a group is the block's of two of the four lane columns.
struct Nvfp4 {
    using Scale                 = float;
    static constexpr int kGroup = 16, kPair = 1, kOrder = 1, kTable = 0;
    static constexpr int kMins = 0;
    static constexpr int kRow  = 128 + 16;

    __device__ __forceinline__ static void tables(int /*tid*/, int /*threads*/) {}

    // Rows q (0) and q + 8 (1): the sixteen scales, and what they are times: half the row's
    // inverse divisor, the codes being twice their values.
    struct St {
        uint4 scale[2];
        float unit[2];
    };

    // A row's scales: four words 512 bytes apart, two a thread.
    template <class Copies, class Args>
    __device__ __forceinline__ static void stage(Copies& copies, const Args& a, int row0, int s,
                                                 unsigned to, int tid, int rows) {
        const auto stride = static_cast<std::size_t>(a.k / 256) * 128;
        stage_plane<8>(copies, a, a.codes + static_cast<std::size_t>(s) * 128, stride, row0, to,
                       tid, rows);
        const int second = tid < rows ? 0 : 1, r = tid - second * rows;
        const std::uint8_t* from = a.scales + nvfp4_scale_offset(a, a.row(row0 + r), 16 * s);
        const unsigned at        = to + rows * 128 + r * 16;
        copies.copy4_apart(at + 8 * second, from + 1024 * second);
        copies.copy4_apart(at + 8 * second + 4, from + 1024 * second + 512);
    }

    template <class Args>
    __device__ __forceinline__ static void begin(const Args& a, int row0, int /*s*/, unsigned at,
                                                 int rows, const Lane& l, St& x) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = l.warp * 16 + l.q + 8 * i;
            x.scale[i]  = shared_load<uint4>(at + rows * 128 + r * 16);
            x.unit[i]   = 0.5F * Nvfp4Decoder::row_scale(a, a.row(row0 + r));
        }
    }

    // Four E2M1 codes (nibble n: code n) as twice their values, in signed bytes: a byte permute
    // picks among the magnitudes 0, 1, 2, 3, 4, 6, 8, 12, another among their negatives, a third
    // between the two by the nibble's top bit.
    __device__ __forceinline__ static unsigned doubled(unsigned nibbles) {
        const unsigned pick = nibbles & 0x7777U, half = ((nibbles & 0x8888U) >> 1) | 0x3210U;
        return __byte_perm(__byte_perm(0x03020100U, 0x0c080604U, pick),
                           __byte_perm(0xfdfeff00U, 0xf4f8fafcU, pick), half);
    }

    __device__ __forceinline__ static float scale_value(unsigned byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        __nv_fp8_e4m3 value;
        value.__x = static_cast<__nv_fp8_storage_t>(byte);
        return static_cast<float>(value);
#else
        return e4m3_scale(byte);
#endif
    }

    __device__ __forceinline__ static void pair(unsigned at, int /*rows*/, const Lane& l, int j,
                                                St& x, unsigned (&codes)[2][4],
                                                Scale (&scales)[2][2][2]) {
        const uint4 w          = load_chunks<8>(at, l, 2 * j);
        const unsigned v[2][2] = {{w.x, w.y}, {w.z, w.w}};
#pragma unroll
        for (int g = 0; g < 2; ++g) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                codes[g][i]     = doubled(v[g][i]);
                codes[g][2 + i] = doubled(v[g][i] >> 16);
            }
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const unsigned s = j < 2 ? (j == 0 ? x.scale[i].x : x.scale[i].y)
                                     : (j == 2 ? x.scale[i].z : x.scale[i].w);
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                scales[n >> 1][n & 1][i] = scale_value(byte_of(s, n)) * x.unit[i];
            }
        }
    }
};

// Q3_K: 32 bytes of hmask then 64 of qs a superblock (codes), twelve bytes of 6-bit scales (high)
// and an FP16 d (scales, two bytes a block). Value l of block 4h + jj is bits 2jj of qs[32h + l],
// less 4 unless bit 4h + jj of hmask[l] is set: -4 .. 3. A scale a 16 values, scale
// 8h + 2jj + l / 16, less 32. The four blocks of a half lie in the same 32 bytes: one ldmatrix a
// half, kept over its two pairs.
struct Q3K : NoTable {
    static constexpr int kGroup = 16, kPair = 2;
    static constexpr int kMins = 0;
    static constexpr int kRow  = 64 + 32 + 16;

    // The qs words of the half in work and the hmask words, turned; rows q (0) and q + 8 (1): the
    // sixteen scales less 32 as int8 bytes, and d.
    struct St {
        uint4 low, not_high;
        unsigned scale[2][4];
        float d[2];
    };

    // A row's twelve scale bytes and its word of d: sixteen bytes, two words a thread.
    template <class Copies, class Args>
    __device__ __forceinline__ static void stage(Copies& copies, const Args& a, int row0, int s,
                                                 unsigned to, int tid, int rows) {
        const auto blocks         = static_cast<std::size_t>(a.k / 256);
        const std::uint8_t* block = a.codes + static_cast<std::size_t>(s) * 96;
        stage_plane<4>(copies, a, block + 32, blocks * 96, row0, to, tid, rows);
        stage_plane<2>(copies, a, block, blocks * 96, row0, to + rows * 64, tid, rows);
        const int r         = tid < rows ? tid : tid - rows;
        const std::size_t b = block_of(a, row0 + r, s);
        const unsigned at   = to + rows * 96 + r * 16;
        if (tid < rows) {
            copies.copy4(at, a.high + b * 12);
            copies.copy4(at + 4, a.high + b * 12 + 4);
        } else {
            copies.copy4(at + 8, a.high + b * 12 + 8);
            copies.copy4(at + 12, a.scales + ((b * 2) & ~std::size_t{3}));
        }
    }

    // Four 6-bit scales, their low four bits and their high two in bytes, less 32: bit 5 turned is
    // the sign, and v + 6 (v & 0x20) copies it into bits 6 and 7.
    __device__ __forceinline__ static unsigned scales_of(unsigned low, unsigned high) {
        const unsigned v = ((low & 0x0f0f0f0fU) | ((high & 0x03030303U) << 4)) ^ 0x20202020U;
        return v + (v & 0x20202020U) * 6U;
    }

    template <class Args>
    __device__ __forceinline__ static void begin(const Args& a, int row0, int s, unsigned at,
                                                 int rows, const Lane& l, St& x) {
        const uint4 high = load_chunks<2>(at + rows * 64, l, 0);
        x.not_high       = make_uint4(~high.x, ~high.y, ~high.z, ~high.w);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r     = l.warp * 16 + l.q + 8 * i;
            const int block = a.row(row0 + r) * (a.k / 256) + s;
            const uint4 w   = shared_load<uint4>(at + rows * 96 + r * 16);
            x.scale[i][0]   = scales_of(w.x, w.z);
            x.scale[i][1]   = scales_of(w.y, w.z >> 2);
            x.scale[i][2]   = scales_of(w.x >> 4, w.z >> 4);
            x.scale[i][3]   = scales_of(w.y >> 4, w.z >> 6);
            x.d[i]          = block_d(w.w, block);
        }
    }

    // Four codes: two bits each, and 0xfc on them where the hmask bit is clear (-4 .. -1).
    __device__ __forceinline__ static unsigned code(unsigned low, unsigned not_high, int low_at,
                                                    int high_at) {
        return ((low >> low_at) & 0x03030303U) + ((not_high >> high_at) & 0x01010101U) * 0xfcU;
    }

    __device__ __forceinline__ static void pair(unsigned at, int /*rows*/, const Lane& l, int j,
                                                St& x, unsigned (&codes)[2][4],
                                                Scale (&scales)[2][2][2]) {
        const int half = j >> 1, u = j & 1;
        if (u == 0) x.low = load_chunks<4>(at, l, 2 * half);
        const unsigned v[4]   = {x.low.x, x.low.y, x.low.z, x.low.w};
        const unsigned bit[4] = {x.not_high.x, x.not_high.y, x.not_high.z, x.not_high.w};
#pragma unroll
        for (int g = 0; g < 2; ++g) { // blocks 4 half + u and that + 2
            const int quarter = u + 2 * g;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                codes[g][i] = code(v[i], bit[i], 2 * quarter, 4 * half + quarter);
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                // Scales 8 half + 4g .. + 3 are one word: bytes 2u and 2u + 1 are the block's.
                const unsigned w = half != 0 ? x.scale[i][2 + g] : x.scale[i][g];
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    scales[g][e][i] = static_cast<int>(w << (24 - 8 * (2 * u + e))) >> 24;
                }
            }
        }
    }
};

// The signs of four values of an i-quant, a bit a value: the four low bits of `signs` as the low
// bits of four bytes.
__device__ __forceinline__ unsigned sign_bytes(unsigned signs) {
    return ((signs & 0xfU) * 0x00204081U) & 0x01010101U;
}

// Four magnitudes, bytes of 1 .. 127, with those signs as int8: -x is ~x + 1, and a byte that is
// not zero carries nothing into the next.
__device__ __forceinline__ unsigned with_signs(unsigned magnitudes, unsigned signs) {
    const unsigned minus = sign_bytes(signs);
    return (magnitudes ^ (minus * 0xffU)) + minus;
}

// The same of odd magnitudes: -x is x ^ 0xfe.
__device__ __forceinline__ unsigned odd_with_signs(unsigned magnitudes, unsigned signs) {
    return magnitudes ^ (sign_bytes(signs) * 0xfeU);
}

// IQ3_XXS: a superblock's 64 indices into ggml's iq3xxs_grid, four magnitudes each (codes), a word
// a 32-value block of four 7-bit indices into ggml's ksigns, the signs of eight values each, under
// the block's 4-bit ls (high), and an FP16 d (scales, two bytes a block). A value is
// d (2 ls + 1) / 4 times its magnitude with its sign. The tables: the grid, then ksigns (the
// eighth sign makes the count of minus signs even).
struct Iq3Xxs {
    using Scale                 = int;
    static constexpr int kGroup = 32, kPair = 1, kOrder = 1;
    static constexpr int kMins    = 0;
    static constexpr int kRow     = 64 + 32 + 4;
    static constexpr int kSignsAt = 4 * 256, kTable = kSignsAt + 128;

    // Rows q (0) and q + 8 (1): where the lane's two indices of block 0 and the row's sign words
    // lie, and d / 4.
    struct St {
        unsigned index[2], signs[2];
        float d[2];
    };

    __device__ __forceinline__ static void tables(int tid, int threads) {
        for (int i = tid; i < 256; i += threads) {
            *reinterpret_cast<std::uint32_t*>(ring_smem + 4 * i) = ggml_iq::kIq3xxsGrid[i];
        }
        for (int i = tid; i < 128; i += threads) {
            ring_smem[kSignsAt + i] = static_cast<std::uint8_t>(i | ((__popc(i) & 1) << 7));
        }
    }

    template <class Copies, class Args>
    __device__ __forceinline__ static void stage(Copies& copies, const Args& a, int row0, int s,
                                                 unsigned to, int tid, int rows) {
        const auto blocks = static_cast<std::size_t>(a.k / 256);
        stage_plane<4>(copies, a, a.codes + static_cast<std::size_t>(s) * 64, blocks * 64, row0, to,
                       tid, rows);
        stage_plane<2>(copies, a, a.high + static_cast<std::size_t>(s) * 32, blocks * 32, row0,
                       to + rows * 64, tid, rows);
        if (tid < rows) {
            const std::size_t b = block_of(a, row0 + tid, s);
            copies.copy4(to + rows * 96 + tid * 4, a.scales + ((b * 2) & ~std::size_t{3}));
        }
    }

    template <class Args>
    __device__ __forceinline__ static void begin(const Args& a, int row0, int s, unsigned at,
                                                 int rows, const Lane& l, St& x) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r     = l.warp * 16 + l.q + 8 * i;
            const int block = a.row(row0 + r) * (a.k / 256) + s;
            x.index[i]      = at + chunk_at<4>(r, 0) + 2 * l.c;
            x.signs[i]      = at + rows * 64 + chunk_at<2>(r, 0);
            x.d[i]          = block_d(shared_load<unsigned>(at + rows * 96 + r * 4), block) * 0.25F;
        }
    }

    // Block 2j + g is chunk j of the indices, eight bytes of it, and word 2 (j % 2) + g of chunk
    // j / 2 of the sign words: the lane's eight values are indices 2c and 2c + 1 and the signs of
    // bits 7c .. 7c + 6.
    __device__ __forceinline__ static void pair(unsigned /*at*/, int /*rows*/, const Lane& l, int j,
                                                St& x, unsigned (&codes)[2][4],
                                                Scale (&scales)[2][2][2]) {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const unsigned index = shared_load<std::uint16_t>((x.index[i] ^ (j << 4)) + 8 * g);
                const unsigned word =
                    shared_load<unsigned>((x.signs[i] ^ ((j >> 1) << 4)) + 8 * (j & 1) + 4 * g);
                const unsigned signs =
                    shared_load<std::uint8_t>(kSignsAt + ((word >> (7 * l.c)) & 127U));
                codes[g][i] = with_signs(shared_load<unsigned>((index << 2) & 0x3fcU), signs);
                codes[g][2 + i] =
                    with_signs(shared_load<unsigned>((index >> 6) & 0x3fcU), signs >> 4);
                scales[g][0][i] = static_cast<int>((word >> 27) | 1U);
            }
        }
    }
};

// IQ3_S: a superblock's 104 bytes (codes: the low bytes of its 64 indices into ggml's iq3s_grid,
// four odd magnitudes each, eight bytes of the indices' ninth bits, 32 bytes of signs, a bit a
// value), its eight 4-bit ls (high) and an FP16 d (scales, two bytes a block). A value is
// d (2 ls + 1) times its magnitude with its sign. The table is the grid.
//
// A superblock begins 8 (block % 2) bytes past a 16-byte boundary of its plane. A stage copies the
// seven chunks from that boundary, so the eight bytes beside the block come with it: a
// neighbour's, or past the last block the padding before the next plane (a weight's planes begin
// on 256 bytes, weight_view.cpp). A row's seven chunks lie in a row, 28 words apart: the eight
// rows of a warp's loads fall in eight bank groups without a swizzle.
struct Iq3S {
    using Scale                 = int;
    static constexpr int kGroup = 32, kPair = 1, kOrder = 1;
    static constexpr int kMins  = 0;
    static constexpr int kRow   = 7 * 16 + 8;
    static constexpr int kTable = 4 * 512;

    // Rows q (0) and q + 8 (1): the row's block in shared memory plus the lane's column, the ninth
    // bits of the lane's two indices (bits 0 and 1 of a byte a block, four blocks a word), the ls
    // and d.
    struct St {
        unsigned at[2], ninth[2][2], ls[2];
        float d[2];
    };

    __device__ __forceinline__ static void tables(int tid, int threads) {
        for (int i = tid; i < 512; i += threads) {
            *reinterpret_cast<std::uint32_t*>(ring_smem + 4 * i) = ggml_iq::kIq3sGrid[i];
        }
    }

    template <class Copies, class Args>
    __device__ __forceinline__ static void stage(Copies& copies, const Args& a, int row0, int s,
                                                 unsigned to, int tid, int rows) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int copy = i * 2 * rows + tid, r = copy / 7;
            if (copy < 7 * rows) {
                const std::size_t b = block_of(a, row0 + r, s);
                copies.copy16(to + copy * 16,
                              a.codes + ((b * 104) & ~std::size_t{15}) + (copy - 7 * r) * 16);
            }
        }
        if (tid < rows) {
            const std::size_t b = block_of(a, row0 + tid, s);
            copies.copy4(to + rows * 112 + tid * 8, a.high + b * 4);
            copies.copy4(to + rows * 112 + tid * 8 + 4, a.scales + ((b * 2) & ~std::size_t{3}));
        }
    }

    template <class Args>
    __device__ __forceinline__ static void begin(const Args& a, int row0, int s, unsigned at,
                                                 int rows, const Lane& l, St& x) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r          = l.warp * 16 + l.q + 8 * i;
            const int block      = a.row(row0 + r) * (a.k / 256) + s;
            const unsigned codes = at + r * 112 + 8 * (block & 1);
            const uint2 ninth    = shared_load<uint2>(codes + 64);
            const uint2 scale    = shared_load<uint2>(at + rows * 112 + r * 8);
            x.at[i]              = codes + l.c;
            x.ninth[i][0]        = ninth.x >> (2 * l.c);
            x.ninth[i][1]        = ninth.y >> (2 * l.c);
            x.ls[i]              = scale.x;
            x.d[i]               = block_d(scale.y, block);
        }
    }

    // Block b = 2j + g: the lane's eight values are indices 8b + 2c and 8b + 2c + 1, with bits 2c
    // and 2c + 1 of ninth byte b, and sign byte 4b + c.
    __device__ __forceinline__ static void pair(unsigned /*at*/, int /*rows*/, const Lane& l, int j,
                                                St& x, unsigned (&codes)[2][4],
                                                Scale (&scales)[2][2][2]) {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int b          = 2 * j + g;
                const unsigned index = shared_load<std::uint16_t>(x.at[i] + l.c + 8 * b);
                const unsigned signs = shared_load<std::uint8_t>(x.at[i] + 72 + 4 * b);
                const unsigned ninth = (j < 2 ? x.ninth[i][0] : x.ninth[i][1]) >> (8 * (b & 3));
                codes[g][i]          = odd_with_signs(
                    shared_load<unsigned>(((index << 2) & 0x3fcU) | ((ninth << 10) & 0x400U)),
                    signs);
                codes[g][2 + i] = odd_with_signs(
                    shared_load<unsigned>(((index >> 6) & 0x3fcU) | ((ninth << 9) & 0x400U)),
                    signs >> 4);
                scales[g][0][i] = static_cast<int>(2U * ((x.ls[i] >> (4 * b)) & 15U) + 1U);
            }
        }
    }
};

// Q2_K: 64 bytes of two-bit codes a superblock (codes), sixteen bytes of a scale (low nibble) and a
// min (high nibble) a 16 values (high), FP16 d and dmin (scales, four bytes a block). Value l of
// block 4h + jj is bits 2jj of qs[32h + l], 0 .. 3; its group is 8h + 2jj + l / 16. The four blocks
// of a half lie in the same 32 bytes: one ldmatrix a half, kept over its two pairs.
struct Q2K : NoTable {
    static constexpr int kGroup = 16, kPair = 2;
    static constexpr int kMins = 16;
    static constexpr int kRow  = 64 + 16 + 4;

    // The qs words of the half in work; rows q (0) and q + 8 (1): the sixteen bytes of scales and
    // mins, d and -dmin.
    struct St {
        uint4 low;
        uint4 scale[2];
        float d[2], dmin[2];
    };

    template <class Copies, class Args>
    __device__ __forceinline__ static void stage(Copies& copies, const Args& a, int row0, int s,
                                                 unsigned to, int tid, int rows) {
        const auto blocks = static_cast<std::size_t>(a.k / 256);
        stage_plane<4>(copies, a, a.codes + static_cast<std::size_t>(s) * 64, blocks * 64, row0, to,
                       tid, rows);
        stage_plane<1>(copies, a, a.high + static_cast<std::size_t>(s) * 16, blocks * 16, row0,
                       to + rows * 64, tid, rows);
        if (tid < rows) {
            const std::size_t b = block_of(a, row0 + tid, s);
            copies.copy4(to + rows * 80 + tid * 4, a.scales + b * 4);
        }
    }

    template <class Args>
    __device__ __forceinline__ static void begin(const Args&, int /*row0*/, int /*s*/, unsigned at,
                                                 int rows, const Lane& l, St& x) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r      = l.warp * 16 + l.q + 8 * i;
            const unsigned w = shared_load<unsigned>(at + rows * 80 + r * 4);
            x.scale[i]       = shared_load<uint4>(at + rows * 64 + r * 16);
            x.d[i]           = half_value(w & 0xffffU);
            x.dmin[i]        = -half_value(w >> 16);
        }
    }

    // The mins of groups 2c and 2c + 1 of the lane's row i, four bits each, in two BF16: bytes 2c
    // and 2c + 1 of the sixteen.
    __device__ __forceinline__ static unsigned whole_min2(const St& x, int i, int c) {
        const uint4& v    = x.scale[i];
        const unsigned at = (c & 4) != 0 ? ((c & 2) != 0 ? v.w : v.z) : ((c & 2) != 0 ? v.y : v.x);
        const unsigned w  = at >> (16 * (c & 1));
        return __byte_perm(__float_as_uint(static_cast<float>((w >> 4) & 15U)),
                           __float_as_uint(static_cast<float>((w >> 12) & 15U)), 0x7632);
    }

    __device__ __forceinline__ static void pair(unsigned at, int /*rows*/, const Lane& l, int j,
                                                St& x, unsigned (&codes)[2][4],
                                                Scale (&scales)[2][2][2]) {
        const int half = j >> 1, u = j & 1;
        if (u == 0) x.low = load_chunks<4>(at, l, 2 * half);
        const unsigned v[4] = {x.low.x, x.low.y, x.low.z, x.low.w};
#pragma unroll
        for (int g = 0; g < 2; ++g) { // blocks 4 half + u and that + 2
#pragma unroll
            for (int i = 0; i < 4; ++i) codes[g][i] = (v[i] >> (2 * (u + 2 * g))) & 0x03030303U;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                // Scale bytes 8 half + 4g .. + 3 are one word: bytes 2u and 2u + 1 are the block's.
                const uint4& sc = x.scale[i];
                const unsigned w =
                    (half != 0 ? (g != 0 ? sc.w : sc.z) : (g != 0 ? sc.y : sc.x)) >> (16 * u);
                scales[g][0][i] = static_cast<int>(w & 15U);
                scales[g][1][i] = static_cast<int>((w >> 8) & 15U);
            }
        }
    }
};

// A magnitude of the IQ2 grids is 8, 25 or 43. So with its sign a value has six, and a byte permute
// makes four values at once: a nibble of the selector is the magnitude over 16, bit 2 the sign.
__device__ __forceinline__ unsigned iq2_codes(unsigned selectors) {
    return __byte_perm(0x002b1908U, 0x00d5e7f8U, selectors);
}

// The selectors of a group of eight values, value v's in bits 4v .. 4v + 3: the magnitudes, of
// entry `index` of a grid, and the signs, of an index into ggml's ksigns, whose eighth sign is the
// parity of the index's seven bits.
template <class Grid>
__device__ __forceinline__ unsigned iq2_magnitudes(const Grid& grid, int index) {
    unsigned selectors = 0;
    for (int v = 0; v < 8; ++v) {
        selectors |= (byte_of(grid[2 * index + v / 4], v % 4) >> 4) << (4 * v);
    }
    return selectors;
}

__device__ __forceinline__ unsigned iq2_signs(unsigned index) {
    const unsigned signs = index | ((__popc(index) & 1U) << 7);
    unsigned selectors   = 0;
    for (int v = 0; v < 8; ++v) selectors |= ((signs >> v) & 1U) << (4 * v + 2);
    return selectors;
}

// IQ2_XXS: a 32-value block is four indices into ggml's iq2xxs_grid, eight magnitudes each, then a
// word of four 7-bit indices into ksigns under the block's 4-bit ls (codes, eight bytes a block),
// and an FP16 d (scales, two bytes a block). A value is d (2 ls + 1) / 8 times its magnitude with
// its sign. The tables: a word of selectors an index of the grid, then one an index of ksigns.
struct Iq2Xxs {
    using Scale                 = int;
    static constexpr int kGroup = 32, kPair = 1, kOrder = 1;
    static constexpr int kMins    = 0;
    static constexpr int kRow     = 64 + 4;
    static constexpr int kSignsAt = 4 * 256, kTable = kSignsAt + 4 * 128;

    // Rows q (0) and q + 8 (1): the row's chunk 0, and d / 8.
    struct St {
        unsigned at[2];
        float d[2];
    };

    __device__ __forceinline__ static void tables(int tid, int threads) {
        auto* entries = reinterpret_cast<std::uint32_t*>(ring_smem);
        for (int i = tid; i < 256; i += threads) {
            entries[i] = iq2_magnitudes(ggml_iq::kIq2xxsGrid, i);
        }
        for (int i = tid; i < 128; i += threads) entries[kSignsAt / 4 + i] = iq2_signs(i);
    }

    template <class Copies, class Args>
    __device__ __forceinline__ static void stage(Copies& copies, const Args& a, int row0, int s,
                                                 unsigned to, int tid, int rows) {
        const auto blocks = static_cast<std::size_t>(a.k / 256);
        stage_plane<4>(copies, a, a.codes + static_cast<std::size_t>(s) * 64, blocks * 64, row0, to,
                       tid, rows);
        if (tid < rows) {
            const std::size_t b = block_of(a, row0 + tid, s);
            copies.copy4(to + rows * 64 + tid * 4, a.scales + ((b * 2) & ~std::size_t{3}));
        }
    }

    template <class Args>
    __device__ __forceinline__ static void begin(const Args& a, int row0, int s, unsigned at,
                                                 int rows, const Lane& l, St& x) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r     = l.warp * 16 + l.q + 8 * i;
            const int block = a.row(row0 + r) * (a.k / 256) + s;
            x.at[i]         = at + chunk_at<4>(r, 0);
            x.d[i] = block_d(shared_load<unsigned>(at + rows * 64 + r * 4), block) * 0.125F;
        }
    }

    // Block 2j + g is eight bytes of chunk j: the lane's eight values are index c, with the signs
    // of bits 7c .. 7c + 6 of the word behind the indices.
    __device__ __forceinline__ static void pair(unsigned /*at*/, int /*rows*/, const Lane& l, int j,
                                                St& x, unsigned (&codes)[2][4],
                                                Scale (&scales)[2][2][2]) {
        const unsigned table = shared_address(0);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint4 chunk = shared_load<uint4>(x.at[i] ^ (j << 4));
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const unsigned indices = g != 0 ? chunk.z : chunk.x;
                const unsigned word    = g != 0 ? chunk.w : chunk.y;
                const unsigned selectors =
                    table_word<0>(entry_address(indices, 8 * l.c - 2, 0x3fcU, table)) |
                    table_word<kSignsAt>(entry_address(word, 7 * l.c - 2, 0x1fcU, table));
                codes[g][i]     = iq2_codes(selectors);
                codes[g][2 + i] = iq2_codes(selectors >> 16);
                scales[g][0][i] = static_cast<int>((word >> 27) | 1U);
            }
        }
    }
};

// What IQ2_XS and IQ2_S keep beside their codes: eight bytes of scales a superblock, a 4-bit ls a
// 16 values (high), and an FP16 d (scales, two bytes a block). A row's sixteen bytes of a stage:
// the scales, then the aligned word that holds its d. A value is d (2 ls + 1) / 8 times its
// magnitude with its sign.
struct Iq2Scales {
    using Scale                 = int;
    static constexpr int kGroup = 16, kPair = 1, kOrder = 0;
    static constexpr int kMins = 0;

    template <class Copies, class Args>
    __device__ __forceinline__ static void stage_scales(Copies& copies, const Args& a, int row0,
                                                        int s, unsigned to, int tid, int rows) {
        const int r         = tid < rows ? tid : tid - rows;
        const std::size_t b = block_of(a, row0 + r, s);
        if (tid < rows) {
            copies.copy4(to + r * 16, a.high + b * 8);
            copies.copy4(to + r * 16 + 4, a.high + b * 8 + 4);
        } else {
            copies.copy4(to + r * 16 + 8, a.scales + ((b * 2) & ~std::size_t{3}));
        }
    }

    // Block 2j + g of row i: its byte of the eight, the low nibble the first 16 values' ls.
    __device__ __forceinline__ static void scales_of(unsigned low, unsigned high, int j, int g,
                                                     int i, Scale (&scales)[2][2][2]) {
        const unsigned b = (j < 2 ? low : high) >> (8 * ((2 * j + g) & 3));
        scales[g][0][i]  = static_cast<int>(2U * (b & 15U) + 1U);
        scales[g][1][i]  = static_cast<int>(2U * ((b >> 4) & 15U) + 1U);
    }
};

// IQ2_XS: a superblock's 32 16-bit entries, an 8-value group each: a 9-bit index into ggml's
// iq2xs_grid under a 7-bit index into ksigns (codes). The tables: a word of selectors an index of
// the grid, 2048 bytes at a multiple of 2048, and one an index of ksigns, before or behind them.
// The two lanes of a group read the two halves of one word: with a table a half they met in a bank,
// and the tile of eight columns took 5 to 7 % longer (RTX 3090, 4070 Ti SUPER).
struct Iq2Xs : Iq2Scales {
    static constexpr int kRow     = 64 + 16;
    static constexpr int kGridBytes = 4 * 512, kTable = kGridBytes + 1024;

    // Rows q (0) and q + 8 (1): the row's chunk 0, its eight scale bytes, d / 8.
    struct St {
        unsigned at[2], scale[2][2];
        float d[2];
    };

    // Of a table area that begins at an even or an odd multiple of 1024.
    __device__ __forceinline__ static unsigned grid_at() {
        return shared_address(0) & (kGridBytes / 2);
    }

    __device__ __forceinline__ static unsigned signs_at() {
        return grid_at() == 0 ? kGridBytes : 0;
    }

    __device__ __forceinline__ static void tables(int tid, int threads) {
        auto* grid  = reinterpret_cast<std::uint32_t*>(ring_smem + grid_at());
        auto* signs = reinterpret_cast<std::uint32_t*>(ring_smem + signs_at());
        for (int i = tid; i < 512; i += threads) grid[i] = iq2_magnitudes(ggml_iq::kIq2xsGrid, i);
        for (int i = tid; i < 128; i += threads) signs[i] = iq2_signs(i);
    }

    template <class Copies, class Args>
    __device__ __forceinline__ static void stage(Copies& copies, const Args& a, int row0, int s,
                                                 unsigned to, int tid, int rows) {
        stage_plane<4>(copies, a, a.codes + static_cast<std::size_t>(s) * 64,
                       static_cast<std::size_t>(a.k / 256) * 64, row0, to, tid, rows);
        stage_scales(copies, a, row0, s, to + rows * 64, tid, rows);
    }

    template <class Args>
    __device__ __forceinline__ static void begin(const Args& a, int row0, int s, unsigned at,
                                                 int rows, const Lane& l, St& x) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r     = l.warp * 16 + l.q + 8 * i;
            const int block = a.row(row0 + r) * (a.k / 256) + s;
            const uint4 w   = shared_load<uint4>(at + rows * 64 + r * 16);
            x.at[i]         = at + chunk_at<4>(r, 0);
            x.scale[i][0]   = w.x;
            x.scale[i][1]   = w.y;
            x.d[i]          = block_d(w.z, block) * 0.125F;
        }
    }

    // Block 2j + g is eight bytes of chunk j, four entries: the lane's values are half c % 2 of
    // groups c / 2 and 2 + c / 2.
    __device__ __forceinline__ static void pair(unsigned /*at*/, int /*rows*/, const Lane& l, int j,
                                                St& x, unsigned (&codes)[2][4],
                                                Scale (&scales)[2][2][2]) {
        const int half = 2 * (l.c & 1), group = 16 * (l.c >> 1);
        const unsigned grid  = shared_address(grid_at() + half);
        const unsigned signs = shared_address(signs_at() + half);
        const auto four      = [&](unsigned entries) {
            return iq2_codes(table_half(entry_address(entries, group - 2, 0x7fcU, grid)) |
                                  table_half(entry_address(entries, group + 7, 0x1fcU, signs)));
        };
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint4 chunk = shared_load<uint4>(x.at[i] ^ (j << 4));
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                codes[g][i]     = four(g != 0 ? chunk.z : chunk.x);
                codes[g][2 + i] = four(g != 0 ? chunk.w : chunk.y);
                scales_of(x.scale[i][0], x.scale[i][1], j, g, i, scales);
            }
        }
    }
};

// IQ2_S: a superblock's 72 bytes (codes): the low bytes of its 32 indices into ggml's iq2s_grid, an
// 8-value group each, 32 bytes of signs, a bit a value, and eight bytes of the indices' bits 8 and
// 9 (bits 2l and 2l + 1 of byte b: group l of block b). The table is the grid, two words an index.
//
// A superblock begins 8 (block % 2) bytes past a 16-byte boundary of its plane, as IQ3_S's: a
// stage copies the five chunks from that boundary, a row's five in a row, 20 words apart.
struct Iq2S : Iq2Scales {
    static constexpr int kRow   = 5 * 16 + 16;
    static constexpr int kTable = 4 * 2048;

    // Rows q (0) and q + 8 (1): the row's block in shared memory, the high bits of the lane's two
    // groups (a byte a block, four blocks a word), its eight scale bytes, d / 8.
    struct St {
        unsigned at[2], high[2][2], scale[2][2];
        float d[2];
    };

    __device__ __forceinline__ static void tables(int tid, int threads) {
        for (int i = tid; i < 2048; i += threads) {
            *reinterpret_cast<std::uint32_t*>(ring_smem + 4 * i) = ggml_iq::kIq2sGrid[i];
        }
    }

    template <class Copies, class Args>
    __device__ __forceinline__ static void stage(Copies& copies, const Args& a, int row0, int s,
                                                 unsigned to, int tid, int rows) {
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int copy = i * 2 * rows + tid, r = copy / 5;
            if (copy < 5 * rows) {
                const std::size_t b = block_of(a, row0 + r, s);
                copies.copy16(to + copy * 16,
                              a.codes + ((b * 72) & ~std::size_t{15}) + (copy - 5 * r) * 16);
            }
        }
        stage_scales(copies, a, row0, s, to + rows * 80, tid, rows);
    }

    template <class Args>
    __device__ __forceinline__ static void begin(const Args& a, int row0, int s, unsigned at,
                                                 int rows, const Lane& l, St& x) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r          = l.warp * 16 + l.q + 8 * i;
            const int block      = a.row(row0 + r) * (a.k / 256) + s;
            const unsigned codes = at + r * 80 + 8 * (block & 1);
            const uint2 high     = shared_load<uint2>(codes + 64);
            const uint4 w        = shared_load<uint4>(at + rows * 80 + r * 16);
            x.at[i]              = codes;
            x.high[i][0]         = high.x >> (2 * (l.c >> 1));
            x.high[i][1]         = high.y >> (2 * (l.c >> 1));
            x.scale[i][0]        = w.x;
            x.scale[i][1]        = w.y;
            x.d[i]               = block_d(w.z, block) * 0.125F;
        }
    }

    // Block b = 2j + g: its four index bytes at 4b and its four sign bytes at 32 + 4b. The lane's
    // values are half c % 2 of groups c / 2 and 2 + c / 2.
    __device__ __forceinline__ static void pair(unsigned /*at*/, int /*rows*/, const Lane& l, int j,
                                                St& x, unsigned (&codes)[2][4],
                                                Scale (&scales)[2][2][2]) {
        const int half = l.c & 1, group = 8 * (l.c >> 1);
#pragma unroll
        for (int g = 0; g < 2; ++g) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int b          = 2 * j + g;
                const unsigned index = shared_load<unsigned>(x.at[i] + 4 * b) >> group;
                const unsigned signs =
                    shared_load<unsigned>(x.at[i] + 32 + 4 * b) >> (group + 4 * half);
                const unsigned high = (j < 2 ? x.high[i][0] : x.high[i][1]) >> (8 * (b & 3));
                codes[g][i]         = with_signs(
                    shared_load<unsigned>((((index & 255U) | ((high & 3U) << 8)) << 3) + 4 * half),
                    signs);
                codes[g][2 + i] = with_signs(
                    shared_load<unsigned>(((((index >> 16) & 255U) | ((high & 0x30U) << 4)) << 3) +
                                          4 * half),
                    signs >> 16);
                scales_of(x.scale[i][0], x.scale[i][1], j, g, i, scales);
            }
        }
    }
};

// IQ1_S and IQ1_M: a value is d (2 ls + 1) (grid + delta), the grid -1, 0 or 1 and delta +- 1 / 8:
// eight times it is -9, -7, -1, 1, 7 or 9. A word of ggml's iq1s_grid holds an index's eight
// values as nibbles 0, 1 and 2, which are a byte permute's selector as they lie: its table the
// three codes of the delta's sign. The four values of the low half of `grid`.
__device__ __forceinline__ unsigned iq1_codes(unsigned grid, unsigned minus) {
    return __byte_perm(minus != 0 ? 0x0007fff7U : 0x000901f9U, 0U, grid);
}

// IQ1_S: the low bytes of a superblock's 32 grid indices, an 8-value group each (codes), a 16-bit
// word a 32-value block: three more index bits a group, ls in bits 12 .. 14, the delta's sign in
// bit 15 (high), and an FP16 d (scales, two bytes a block). The table is the grid.
struct Iq1S {
    using Scale                 = int;
    static constexpr int kGroup = 32, kPair = 1, kOrder = 1;
    static constexpr int kMins  = 0;
    static constexpr int kRow   = 32 + 16 + 4;
    static constexpr int kTable = 4 * 2048;

    // Rows q (0) and q + 8 (1): the lane's index byte of block 0, the row's eight words, d / 8.
    struct St {
        unsigned index[2], high[2];
        float d[2];
    };

    __device__ __forceinline__ static void tables(int tid, int threads) {
        for (int i = tid; i < 2048; i += threads) {
            *reinterpret_cast<std::uint32_t*>(ring_smem + 4 * i) = ggml_iq::kIq1sGrid[i];
        }
    }

    template <class Copies, class Args>
    __device__ __forceinline__ static void stage(Copies& copies, const Args& a, int row0, int s,
                                                 unsigned to, int tid, int rows) {
        const auto blocks = static_cast<std::size_t>(a.k / 256);
        stage_plane<2>(copies, a, a.codes + static_cast<std::size_t>(s) * 32, blocks * 32, row0, to,
                       tid, rows);
        stage_plane<1>(copies, a, a.high + static_cast<std::size_t>(s) * 16, blocks * 16, row0,
                       to + rows * 32, tid, rows);
        if (tid < rows) {
            const std::size_t b = block_of(a, row0 + tid, s);
            copies.copy4(to + rows * 48 + tid * 4, a.scales + ((b * 2) & ~std::size_t{3}));
        }
    }

    template <class Args>
    __device__ __forceinline__ static void begin(const Args& a, int row0, int s, unsigned at,
                                                 int rows, const Lane& l, St& x) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r     = l.warp * 16 + l.q + 8 * i;
            const int block = a.row(row0 + r) * (a.k / 256) + s;
            x.index[i]      = at + chunk_at<2>(r, 0) + l.c;
            x.high[i]       = at + rows * 32 + r * 16;
            x.d[i] = block_d(shared_load<unsigned>(at + rows * 48 + r * 4), block) * 0.125F;
        }
    }

    // Block b = 2j + g: its four index bytes at 4b, of chunk j / 2, and its word at 2b. The lane's
    // eight values are group c.
    __device__ __forceinline__ static void pair(unsigned /*at*/, int /*rows*/, const Lane& l, int j,
                                                St& x, unsigned (&codes)[2][4],
                                                Scale (&scales)[2][2][2]) {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const unsigned high = shared_load<std::uint16_t>(x.high[i] + 4 * j + 2 * g);
                const unsigned low =
                    shared_load<std::uint8_t>((x.index[i] ^ ((j >> 1) << 4)) + 8 * (j & 1) + 4 * g);
                const unsigned grid =
                    shared_load<unsigned>((low | (((high >> (3 * l.c)) & 7U) << 8)) << 2);
                codes[g][i]     = iq1_codes(grid, high & 0x8000U);
                codes[g][2 + i] = iq1_codes(grid >> 16, high & 0x8000U);
                scales[g][0][i] = static_cast<int>(((high >> 11) & 14U) | 1U);
            }
        }
    }
};

// IQ1_M: codes as IQ1_S's; a nibble a group: three more index bits and the delta's sign in bit 3
// (high, sixteen bytes a superblock); four 16-bit words a superblock: a 3-bit ls a 16 values in
// their bits 0 .. 11 and the FP16 d in their top nibbles (scales, eight bytes a block).
struct Iq1M {
    using Scale                 = int;
    static constexpr int kGroup = 16, kPair = 1, kOrder = 0;
    static constexpr int kMins  = 0;
    static constexpr int kRow   = 32 + 16 + 8;
    static constexpr int kTable = 4 * 2048;

    // Rows q (0) and q + 8 (1): the row's chunk 0 of indices, its sixteen bytes of nibbles, its
    // four words of scales, d / 8.
    struct St {
        unsigned index[2], high[2], scale[2][2];
        float d[2];
    };

    __device__ __forceinline__ static void tables(int tid, int threads) {
        Iq1S::tables(tid, threads);
    }

    template <class Copies, class Args>
    __device__ __forceinline__ static void stage(Copies& copies, const Args& a, int row0, int s,
                                                 unsigned to, int tid, int rows) {
        const auto blocks = static_cast<std::size_t>(a.k / 256);
        stage_plane<2>(copies, a, a.codes + static_cast<std::size_t>(s) * 32, blocks * 32, row0, to,
                       tid, rows);
        stage_plane<1>(copies, a, a.high + static_cast<std::size_t>(s) * 16, blocks * 16, row0,
                       to + rows * 32, tid, rows);
        const int r = tid < rows ? tid : tid - rows, word = tid < rows ? 0 : 4;
        copies.copy4(to + rows * 48 + r * 8 + word,
                     a.scales + static_cast<std::size_t>(block_of(a, row0 + r, s)) * 8 + word);
    }

    template <class Args>
    __device__ __forceinline__ static void begin(const Args&, int /*row0*/, int /*s*/, unsigned at,
                                                 int rows, const Lane& l, St& x) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r   = l.warp * 16 + l.q + 8 * i;
            const uint2 w = shared_load<uint2>(at + rows * 48 + r * 8);
            x.index[i]    = at + chunk_at<2>(r, 0);
            x.high[i]     = at + rows * 32 + r * 16;
            x.scale[i][0] = w.x;
            x.scale[i][1] = w.y;
            x.d[i]        = half_value(((w.x >> 12) & 0xfU) | ((w.x >> 24) & 0xf0U) |
                                       ((w.y >> 4) & 0xf00U) | ((w.y >> 16) & 0xf000U)) *
                     0.125F;
        }
    }

    // Block b = 2j + g: its four index bytes at 4b, of chunk j / 2, and its four nibbles at 2b. The
    // lane's values are half c % 2 of groups c / 2 and 2 + c / 2.
    __device__ __forceinline__ static void pair(unsigned /*at*/, int /*rows*/, const Lane& l, int j,
                                                St& x, unsigned (&codes)[2][4],
                                                Scale (&scales)[2][2][2]) {
        const int half = 16 * (l.c & 1), group = l.c >> 1;
#pragma unroll
        for (int g = 0; g < 2; ++g) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const unsigned index =
                    shared_load<unsigned>((x.index[i] ^ ((j >> 1) << 4)) + 8 * (j & 1) + 4 * g) >>
                    (8 * group);
                const unsigned high =
                    shared_load<std::uint16_t>(x.high[i] + 4 * j + 2 * g) >> (4 * group);
                codes[g][i] = iq1_codes(
                    shared_load<unsigned>(((index & 255U) | ((high & 7U) << 8)) << 2) >> half,
                    high & 8U);
                codes[g][2 + i] = iq1_codes(
                    shared_load<unsigned>((((index >> 16) & 255U) | (high & 0x700U)) << 2) >> half,
                    high & 0x800U);
                const unsigned scale =
                    (j < 2 ? x.scale[i][0] : x.scale[i][1]) >> (16 * (j & 1) + 6 * g);
                scales[g][0][i] = static_cast<int>(2U * (scale & 7U) + 1U);
                scales[g][1][i] = static_cast<int>(2U * ((scale >> 3) & 7U) + 1U);
            }
        }
    }
};

} // namespace ninferno::ops::detail::generic::ring
