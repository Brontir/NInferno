#pragma once

#include "core/cyclic_kv_cache.h"
#include "core/paged_kv_cache.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <span>
#include <variant>

namespace ninferno::ops {

/**
 * Host launch-resource promise for device-selected prefix append. It bounds every device count
 * during capture/replay but neither selects nor publishes a committed frontier.
 */
struct KVCacheAppendPrefixExecutionEnvelope {
    std::uint32_t min_count = 0;
    std::uint32_t max_count = 0;
};

/**
 * Append every K/V row to single-sequence paged growing-cache storage.
 *
 * k/v are contiguous BF16 [256,4|2,T] and positions is contiguous sequential device I32 [T].
 * BF16 cache mode copies K bit-for-bit and stores V as FP16_RNE(BF16 input). INT8-G64 cache rows
 * use one scale for each contiguous 64-value group. For codec input values x, the persistent
 * INT8 group encoding is
 *
 *   a          = max_i abs(FP32(x[i]))
 *   scale_bits = FP16_RNE(a / 127)
 *   s          = FP32(scale_bits)
 *   inv        = s == 0 ? 0 : FP32(1 / s)
 *   code[i]    = s == 0 ? 0 : I8(clamp(RNE_even(FP32(x[i]) * inv), -127, 127))
 *   decode[i]  = FP32(code[i]) * s.
 *
 * FP8_E4M3FN cache rows use one FP16 scale for the complete D256 row:
 *
 *   a          = max_i abs(FP32(x[i]))
 *   a == 0: scale_bits=FP16(+0), code[i]=E4M3FN(+0)
 *   a != 0: raw_scale  = a / 448
 *           scale_bits = FP16_RNE(clamp(raw_scale, 0x1p-24, 65504))
 *           s          = FP32(scale_bits)
 *           inv        = FP32(1 / s)
 *           code[i]    = E4M3FN_RNE_SATFINITE(FP32(x[i]) * inv)
 *   decode[i] = FP32(E4M3FN(code[i])) * s.
 *
 * NVFP4-G16 encodes a D256 row as sixteen independent groups. Each group stores sixteen E2M1
 * codes in eight U8 bytes (lower d in the low nibble) plus one UE4M3 scale byte. Its scale is
 * UE4M3_RNE_SATFINITE(clamp(absmax/6, 2^-9, 448)); an all-zero group stores zero scale and codes.
 * Codes are E2M1_RNE_SATFINITE(x/scale). There is no matrix-level divisor. Thus one represented
 * vector occupies 128 code bytes plus 16 scale bytes. K8V4 uses the existing 256-byte row-scaled
 * FP8 K code plus one FP16 scale, and the 144-byte NVFP4 representation for V.
 *
 * INT8 and FP8 apply the fixed normalized D256 Hadamard preparation to K; NVFP4 and K8V4 apply it
 * to both K and V. Every transform is evaluated in FP32 from represented BF16 source values. The
 * paired Q and output interpretation belongs to the causal softmax_attention contract. Transform
 * results and raw code/scale bytes are not standalone mathematical outputs. Standalone and fused
 * append produce byte-identical cache representations. Every addressed code/value and scale is
 * overwritten, and no unrelated cache row is read or written. Inputs and every cache plane/table
 * are pairwise non-overlapping. The Op owns no persistent allocation, frontier, request identity,
 * or commit authority.
 */
void kv_cache_append(const Tensor& k, const Tensor& v, const Tensor& positions,
                     PagedKVLayerView cache, cudaStream_t stream);

/**
 * Append device-selected BF16 prefixes to batched paged growing-cache storage.
 *
 * k/v are contiguous BF16 [D,8,T,B] with D = 128 or 64 (the cache's head_dim), positions is
 * contiguous device I32 [T,B], and counts and table_rows are contiguous device I32 [B]. For row b
 * and i in [0,counts[b]), k/v[:, :, i, b] store K bit-for-bit and V as FP16_RNE(BF16 input) at
 * logical position positions[i,b] through table row table_rows[b]. The paged planes use
 * head-major order [D,64,Nphysical,8]. No byte
 * belonging only to the rejected physical tail [counts[b],T) is written. Inputs are unchanged,
 * and the Op neither decides nor publishes a committed frontier.
 *
 * The caller guarantees T>0, B=1..8, envelope.min_count <= counts[b] <= envelope.max_count <= T,
 * sequential nonnegative live positions, materialized table entries for every position allowed by
 * the envelope, and pairwise non-aliasing of inputs and cache storage.
 */
void kv_cache_append_prefix(const Tensor& k, const Tensor& v, const Tensor& positions,
                            const Tensor& counts, const Tensor& table_rows,
                            KVCacheAppendPrefixExecutionEnvelope envelope,
                            PagedKVBatchLayerView cache, cudaStream_t stream);

/**
 * Append device-selected BF16 prefixes to lane-owned cyclic storage.
 *
 * k/v, positions, counts, and their storage-conversion and mutation contracts match the paged
 * overload; lanes[b] selects the destination lane. The registered profiles have Hkv=8, capacity
 * 2048 or 4096, and D=128 (BF16 or Int8Group64 storage) or D=64 (BF16 storage). Absolute
 * position p maps to slot p mod capacity.
 * For a nonempty prefix, the caller guarantees that the row's existing live interval ends
 * immediately before positions[0,b]. Advancing it by counts[b] makes every overwritten old slot
 * dead, and one row commits at most the ring capacity. A zero count reads no positions or K/V
 * and changes no cache bytes. Physical T is independent of the committed prefix length.
 * Consequently, no two live writes race for one physical slot. The Op does not own or publish the
 * lane frontier.
 */
void kv_cache_append_prefix(const Tensor& k, const Tensor& v, const Tensor& positions,
                            const Tensor& counts, const Tensor& lanes,
                            KVCacheAppendPrefixExecutionEnvelope envelope,
                            CyclicKVCacheLayerView cache, cudaStream_t stream);

/**
 * Unprepared columns for an eight-head BF16 prefix (D = 64 or 128) or Int8Group64
 * prefix (D = 128).
 * k/v are BF16 [8*D,T*B], dense within each column with aligned 16-byte pitches.
 * k_norm is BF16 [D]. Dense uses BF16 cache storage, optional BF16 [8*D] biases
 * and FP32 inv_freq [D/2].
 * For each live column, add the biases, apply per-head RMSNorm to K with gain k_norm,
 * then rotate its two halves as in dense_qkv_prepare at the supplied position. Both
 * outputs round to BF16 before the ordinary prefix append (including V's saturating
 * conversion to FP16 for BF16 storage).
 *
 * Int8Group64 uses the D128 draft transforms with no biases or inv_freq, a pair-aligned
 * k_norm and rotary_scale = 1. Round K immediately after RMSNorm. DraftRope then applies
 * full-head theta=1e7 RoPE and rounds K to BF16 again. DraftFold leaves K unrotated.
 * Encode both streams with the represented FP16 scales and signed codes defined above.
 * The single cyclic BF16 overload also accepts DraftRope for D128. It uses the same
 * two K roundings and the normal saturating V conversion to FP16. DraftFold remains
 * exclusive to Int8Group64. A group of BF16 layer destinations accepts Dense only.
 * Layout, count, aliasing and frontier contracts are as above.
 */
struct KVCachePrefixProjection {
    enum class Transform { Dense, DraftRope, DraftFold };
    Tensor k, v;
    Tensor k_bias, v_bias;
    Tensor k_norm, inv_freq;
    float eps;
    float rotary_scale;
    Transform transform = Transform::Dense;
};

void kv_cache_append_prefix(const KVCachePrefixProjection& source, const Tensor& positions,
                            const Tensor& counts, const Tensor& table_rows,
                            KVCacheAppendPrefixExecutionEnvelope envelope,
                            PagedKVBatchLayerView cache, cudaStream_t stream);

void kv_cache_append_prefix(const KVCachePrefixProjection& source, const Tensor& positions,
                            const Tensor& counts, const Tensor& lanes,
                            KVCacheAppendPrefixExecutionEnvelope envelope,
                            CyclicKVCacheLayerView cache, cudaStream_t stream);

/**
 * Submit 2..8 disjoint BF16 layer destinations sharing head width,
 * positions and commit counts. Ring layers read lanes and paged layers read table_rows.
 * Only selectors used by the group are required. The host descriptors are consumed
 * during the call, including during graph capture. Cross-layer reads may be shared,
 * but no layer may write a region used by another layer.
 */
inline constexpr int kMaxProjectedPrefixLayers = 8;

struct KVCachePrefixLayer {
    KVCachePrefixProjection source;
    std::variant<CyclicKVCacheLayerView, PagedKVBatchLayerView> cache;
};

void kv_cache_append_prefix(std::span<const KVCachePrefixLayer> layers, const Tensor& positions,
                            const Tensor& counts, const Tensor& lanes, const Tensor& table_rows,
                            KVCacheAppendPrefixExecutionEnvelope envelope, cudaStream_t stream);

} // namespace ninferno::ops
