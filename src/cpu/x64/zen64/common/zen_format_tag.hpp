/*******************************************************************************
* Copyright 2026 Advanced Micro Devices, Inc.
*
* Licensed under the Apache License, Version 2.0 (the "License");
* you may not use this file except in compliance with the License.
* You may obtain a copy of the License at
*
*     http://www.apache.org/licenses/LICENSE-2.0
*
* Unless required by applicable law or agreed to in writing, software
* distributed under the License is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
* See the License for the specific language governing permissions and
* limitations under the License.
*******************************************************************************/

#ifndef CPU_X64_ZEN64_COMMON_ZEN_FORMAT_TAG_HPP
#define CPU_X64_ZEN64_COMMON_ZEN_FORMAT_TAG_HPP

#include <cstdint> // SIZE_MAX

#include "common/c_types_map.hpp"
#include "common/memory_desc.hpp"
#include "common/type_helpers.hpp"
#include "common/utils.hpp"

#if DNNL_X64_USE_ZEN
#include "cpu/x64/cpu_isa_traits.hpp" // mayiuse

#include "common/zendnnl_global_block.hpp" // zendnnl_global_block_t
#include "lowoha_operators/matmul/lowoha_matmul_utils.hpp" // prepacked_weight_format
#include "lowoha_operators/reorder/lowoha_reorder_common.hpp" // reorder_params_t
#include "lowoha_operators/reorder/prepack/lowoha_prepack.hpp" // weight_prepack_size
#include "zendnnl.hpp" // zendnnl::common::data_type_t
#endif

namespace dnnl {
namespace impl {
namespace cpu {
namespace x64 {
namespace zen {

// Zen f32/bf16 matmul has two weight paths. On the prepacked path (selected
// only when the weights md is format_any) the weights md is converted to the
// dedicated opaque `format_kind::zen_packed`; the bytes are produced by the
// Zen backend packer (via zen_reorder_t) and the matmul backend consumes
// the buffer directly with mem_format_b='r'. On the plain-weights path the
// weights keep their `ab`/`ba` layout (a regular blocked format) and the
// backend packs them itself at execute.
//
// The opaque format carries its own size in `zen_packed_desc_t::size`, which
// is what `memory_desc_wrapper::size()` reports, so frameworks allocate the
// exact number of bytes the packer needs -- there is no oneDNN blocked
// "envelope" tag and no zero-padding contract to satisfy.

#if DNNL_X64_USE_ZEN
// Map a zendnnl status enum to a oneDNN status. ZenDNN exposes several
// per-component status enums (e.g. zendnnl::error_handling::status_t for the
// matmul path, zendnnl::lowoha::reorder::status_t for the reorder path); they
// all share the `success` / `unimplemented` enumerators, so a single template
// covers every Zen call site and keeps the mapping from drifting apart.
// Instantiated where the concrete enum type is complete (the matmul / reorder
// translation units), so this header need not name any specific enum.
template <typename zen_status_t>
inline status_t to_dnnl_status(zen_status_t st) {
    if (st == zen_status_t::success) return status::success;
    if (st == zen_status_t::unimplemented) return status::unimplemented;
    return status::runtime_error;
}

// oneDNN -> Zen (zendnnl) data type mapping. Shared by the Zen matmul and
// reorder paths (and the prepack size query below).
inline zendnnl::common::data_type_t to_zen_dt(data_type_t dt) {
    using zd = zendnnl::common::data_type_t;
    switch (dt) {
        case data_type::f32: return zd::f32;
        case data_type::bf16: return zd::bf16;
        case data_type::f16: return zd::f16;
        case data_type::u8: return zd::u8;
        case data_type::s8: return zd::s8;
        case data_type::s32: return zd::s32;
        case data_type::s4: return zd::s4;
        case data_type::u4: return zd::u4;
        default: return zd::none;
    }
}

// Authoritative packed-buffer size (bytes) for the Zen backend,
// queried directly from the backend via weight_prepack_size() so it always
// matches what the packer (zen_reorder_t) actually writes. The size is
// layout-invariant w.r.t. ldb/transpose, so the query uses the canonical
// row-major, untransposed form (ldb = N, transposed = false).
inline dim_t zen_prepack_size(
        data_type_t wei_dt, data_type_t src_dt, dim_t K, dim_t N) {
    using zd = zendnnl::common::data_type_t;
    const zd zwei = to_zen_dt(wei_dt);
    const zd zsrc = to_zen_dt(src_dt);
    if (zwei == zd::none || zsrc == zd::none || K <= 0 || N <= 0) return 0;

    zendnnl::lowoha::reorder::reorder_params_t rp;
    rp.is_prepack = true;
    rp.prepack.wei_dtype = zwei;
    rp.prepack.src_dtype = zsrc;
    rp.prepack.K = K;
    rp.prepack.N = N;
    rp.prepack.ldb = N;
    rp.prepack.transposed = false;
    rp.prepack.sym_group_size = 0;
    return static_cast<dim_t>(
            zendnnl::lowoha::reorder::weight_prepack_size(rp));
}

// Whether a ZenDNN post-op reads a second tensor: add, mul, sub or div.
template <typename T>
inline bool zen_is_binary_post_op(T type) {
    return utils::one_of(
            type, T::binary_add, T::binary_mul, T::binary_sub, T::binary_div);
}

// The ZenDNN post-op of a oneDNN binary algorithm, or none.
template <typename T>
inline T zen_binary_post_op(alg_kind_t alg) {
    switch (alg) {
        case alg_kind::binary_add: return T::binary_add;
        case alg_kind::binary_mul: return T::binary_mul;
        case alg_kind::binary_sub: return T::binary_sub;
        case alg_kind::binary_div: return T::binary_div;
        default: return T::none;
    }
}

// The ZenDNN post-op of a oneDNN eltwise algorithm that only ZenDNN's native
// BRGEMM applies, or none.
template <typename T>
inline T zen_native_eltwise_post_op(alg_kind_t alg) {
    switch (alg) {
        case alg_kind::eltwise_elu: return T::elu;
        case alg_kind::eltwise_square: return T::square;
        case alg_kind::eltwise_abs: return T::abs;
        case alg_kind::eltwise_sqrt: return T::sqrt;
        case alg_kind::eltwise_exp: return T::exp;
        case alg_kind::eltwise_log: return T::log;
        case alg_kind::eltwise_mish: return T::mish;
        default: return T::none;
    }
}

// The gemm_src_dt a prepacked matmul weight records: one s8 prepack serves
// u8 and s8 sources.
inline data_type_t zen_native_src_dt(data_type_t wei_dt) {
    return wei_dt == data_type::s8 ? data_type::u8 : wei_dt;
}

// The layout ZenDNN's defaults give a prepacked weight.
inline zendnnl::lowoha::packed_format zen_default_packed_format(
        zendnnl::common::data_type_t zwei, zendnnl::common::data_type_t zsrc) {
    // ZenDNN reads its process settings on first use.
    zendnnl::common::zendnnl_global_block_t::get();
    zendnnl::lowoha::matmul::matmul_params params;
    params.dtypes.src = zsrc;
    params.dtypes.wei = zwei;
    params.mem_format_b = 'r';
    return zendnnl::lowoha::matmul::prepacked_weight_format(params);
}

// Whether the CPU runs ZenDNN's native BRGEMM kernels of a weight type.
inline bool zen_native_kernel_isa(data_type_t wei_dt) {
    switch (wei_dt) {
        case data_type::f32: return mayiuse(avx512_core);
        case data_type::bf16: return mayiuse(avx512_core_bf16);
        case data_type::f16: return mayiuse(avx512_core_fp16);
        case data_type::s8: return mayiuse(avx512_core_vnni);
        default: return false;
    }
}

// True where ZenDNN's native BRGEMM is the default kernel of the process.
inline bool zen_gives_native_prepacks() {
    static const bool native = zen_native_kernel_isa(data_type::f32)
            && zen_default_packed_format(zendnnl::common::data_type_t::f32,
                       zendnnl::common::data_type_t::f32)
                    == zendnnl::lowoha::packed_format::native_brgemm;
    return native;
}

// ZenDNN takes an infinite clip bound only where its native BRGEMM runs the
// call.
inline bool zen_clips_at_infinity() {
    return zen_gives_native_prepacks();
}

// True when ZenDNN's default prepack of a [K, N] weight of wei_dt is in the
// layout of its native BRGEMM, which then runs the calls on it.
inline bool zen_default_prepack_is_native(
        data_type_t wei_dt, dim_t K, dim_t N) {
    using zd = zendnnl::common::data_type_t;
    const zd zwei = to_zen_dt(wei_dt);
    const zd zsrc = to_zen_dt(zen_native_src_dt(wei_dt));
    if (zwei == zd::none || zsrc == zd::none || K <= 0 || N <= 0) return false;
    if (!zen_native_kernel_isa(wei_dt)) return false;
    if (zen_default_packed_format(zwei, zsrc)
            != zendnnl::lowoha::packed_format::native_brgemm)
        return false;
    return zen_prepack_size(wei_dt, zen_native_src_dt(wei_dt), K, N) > 0;
}
#endif

// True when the weights memory descriptor uses the dedicated Zen packed
// opaque format. Execute uses mem_format_b='r', transB='N', ldb=N for such
// weights.
inline bool is_zen_packed(const memory_desc_t &md) {
    return md.format_kind == format_kind::zen_packed;
}

// The error of a matmul on prepacked weights that the Zen kernel cannot
// execute: no other implementation reads them.
inline const char *zen_no_kernel_msg() {
    return "not supported on prepacked (zen_packed) weights, which no other "
           "implementation reads";
}

// Convert a (resolved, plain) weights memory descriptor in-place to the Zen
// packed opaque format. `dims`, `padded_dims` and `data_type` are preserved
// (they must already be set, e.g. by set_default_formats()); only
// `format_kind` and `format_desc` are overwritten.
//
// gemm_src_dt is the matmul source/compute data type. For the f32/bf16 Zen
// configs (uniform f32, uniform bf16, bf16 src/wei -> f32 dst) it equals the
// weights compute type; for the int8 static-quant configs it may differ from
// the weights type (e.g. u8 src with s8 weights). It is used to size the
// packed buffer (the AOCL-DLP blocked layout can depend on the source dtype)
// and recorded so packed descriptors for different GEMM source types stay
// distinct in the primitive cache.
// K and N are the GEMM dimensions (contraction, output). weights_transposed
// tells how the md's dims map to them: false => [K, N] (matmul); true =>
// [N, K] = [OC, IC] (inner product). It only affects how zen_reorder reads the
// source -- packed bytes are normalized either way. Default false = matmul.
inline status_t init_zen_packed_md(memory_desc_t &weights_md,
        data_type_t gemm_src_dt, dim_t K, dim_t N, dim_t batch = 1,
        bool weights_transposed = false) {
#if DNNL_X64_USE_ZEN
    const dim_t per_slice
            = zen_prepack_size(weights_md.data_type, gemm_src_dt, K, N);
#else
    MAYBE_UNUSED(gemm_src_dt);
    MAYBE_UNUSED(K);
    MAYBE_UNUSED(N);
    const dim_t per_slice = 0;
#endif
    if (per_slice <= 0) return status::unimplemented;

    // Guard the total-size multiplication: a non-positive batch or a
    // per_slice * batch product that wraps size_t would yield an undersized
    // zen_packed_desc.size, causing out-of-bounds writes during
    // prepack/reorder. Reject both before mutating the descriptor.
    if (batch <= 0) return status::invalid_arguments;
    const size_t per_slice_sz = static_cast<size_t>(per_slice);
    const size_t batch_sz = static_cast<size_t>(batch);
    if (per_slice_sz > SIZE_MAX / batch_sz) return status::invalid_arguments;

    weights_md.format_kind = format_kind::zen_packed;
    weights_md.format_desc.zen_packed_desc.per_slice_size = per_slice_sz;
    weights_md.format_desc.zen_packed_desc.size = per_slice_sz * batch_sz;
    weights_md.format_desc.zen_packed_desc.gemm_src_dt = gemm_src_dt;
    weights_md.format_desc.zen_packed_desc.weights_transposed
            = weights_transposed;
    return status::success;
}

} // namespace zen
} // namespace x64
} // namespace cpu
} // namespace impl
} // namespace dnnl

#endif
