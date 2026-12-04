/*******************************************************************************
* Copyright 2025 Intel Corporation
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

#include "gemmstone/../../dsl/ir/codegen/extensions.hpp"
#include "gemmstone/../../dsl/ir/codegen/reorder.hpp"
#include "gpu/intel/jit/eltwise_injector.hpp"
#include "gpu/intel/jit/ir/post_ops.hpp"

namespace dnnl {
namespace impl {
namespace gpu {
namespace intel {
namespace jit {

template <typename ngen_generator_t>
void eltwise_f64(ngen_generator_t &host, ir::ngen_register_scope_t &scope,
        const dsl::hw_t &hw, const eltwise_t &func,
        const std::vector<ir::ngen_operand_t> &args) {
    using namespace ngen;
    using namespace alg_kind;
    gpu_assert(eltwise_f64_is_supported(func.alg_kind));
    int elems = to_cpp<int>(hw, eltwise_t::arg_elems(args));
    const auto &data_rd = eltwise_t::arg_data(args).reg_buf_data();
    const int grf_size = GRF::bytes(hw);
    const int max_simd = 2 * grf_size / int(sizeof(double));

    auto c = scope.alloc();
    auto zero = c.df(0), one = c.df(1), alpha = c.df(2), beta = c.df(3),
         scale = c.df(4);
    host.mov(1, zero, Immediate(0.0));
    host.mov(1, one, Immediate(1.0));
    host.mov(1, alpha, Immediate(double(func.alpha)));
    host.mov(1, beta, Immediate(double(func.beta)));
    host.mov(1, scale, Immediate(double(func.scale)));
    auto tmp = scope.alloc_range(2)[0].df();
    auto flag = scope.alloc_flag(max_simd);

    // NaN-propagating clamps.
    auto clamp_lo = [&](int simd, const RegData &x, const Subregister &lo) {
        host.cmp(simd | host.lt | flag, x, lo);
        host.sel(simd | flag, x, lo, x);
    };
    auto clamp_hi = [&](int simd, const RegData &x, const Subregister &hi) {
        host.cmp(simd | host.gt | flag, x, hi);
        host.sel(simd | flag, x, hi, x);
    };
    auto linear = [&](int simd, const RegData &dst, const RegData &x) {
        host.mul(simd, dst, x, alpha);
        host.add(simd, dst, dst, beta);
    };

    for (int i = 0; i < elems;) {
        int simd = std::min(max_simd, utils::rnd_down_pow2(elems - i));
        int off = data_rd.format(i, DataType::df).byte_offset();
        while (off + simd * int(sizeof(double)) > 2 * grf_size)
            simd /= 2;
        auto x = data_rd.format(i, simd, 1, DataType::df).reg_data();
        switch (func.alg_kind) {
            case eltwise_relu:
                host.cmp(simd | host.le | flag, x, zero);
                if (func.alpha == 0.f) {
                    host.sel(simd | flag, x, zero, x);
                } else {
                    host.mul(simd, tmp, x, alpha);
                    host.sel(simd | flag, x, tmp, x);
                }
                break;
            case eltwise_linear: linear(simd, x, x); break;
            case eltwise_clip:
            case eltwise_clip_v2:
                host.max_(simd, x, x, alpha);
                host.min_(simd, x, x, beta);
                break;
            case eltwise_abs: host.mov(simd, x, abs(x)); break;
            case eltwise_square: host.mul(simd, x, x, x); break;
            case eltwise_hardsigmoid:
                linear(simd, x, x);
                clamp_lo(simd, x, zero);
                clamp_hi(simd, x, one);
                break;
            case eltwise_hardswish:
                linear(simd, tmp, x);
                clamp_lo(simd, tmp, zero);
                clamp_hi(simd, tmp, one);
                host.mul(simd, x, x, tmp);
                break;
            default: gpu_error_not_expected();
        }
        if (func.scale != 1.f) host.mul(simd, x, x, scale);
        i += simd;
    }
}

template <typename ngen_generator_t>
void eltwise(ngen_generator_t &host, ir::ngen_register_scope_t &scope,
        const dsl::hw_t &hw, const eltwise_t &func,
        const std::vector<ir::ngen_operand_t> &args) {
    if (func.data_type == ngen::DataType::df) {
        eltwise_f64(host, scope, hw, func, args);
        return;
    }
    int elems = to_cpp<int>(hw, eltwise_t::arg_elems(args));
    auto &data_op = eltwise_t::arg_data(args);
    const auto &data_rd = data_op.reg_buf_data();

    eltwise_injector_f32_t<typename ngen_generator_t::RootCodeGenerator> inj(
            &host, func.alg_kind, func.alpha, func.beta, func.scale);
    auto scratch = scope.alloc_range(inj.preferred_scratch_regs());
    inj.set_scratch(scratch);
    inj.prepare();

    int grf_size = ngen::GRF::bytes(hw);
    int f_size = sizeof(float);
    int step = 2 * grf_size / f_size;

    auto do_eltwise = [&](const ir::reg_buf_data_t &r, const int count) {
        if (func.alg_kind == alg_kind::eltwise_stochastic_round) {
            gpu_assert(args.size() == 3);
            const auto &seed = args[2].reg_buf_data();
            inj.compute(ngen::GRFRange(r.base(), count),
                    seed.reg_data().getBase(), seed.reg_data().getOffset(),
                    func.dst_dt);
        } else if (func.alg_kind == alg_kind::eltwise_mx_scale) {
            gpu_assert(args.size() == 3);
            const auto &scales_dst = args[2].reg_buf_data();
            inj.compute(ngen::GRFRange(r.base(), count),
                    scales_dst.reg_data().getBase(),
                    scales_dst.reg_data().getOffset(), func.dst_dt);
        } else {
            inj.compute(ngen::GRFRange(r.base(), count));
        }
    };
    for (int i = 0; i < elems; i += step) {
        step = std::min(step, elems - i);
        step = utils::rnd_down_pow2(step);
        int cur_elems = step;
        auto rd = data_rd.format(i, ngen::DataType::f);
        // Use temporary storage when needed to ensure:
        // - Eltwise is applied to full register
        // - Data is aligned to GRF boundary
        if ((cur_elems * f_size) % grf_size != 0 || rd.byte_offset() != 0) {
            auto &ra = scope.register_allocator();
            int full_regs = utils::div_up(cur_elems * f_size, grf_size);
            int full_elems = full_regs * (grf_size / f_size);
            ir::reg_buf_data_t rbd(
                    ir::reg_buf_t(ra.hardware(), ra.alloc_range(full_regs)));
            auto tmp = rbd.format(0, full_elems, 1, ngen::DataType::f);
            emit_reorder_1d_tile(
                    &host, ra, hw.systolic_support(), cur_elems, rd, 1, tmp, 1);
            do_eltwise(tmp, full_regs);
            emit_reorder_1d_tile(
                    &host, ra, hw.systolic_support(), cur_elems, tmp, 1, rd, 1);
            rbd.reg_buf().release(ra);
        } else {
            do_eltwise(rd, cur_elems * f_size / grf_size);
        }
    }
}

template <typename ngen_generator_t>
void handler(ngen_generator_t &host, const object_t &obj,
        ir::codegen_extension_iface_t &ext_iface) {
    auto &options = ext_iface.options();
    if (obj.is<func_call_t>()) {
        auto &call = obj.as<func_call_t>();
        if (call.func.is<eltwise_t>()) {
            ir::ngen_register_scope_t scope(ext_iface.allocator());
            auto args = ext_iface.evaluate(call.args, scope);
            eltwise(host, scope, options.hw(), call.func.as<eltwise_t>(), args);
            return;
        }
    }

    gpu_error_not_expected() << "Unknown object " << obj;
}

void extension_handler(
        const object_t &obj, ir::codegen_extension_iface_t &ext_iface) {
    auto host = ext_iface.root_code_generator();

#ifdef NGEN_ASM
    if (host.info == typeid(ngen::AsmCodeGenerator))
        return handler(*static_cast<ngen::AsmCodeGenerator *>(host.ptr), obj,
                ext_iface);
#endif

#define GPU_HW_CASE(hw) \
    return handler(*static_cast<ngen::BinaryCodeGenerator<(hw)> *>(host.ptr), \
            obj, ext_iface);

    GPU_HW_SWITCH(host.hw);
#undef GPU_HW_CASE

    gpu_error_not_expected() << "Unknown nGEN code generator";
}

} // namespace jit
} // namespace intel
} // namespace gpu
} // namespace impl
} // namespace dnnl

namespace gemmstone {
namespace dsl {
namespace kernel {
codegen_extension_handler_t default_extension_handler
        = &dnnl::impl::gpu::intel::jit::extension_handler;
}
} // namespace dsl
} // namespace gemmstone
