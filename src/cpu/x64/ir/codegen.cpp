/*******************************************************************************
* Copyright 2026 Intel Corporation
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

#include <algorithm>
#include <memory>
#include <vector>

#include "cpu/x64/ir/codegen.hpp"
#include "cpu/x64/ir/dump.hpp"
#include "cpu/x64/ir/emitter/emitter.hpp"
#include "cpu/x64/ir/postops_injector.hpp"
#include "cpu/x64/ir/reg_alloc.hpp"
#include "cpu/x64/ir/reg_config.hpp"

namespace dnnl {
namespace impl {
namespace cpu {
namespace x64 {
namespace ir {

namespace {

// The post-ops injector takes the valid-element count of a partially filled
// accumulator once, as a static parameter, while every `inject_postops`
// operation states the count of its own accumulators. Returns the count shared
// by the operations that are not a full vector, 0 when all of them are, and -1
// when a count is out of range or two of them differ.
int infer_postops_tail_elems(const ir_t &ir, int vlen_elems) {
    int tail_elems = 0;
    for (const auto &args : ir.inject_postops_args()) {
        if (args.n_elems == vlen_elems) continue;
        if (args.n_elems <= 0 || args.n_elems > vlen_elems) return -1;
        if (tail_elems != 0 && tail_elems != args.n_elems) return -1;
        tail_elems = args.n_elems;
    }
    return tail_elems;
}

// AVX-512 opmasks reserved for the post-ops injector, which writes both and
// restores neither (see `postops_injector_t`).
constexpr int eltwise_opmask = 6;
constexpr int binary_tail_opmask = 7;

// Creates the post-ops injector of `cfg` for `gen`, where a partial accumulator
// holds `tail_elems` valid elements.
std::unique_ptr<postops_injector_t> make_postops_injector(
        jit_generator_t &gen, const postops_config_t &cfg, int tail_elems) {
    return std::unique_ptr<postops_injector_t>(new postops_injector_t(gen,
            gen.max_cpu_isa(), *cfg.post_ops, *cfg.dst_md, cfg.bcast_set,
            abi_param1, cfg.rhs_arg_offset, cfg.dst_orig_off, tail_elems,
            eltwise_opmask, binary_tail_opmask));
}

// Generator that `inject_postops_bytes()` emits one `inject_postops` operation
// into, to measure its size. The code never runs.
struct inject_postops_bytes_generator_t : public jit_generator_t {
    DECLARE_CPU_JIT_AUX_FUNCTIONS(inject_postops_bytes_generator_t)

    inject_postops_bytes_generator_t(cpu_isa_t isa)
        : jit_generator_t(jit_name(), isa) {}

    void generate() override {}
};

} // namespace

size_t inject_postops_bytes(cpu_isa_t isa, const postops_config_t &cfg,
        const std::vector<dim_t> &out_byte_off, int max_rhs_regs,
        int n_workspace_vecs) {
    inject_postops_bytes_generator_t gen(isa);
    const std::unique_ptr<postops_injector_t> injector
            = make_postops_injector(gen, cfg, /*tail_elems=*/0);

    // The accumulators take the last vecs, the arguments in registers the ones
    // before them, and the workspace the ones before those. The base is the
    // gpr with the longest encoding as a base, so the size errs on the large
    // side.
    const int n_vecs = isa_num_vregs(isa);
    const int base_phys = Xbyak::Operand::R12;
    std::vector<int> acc_phys(out_byte_off.size());
    for (size_t i = 0; i < acc_phys.size(); i++) {
        acc_phys[i] = n_vecs - 1 - (int)i;
    }

    const std::vector<data_type_t> dts = preloaded_rhs_dts(cfg, max_rhs_regs);
    std::vector<int> rhs_phys(dts.size(), -1);
    int next_vec = n_vecs - 1 - (int)acc_phys.size();
    for (size_t i = 0; i < dts.size(); i++) {
        if (dts[i] != data_type::undef) rhs_phys[i] = next_vec--;
    }
    const bool any_preloaded = std::any_of(rhs_phys.begin(), rhs_phys.end(),
            [](int phys) { return phys >= 0; });
    if (!any_preloaded) rhs_phys.clear();

    std::vector<int> workspace_phys(n_workspace_vecs);
    for (int &phys : workspace_phys) {
        phys = next_vec--;
    }
    assert(next_vec >= -1 && "inject_postops_bytes: more operands than vecs");

    const int vlen_elems = isa_max_vlen(isa) / (int)sizeof(float);
    const size_t start = gen.getSize();
    injector->inject(acc_phys, base_phys, out_byte_off, vlen_elems, rhs_phys,
            workspace_phys);
    return gen.getSize() - start;
}

void generate_kernel(
        jit_generator_t &gen, const ir_t &ir, const codegen_config_t &cfg) {
    const cpu_isa_t isa = gen.max_cpu_isa();
    const postops_config_t &postops = cfg.postops;
    const bool with_postops = postops.post_ops != nullptr;

    if (!cfg.tiles.shapes.empty()) {
        JIT_ASSERT(is_superset(isa, amx_tile)
                && "generate_kernel: tiles need amx_tile");
        JIT_ASSERT((int)cfg.tiles.shapes.size() <= amx::get_max_palette_size()
                && "generate_kernel: more tiles than the palette has");
    }

    // The opmasks of the post-ops injector.
    const std::vector<int> reserved_masks = with_postops
            ? std::vector<int> {eltwise_opmask, binary_tail_opmask}
            : std::vector<int> {};

    // Build the register configuration for code emission.
    const reg_config_t reg_cfg = make_reg_config(isa, abi_param1.getIdx(),
            Xbyak::Operand::RSP, reserved_masks, cfg.tiles);

    // Allocate registers.
    const reg_alloc_result_t alloc = allocate_registers(ir, reg_cfg.pools);

    // The injector is created here, not in the emitter, because it lives
    // through the whole code generation. It emits code during `emit()` and
    // writes its table after the postamble. The emitter drives it through the
    // `inject_postops` operation.
    std::unique_ptr<postops_injector_t> injector;
    if (with_postops) {
        // The injector works on f32 accumulators.
        const int vlen_elems = isa_max_vlen(isa) / (int)sizeof(float);
        const int tail_elems = infer_postops_tail_elems(ir, vlen_elems);
        JIT_ASSERT(tail_elems >= 0
                && "inject_postops: invalid or inconsistent element counts");
        injector = make_postops_injector(gen, postops, tail_elems);
    }

    gen.preamble();

    // Set up the stack frame for spilled values.
    if (alloc.frame_bytes > 0) gen.sub(gen.rsp, (uint32_t)alloc.frame_bytes);

    // Lower the IR. `emit()` dispatches to the ISA-specific backend based on
    // `gen.max_cpu_isa()`. The emitter may accumulate static data (e.g. the
    // AVX2 mask table) that is written after the postamble.
    data_section_t data;
    emit(gen, ir, alloc, reg_cfg, data, injector.get());

    // Tear down the stack frame.
    if (alloc.frame_bytes > 0) gen.add(gen.rsp, (uint32_t)alloc.frame_bytes);

    gen.postamble();

    // Emit any static data the emitter accumulated.
    emit_data_section(gen, data);

    // Emit the injector's constant table (a no-op unless the chain has eltwise
    // or sum).
    if (injector) injector->maybe_prepare_table();

    // Debug output (see `ir/dump.hpp`). Prints nothing unless enabled.
    print_kernel_dump(gen, ir, data, reg_cfg, alloc);
}

} // namespace ir
} // namespace x64
} // namespace cpu
} // namespace impl
} // namespace dnnl
