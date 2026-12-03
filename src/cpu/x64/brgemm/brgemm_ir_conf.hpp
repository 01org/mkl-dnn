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

#ifndef CPU_X64_BRGEMM_BRGEMM_IR_CONF_HPP
#define CPU_X64_BRGEMM_BRGEMM_IR_CONF_HPP

// The builder configuration and the output block of the IR-based BRGEMM
// kernel, shared by the builder (`brgemm_ir.cpp`) and the code of each compute
// path.

#include <algorithm>
#include <vector>

#include "common/c_types_map.hpp"
#include "common/type_helpers.hpp"

#include "cpu/x64/brgemm/brgemm_types.hpp"
#include "cpu/x64/ir/ir.hpp"

namespace dnnl {
namespace impl {
namespace cpu {
namespace x64 {
namespace brgemm_ir {

// The block of the output one N-block emission computes.
//
//   bd_block     - rows of the broadcast dimension the block covers
//   ld_block2    - vector registers or tiles of the load dimension it covers
//   bd_start     - row the block starts at, counted from where the A and C
//                  pointers stand
//   ld_start     - load-dimension element the block starts at, counted from
//                  where the B and C pointers stand. B and C convert it with
//                  their own element size, so one count serves both.
//   ld_tail_mask - live columns of the last vector register or tile, `none`
//                  when every vector register or tile of the block is full.
//                  Only the last one can be partial.
//
// `bd_start` and `ld_start` let a block be addressed without moving the
// pointers to it. A block that follows a run of one block is addressed
// this way.
struct out_block_t {
    int bd_block;
    int ld_block2;
    dim_t bd_start;
    dim_t ld_start;
    ir::vreg_t ld_tail_mask;
};

// Builder configuration
//
// `conf_t` holds the blocking and one configuration per module of the builder:
//   blocking     - the blocks of M, N, K, and the batch, the same in every
//                  loop nest
//   compute_path - the compute path, the batch kind, the leading dimensions of
//                  A and B, and the data types of A, B, and the accumulators
//   output       - the output path: beta, the leading dimensions and data
//                  types of C and D, the bias, the scales, and the attribute
//                  post-ops
//
// It also holds one loop nest configuration per value of `do_post_ops`.
//
// Every field is a build-time constant.

// How the product is computed. The caller chooses it when it creates the
// descriptor, and the kernel never changes it.
//
//   vector - broadcasts one A element and multiply-adds it with B vectors into
//            vector accumulators
//   tmul   - multiplies tiles of A and B into tile accumulators
enum class compute_path_kind_t { vector, tmul };

// How a level of the loop nest is emitted.
//
//   unrolled - every block is emitted at its position and the pointers of the
//              level do not move
//   looped   - a run of more than one block is a runtime loop that moves the
//              pointers of the level
enum class level_form_t { unrolled, looped };

// Which block of the N level holds the partial vector register or tile of
// `ldb_tail` columns.
//
//   separate - a block of its own, after the full ones left over
//   grouped  - the block of the full ones left over
enum class tail_grouping_t { separate, grouped };

// Blocking configuration: the blocks of M, N, K, and the batch. Every loop
// nest of the kernel walks the same blocks.
//
//   bd_block        - M rows per block
//   ld_block        - N elements per vector register or tile
//   ld_block2       - vector registers or tiles of N per block
//   rd_block        - K elements reduced per K block
//   bdb             - number of full M blocks
//   ldb2            - number of full N blocks
//   rdb             - number of full K blocks
//   bdb_tail        - M rows left over after the full M blocks
//   ldb2_tail       - full N vector registers or tiles left over after the
//                     full N blocks
//   ldb_tail        - N columns left over after every full N vector register
//                     or tile
//   rdb_tail        - K elements left over after the full K blocks
//   n_tail_grouping - which N block holds the partial vector register or tile
//   max_bs          - maximum batch size known at IR generation time
//   var_bs          - the batch size can change on each call, up to `max_bs`.
//                     The kernel reads `BS`.
struct blocking_conf_t {
    int bd_block = 0, ld_block = 0, ld_block2 = 0, rd_block = 0;
    dim_t bdb = 0, ldb2 = 0, rdb = 0;
    int bdb_tail = 0, ldb2_tail = 0, ldb_tail = 0, rdb_tail = 0;
    tail_grouping_t n_tail_grouping = tail_grouping_t::separate;
    dim_t max_bs = 0;
    bool var_bs = true;
};

// Compute path configuration.
//
//   kind                      - how the product is computed
//   dt_a/dt_b                 - element data type of A and B in memory
//   dt_acc                    - accumulation data type
//   lda/ldb                   - leading dimensions of A and B, in elements
//   vnni_granularity          - K elements of a column that B stores
//                               together, 1 for a plain B
//   batch_kind                - how a batch element gives the address of its
//                               A and B
//   a_tile                    - shapes of the A tiles, indexed by whether the
//                               tile holds the M tail
//   b_tile                    - shapes of the B tiles, indexed by whether the
//                               tile holds the N tail
//   c_tile                    - shapes of the accumulator tiles, indexed by
//                               whether the tile holds the M tail, then the N
//                               tail
//   a_load_hint/b_load_hint   - hints of the A and B loads. The vector
//                               compute path sets only `b_load_hint`.
//   rows_per_output_path_call - most rows of an accumulator tile that one
//                               output path call gets. 0 on the vector
//                               compute path, which passes a whole block in
//                               one call.
//
// When a level has no tail, its tail index holds the full shape. When it has
// only its tail tile, its full index holds the tail shape.
struct compute_path_conf_t {
    compute_path_kind_t kind = compute_path_kind_t::vector;
    data_type_t dt_a = data_type::undef;
    data_type_t dt_b = data_type::undef;
    data_type_t dt_acc = data_type::undef;
    dim_t lda = 0, ldb = 0;
    int vnni_granularity = 1;
    brgemm_batch_kind_t batch_kind = brgemm_addr;
    ir::tile_shape_t a_tile[2] = {}, b_tile[2] = {}, c_tile[2][2] = {};
    ir::mem_hint_t a_load_hint = ir::mem_hint_t::none;
    ir::mem_hint_t b_load_hint = ir::mem_hint_t::none;
    int rows_per_output_path_call = 0;
};

// A stage of the output path. Each one acts on the complete sum, so it runs
// only on a post-ops call.
//
//   src_wei_scale       - multiplies by the common source scale times the
//                         common weights scale
//   src_wei_scale_per_n - multiplies by the common source scale times the
//                         weights scale of each output column
//   bias                - adds the bias of each output column
//   injector_postops    - applies the attribute post-ops (eltwise, binary, sum)
//                         through the post-ops injector
//   dst_scale           - multiplies by the common destination scale
//
// A scale the call does not have counts as 1 in `src_wei_scale` and
// `src_wei_scale_per_n`.
enum class output_stage_t {
    src_wei_scale,
    src_wei_scale_per_n,
    bias,
    injector_postops,
    dst_scale,
};

// Output path configuration.
//
//   beta            - output scaling: 0 overwrites C, 1 accumulates into C
//   dt_c            - element data type of C in memory
//   dt_d            - element data type of D in memory
//   ldc/ldd         - leading dimensions of C and D, in elements
//   dt_bias         - element data type of the bias
//   post_ops        - the attribute post-ops, applied through the post-ops
//                     injector
//   dst_md          - the destination memory descriptor, which a binary
//                     post-op needs to locate its right-hand-side argument
//   dt_src_scales / dt_wei_scales - element data type of each scale, `undef`
//                                   when the call does not have it
//
// Adding C and the store are not stages. The builder emits them on every
// call: adding C before the stages when `beta` is 1, and the store after them.
struct output_conf_t {
    float beta = 0.0f;
    data_type_t dt_c = data_type::undef;
    data_type_t dt_d = data_type::undef;
    dim_t ldc = 0, ldd = 0;
    data_type_t dt_bias = data_type::undef;
    post_ops_t post_ops;
    memory_desc_t dst_md;
    data_type_t dt_src_scales = data_type::undef;
    data_type_t dt_wei_scales = data_type::undef;
};

// Store configuration of one kind of call.
//
//   to_d                  - the blocks are stored to D through `ptr_D`, to C
//                           otherwise
//   stages                - the output stages, in the order they run before
//                           the store
//   interleave_acc_stores - the accumulators are stored in the K steps when
//                           the batch and K levels are unrolled, see
//                           `block_acc_stores()`
//   prefetch              - each block prefetches for write the lines it
//                           stores
//   convert_acc           - the stores convert the accumulators to the data
//                           type of the destination
//   max_postops_rhs_regs  - the most right-hand-side arguments of
//                           `injector_postops` that `load_stage_regs()` loads
//                           in registers. The injector reads the others itself
//   use_workspace         - the allocator provides the workspace registers of
//                           the `inject_postops` operations of the
//                           `injector_postops` stage, see
//                           `ir::ir_t::inject_postops()`. Otherwise the
//                           injector picks them itself and saves them
struct store_conf_t {
    bool to_d = false;
    std::vector<output_stage_t> stages;
    bool interleave_acc_stores = false;
    bool prefetch = false;
    bool convert_acc = false;
    int max_postops_rhs_regs = 0;
    bool use_workspace = false;

    bool has_stage(output_stage_t stage) const {
        return std::find(stages.begin(), stages.end(), stage) != stages.end();
    }
};

// Loop nest configuration: how one loop nest walks the blocks and stores them.
//
//   innermost_loop - which of the M and N levels is inside the other
//   m_form/n_form  - how the M and N levels are emitted
//   bs_form        - how the batch level is emitted, looped with `var_bs`
//   k_form         - how the K level is emitted
//   store          - how the nest stores its blocks
struct nest_conf_t {
    brgemm_kernel_innermost_loop_t innermost_loop = brgemm_ld_loop_innermost;
    level_form_t m_form = level_form_t::looped;
    level_form_t n_form = level_form_t::looped;
    level_form_t bs_form = level_form_t::looped;
    level_form_t k_form = level_form_t::looped;
    store_conf_t store;
};

// Builder configuration.
//
//   blocking              - blocking configuration
//   compute_path          - compute path configuration
//   output                - output path configuration
//   nest_without_post_ops - loop nest of the calls with `do_post_ops == 0`,
//                           and of every call when post-ops are not
//                           applicable
//   nest_with_post_ops    - loop nest of the calls with `do_post_ops != 0`
//                           when post-ops are applicable
//
// A nest configuration holds everything that defines its nest, including what
// both nests share, such as `innermost_loop`. Code that emits a loop nest
// reads the configuration of that nest.
//
// A call without post-ops applies no output stage, so only the store of
// `nest_with_post_ops` has output stages. Code that needs to know whether the
// kernel has an output stage, such as the bias, reads
// `nest_with_post_ops.store`.
//
// The member functions derive the addressing of the builder from the module
// configurations.
struct conf_t {
    blocking_conf_t blocking;
    compute_path_conf_t compute_path;
    output_conf_t output;
    nest_conf_t nest_without_post_ops;
    nest_conf_t nest_with_post_ops;

    // True if a post-ops call has anything to apply, that is if the store of
    // `nest_with_post_ops` has output stages or converts the accumulators.
    // Otherwise the kernel ignores `do_post_ops` and runs
    // `nest_without_post_ops` on every call.
    bool are_post_ops_applicable() const {
        const store_conf_t &store_cfg = nest_with_post_ops.store;
        return !store_cfg.stages.empty() || store_cfg.convert_acc;
    }

    // Element sizes in bytes of A, B, C, D, and the bias. The bias size is 0
    // without a bias.
    int dt_sz_a() const {
        return (int)types::data_type_size(compute_path.dt_a);
    }
    int dt_sz_b() const {
        return (int)types::data_type_size(compute_path.dt_b);
    }
    int dt_sz_c() const { return (int)types::data_type_size(output.dt_c); }
    int dt_sz_d() const { return (int)types::data_type_size(output.dt_d); }
    int dt_sz_bias() const {
        const store_conf_t &store_cfg = nest_with_post_ops.store;
        return store_cfg.has_stage(output_stage_t::bias)
                ? (int)types::data_type_size(output.dt_bias)
                : 0;
    }
    // Element size in bytes of a per-N weights scale, 0 for a common one,
    // which is never indexed.
    int dt_sz_wei_scales() const {
        const store_conf_t &store_cfg = nest_with_post_ops.store;
        return store_cfg.has_stage(output_stage_t::src_wei_scale_per_n)
                ? (int)types::data_type_size(output.dt_wei_scales)
                : 0;
    }

    // Distance in bytes a B load prefetches ahead, one K block of B rows.
    dim_t rdb_b_off() const {
        return dt_sz_b() * blocking.rd_block * compute_path.ldb;
    }

    // Byte offset of an element of A, B, C, D, the bias, or a per-N weights
    // scale. `bd` is the row, `rd` the K index, and `ld` the N index of the
    // element, counted from where the pointers stand. The immediate of a
    // pointer move comes from the same functions. B keeps `vnni_granularity` K
    // elements of a column together, and `rd` of B is a multiple of it.
    //
    // These are the constants the builder encodes into the operation, the
    // `disp` of `ir::mem_t`. They are functions rather than expressions written
    // at each use because `init_conf()` range-checks the largest of them
    // against int32, and the check is only meaningful if there is consistency
    // between the check and the builder.
    dim_t a_off(dim_t bd, dim_t rd) const {
        return dt_sz_a() * (bd * compute_path.lda + rd);
    }

    dim_t b_off(dim_t rd, dim_t ld) const {
        return dt_sz_b()
                * (rd * compute_path.ldb + ld * compute_path.vnni_granularity);
    }

    dim_t c_off(dim_t bd, dim_t ld) const {
        return dt_sz_c() * (bd * output.ldc + ld);
    }

    dim_t d_off(dim_t bd, dim_t ld) const {
        return dt_sz_d() * (bd * output.ldd + ld);
    }

    // Byte offset of an element and `mem_dt` of the stores to C or D, whichever
    // `store_cfg` selects.
    dim_t store_off(const store_conf_t &store_cfg, dim_t bd, dim_t ld) const {
        return store_cfg.to_d ? d_off(bd, ld) : c_off(bd, ld);
    }

    data_type_t store_dt(const store_conf_t &store_cfg) const {
        return store_cfg.to_d ? output.dt_d : output.dt_c;
    }

    // One bias value per output column, so the offset has no row term.
    dim_t bias_off(dim_t ld) const { return dt_sz_bias() * ld; }

    // A per-N weights scale is indexed like the bias.
    dim_t wei_scale_off(dim_t ld) const { return dt_sz_wei_scales() * ld; }

    // Load-dimension element the vector `ld` of the block starts at, counted
    // from where the B and C pointers stand. B and C differ only in the
    // element size they scale it by.
    dim_t ld_pos(const out_block_t &blk, int ld) const {
        return blk.ld_start + (dim_t)ld * blocking.ld_block;
    }
};

} // namespace brgemm_ir
} // namespace x64
} // namespace cpu
} // namespace impl
} // namespace dnnl

#endif
