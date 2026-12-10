/*******************************************************************************
* Copyright 2022 Intel Corporation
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
#include <iterator>
#include <sstream>
#include <initializer_list>

#include "oneapi/dnnl/dnnl_graph.hpp"
#include "utils/fill.hpp"
#include "utils/parser.hpp" // get_substr()

#include "flex_rewrite.hpp"
#include "parser.hpp"

namespace graph {

namespace {
// util functions
template <typename T>
std::string stdvec2string(const std::vector<T> &v) {
    std::string s;
    if (v.empty()) return s;

    s.append("[");
    const size_t sz = v.size() - 1;
    for (size_t i = 0; i < sz; i++) {
        s.append(std::to_string(v[i])).append(", ");
    }
    s.append(std::to_string(v[sz])).append("]");
    return s;
}

inline bool is_int8_quantization(const deserialized_op_t &aop) {
    if (aop.kind_ == "Dequantize") {
        const auto dt = aop.in_lts_.front().get_data_type();
        return (dt == logical_tensor::data_type::u8
                || dt == logical_tensor::data_type::s8);
    } else if (aop.kind_ == "Quantize") {
        const auto dt = aop.out_lts_.front().get_data_type();
        return (dt == logical_tensor::data_type::u8
                || dt == logical_tensor::data_type::s8);
    } else {
        // should not reach here
        return false;
    }
}

// Select: only rewrite src_1/src_2/dst as `cond` is always `bool`.
void dt_rewrite_select(deserialized_op_t &select, const std::string &dt) {
    select.in_lts_[1].data_type_ = dt;
    select.in_lts_[2].data_type_ = dt;
    select.out_lts_[0].data_type_ = dt;
}

// Normalization ops: only rewrite src/dst/diff_src/diff_dst as f16
// normalization still requires f32 for gamma/beta/etc. This is good for most of
// the cases. But there is a potential issue if gamma/beta/etc is connected to
// another op which will rewrite the data type at other places.
void dt_rewrite_norm(deserialized_op_t &norm, const std::string &dt) {
    if (norm.kind_ == "BatchNormTrainingBackward"
            || norm.kind_ == "LayerNormBackward") {
        // rewrite for src/diff_dst/diff_src.
        norm.in_lts_[0].data_type_ = dt;
        norm.in_lts_[1].data_type_ = dt;
        norm.out_lts_[0].data_type_ = dt;
    } else {
        // only rewrite for src/dst.
        norm.in_lts_[0].data_type_ = dt;
        norm.out_lts_[0].data_type_ = dt;
    }
}

void split_ncx(const std::string &data_format, const dims_t &in, int64_t &n,
        int64_t &c, dims_t &x) {
    x.clear();
    n = in[0];
    if (data_format == "NCX") {
        c = in[1];
        for (size_t i = 2; i < in.size(); i++) {
            x.emplace_back(in[i]);
        }
    } else { // NXC
        for (size_t i = 1; i < in.size() - 1; i++) {
            x.emplace_back(in[i]);
        }
        c = in[in.size() - 1];
    }
}

void merge_ncx(const std::string &data_format, dims_t &out, int64_t n,
        int64_t c, const dims_t &x) {
    out.clear();
    out.push_back(n);
    if (data_format == "NCX") {
        out.push_back(c);
        for (size_t i = 0; i < x.size(); i++) {
            out.push_back(x[i]);
        }
    } else { // NXC
        for (size_t i = 0; i < x.size(); i++) {
            out.push_back(x[i]);
        }
        out.push_back(c);
    }
}

void split_oix(const std::string &data_format, const dims_t &in, dims_t &oi,
        dims_t &x) {
    x.clear();
    if (data_format == "OIX" || data_format == "IOX") {
        for (size_t i = 2; i < in.size(); i++) {
            x.push_back(in[i]);
        }
        if (data_format == "OIX") {
            oi = {in[0], in[1]};
        } else { //IOX
            oi = {in[1], in[0]};
        }

    } else if (data_format == "XIO" || data_format == "XOI") {
        for (size_t i = 0; i < in.size() - 2; i++) {
            x.push_back(in[i]);
        }
        if (data_format == "XIO") {
            oi = {in[in.size() - 1], in[in.size() - 2]};
        } else { // XOI
            oi = {in[in.size() - 2], in[in.size() - 1]};
        }
    }
}

bool is_unknown(int64_t dim) {
    return dim == DNNL_GRAPH_UNKNOWN_DIM;
}

bool has_unknown(std::initializer_list<int64_t> dims) {
    return std::any_of(dims.begin(), dims.end(), is_unknown);
}

// Conflicting dimensions are left unknown instead of being reported: the
// library owns graph validation and rejects such a graph with its own
// diagnostics, while the unknown dimension marks where the conflict is.
void broadcast(const dims_t &lhs, const dims_t &rhs, dims_t &dst) {
    const size_t rank = std::max(lhs.size(), rhs.size());
    const size_t lhs_offset = rank - lhs.size();
    const size_t rhs_offset = rank - rhs.size();
    // `dst` may alias `lhs` or `rhs`.
    dims_t res(rank);
    for (size_t i = 0; i < rank; ++i) {
        const int64_t lhs_dim = i >= lhs_offset ? lhs[i - lhs_offset] : 1;
        const int64_t rhs_dim = i >= rhs_offset ? rhs[i - rhs_offset] : 1;
        if (lhs_dim == rhs_dim || rhs_dim == 1) {
            res[i] = lhs_dim;
        } else if (lhs_dim == 1) {
            res[i] = rhs_dim;
        } else {
            res[i] = DNNL_GRAPH_UNKNOWN_DIM;
        }
    }
    dst = std::move(res);
}

// Unlike `broadcast`, `src` may only stretch its unit dims to `dst` and never
// changes `dst`'s shape, so a mismatch can only mark `dst` dims unknown.
void one_way_broadcast(const dims_t &src, dims_t &dst) {
    if (src.size() > dst.size()) {
        std::fill(dst.begin(), dst.end(), DNNL_GRAPH_UNKNOWN_DIM);
        return;
    }
    const size_t offset = dst.size() - src.size();
    for (size_t i = 0; i < src.size(); ++i) {
        if (src[i] != dst[offset + i] && src[i] != 1)
            dst[offset + i] = DNNL_GRAPH_UNKNOWN_DIM;
    }
}

// Only graph inputs are rewritable with `--in-shapes`; intermediate tensors are
// marked as inferred to point a user to the upstream op that produced them.
void print_infer_error(const deserialized_op_t &aop,
        const std::map<size_t, logical_tensor::dims> &shapes,
        const std::vector<size_t> &input_ports, const std::string &reason) {
    std::string inputs;
    for (const auto &lt : aop.in_lts_) {
        const auto it = shapes.find(lt.id_);
        const dims_t dims = it != shapes.end() ? it->second : dims_t();
        const bool is_graph_input
                = std::find(input_ports.begin(), input_ports.end(), lt.id_)
                != input_ports.end();
        if (!inputs.empty()) inputs.append(", ");
        inputs.append("tensor ")
                .append(std::to_string(lt.id_))
                .append(" ")
                .append(dims.empty() ? "[]" : stdvec2string(dims))
                .append(is_graph_input ? " (graph input)" : " (inferred)");
    }
    BENCHDNN_PRINT(0,
            "Error: could not infer shapes for op id=\'%zu\' name=\'%s\' "
            "kind=\'%s\': %s. Inputs: %s.\n",
            aop.id_, aop.name_.c_str(), aop.kind_.c_str(), reason.c_str(),
            inputs.c_str());
}

std::string rank_reason(size_t rank, size_t min_rank) {
    return "input rank " + std::to_string(rank) + " is less than "
            + std::to_string(min_rank);
}

// Returns a non-empty reason if `axis` doesn't index a tensor of `rank`.
std::string normalize_axis(int64_t &axis, size_t rank) {
    const int64_t r = static_cast<int64_t>(rank);
    const int64_t norm = axis < 0 ? axis + r : axis;
    if (norm < 0 || norm >= r)
        return "axis " + std::to_string(axis) + " is out of range for rank "
                + std::to_string(rank);
    axis = norm;
    return {};
}

// Output formulas index spatial attributes per spatial dimension.
std::string attr_size_reason(
        const std::string &name, const dims_t &attr, size_t n_spatial) {
    if (attr.size() >= n_spatial) return {};
    return "attribute \'" + name + "\' has " + std::to_string(attr.size())
            + " values, expected " + std::to_string(n_spatial);
}

// Returns `pad_begin` and `pad_end` for each dimension, or a non-empty reason
// when the attributes can't be applied to `spatial_dims`.
std::string calculate_paddings(dims_t &pads_begin, dims_t &pads_end,
        const deserialized_op_t &aop, const dims_t &spatial_dims,
        const dims_t &strides, const dims_t &kernel, bool deconv) {
    const size_t n_spatial = spatial_dims.size();
    const auto get_attr = [&](const std::string &name) {
        const auto it = aop.attrs_.find(name);
        return it != aop.attrs_.end() ? it->second.s64_vector_ : dims_t();
    };
    pads_begin = get_attr("pads_begin");
    pads_end = get_attr("pads_end");
    if (pads_begin.empty()) { pads_begin.assign(n_spatial, 0); }
    if (pads_end.empty()) { pads_end.assign(n_spatial, 0); }

    for (const auto &reason : {attr_size_reason("strides", strides, n_spatial),
                 attr_size_reason("kernel", kernel, n_spatial),
                 attr_size_reason("pads_begin", pads_begin, n_spatial),
                 attr_size_reason("pads_end", pads_end, n_spatial)}) {
        if (!reason.empty()) return reason;
    }
    for (size_t i = 0; i < n_spatial; i++) {
        if (strides[i] == 0) return "attribute \'strides\' has a zero value";
    }

    if (aop.attrs_.find("auto_pad") != aop.attrs_.end()
            && aop.attrs_.at("auto_pad").str_value_ != "None") {
        const std::string &auto_pad = aop.attrs_.at("auto_pad").str_value_;
        if (auto_pad == "VALID") {
            for (size_t i = 0; i < n_spatial; i++) {
                pads_begin[i] = 0;
                pads_end[i] = 0;
            }
        } else if (auto_pad == "SAME_UPPER" || auto_pad == "SAME_LOWER") {
            // total padding is the same for both conditions
            for (size_t i = 0; i < n_spatial; i++) {
                // Pads can't be unknown, and any value is fine: the output
                // dimension is unknown anyway.
                if (has_unknown({spatial_dims[i], kernel[i]})) continue;
                auto dst_dim = (spatial_dims[i] + strides[i] - 1) / strides[i];
                auto pad_needed = deconv ? kernel[i] - strides[i]
                                         : (dst_dim - 1) * strides[i]
                                + kernel[i] - spatial_dims[i];
                if (pad_needed >= 0) {
                    pads_begin[i] = auto_pad == "SAME_LOWER"
                            ? ((pad_needed + 1) / 2)
                            : (pad_needed / 2);
                    pads_end[i] = pad_needed - pads_begin[i];
                }
            }
        } else {
            return "attribute \'auto_pad\' has an invalid value \'" + auto_pad
                    + "\'";
        }
    }

    return {};
}

} // namespace

int flex_rewrite_t::rewrite(deserialized_graph_t &dgraph) {
    bool change_stride = false;
    SAFE(inports_shape_rewrite(dgraph, change_stride), WARN);

    if (!(op_attrs_.size() == 1 && op_attrs_.count(0)
                && op_attrs_.at(0) == "default")) {
        // rewrite the op attributes.
        SAFE(op_attrs_rewrite(dgraph), WARN);
    }

    // infer output shapes of the graph.
    SAFE(infer_output_shape(dgraph, change_stride), WARN);

    // rewrite output shapes/strides based on user input.
    SAFE(outports_shape_rewrite(dgraph), WARN);

    // set the scales and zero points properly based on user input.
    SAFE(quantized_graph_rewrite(dgraph), WARN);

    // rewrite op kinds
    SAFE(op_kind_rewrite(dgraph), WARN);

    // rewrite graph-level attributes, such as floating-point math mode.
    SAFE(graph_attrs_rewrite(dgraph), WARN);

    // rewrite some linked attributes and shape, such as group_shape and scale
    // shape for grouped quantization.
    SAFE(linked_shape_and_attr_rewrite(dgraph), WARN);

    // rewrite data types in the graph.
    SAFE(dt_rewrite(dgraph), WARN);
    SAFE(dt_map_rewrite(dgraph), WARN);

    // rewrite tensor property types in the graph.
    SAFE(tensor_property_rewrite(dgraph), WARN);

    return OK;
}

int flex_rewrite_t::linked_shape_and_attr_rewrite(
        deserialized_graph_t &dgraph) {
    for (auto &aop : dgraph.ops_) {
        if (aop.kind_ == "DynamicDequantize") {
            auto &attr = aop.attrs_;
            // Keep the check for legacy attributes: if qtype is per_group, the
            // group_shape must be specified. But now, the user can also specify
            // mask + group_shape. So once group_shape is provided, we think
            // it's per-group quantization and proceed the rewrite.
            const bool legacy_per_group = attr.find("qtype") != attr.end()
                    && attr["qtype"].str_value_ == "per_group";
            const bool has_group_shape = attr.find("group_shape") != attr.end()
                    && !attr["group_shape"].s64_vector_.empty();
            if (legacy_per_group && !has_group_shape) {
                BENCHDNN_PRINT(0,
                        "Error: missed `group-shape` attribute for "
                        "per-group quantization for op with id=\'%zu\'\n",
                        aop.id_);
                SAFE(FAIL, WARN);
            }
            if (!has_group_shape) continue;
            bool input_shape_rewrite = std::any_of(aop.in_lts_.begin(),
                    aop.in_lts_.end(), [&](const deserialized_lt_t &in_lt) {
                return in_shapes_.count(in_lt.id_)
                        && in_shapes_[in_lt.id_] != "default";
            });
            bool group_shape_rewrite = op_attrs_.count(aop.id_)
                    && parse_attrs(op_attrs_.at(aop.id_)).count("group_shape");

            auto &group_shape = attr["group_shape"].s64_vector_;
            const auto &src_lt = aop.in_lts_[0];

            if (!group_shape_rewrite && !input_shape_rewrite) continue;
            if (input_shape_rewrite && group_shape_rewrite) {
                // if both input shapes and group_shape are provided, check if
                // the new shape are valid.
                auto &scale_lt = aop.in_lts_[1];
                if (src_lt.shape_.size() != scale_lt.shape_.size()) {
                    BENCHDNN_PRINT(0,
                            "Error: the ndims of scale tensor should align "
                            "with the ndims of input tensor for op with "
                            "id=\'%zu\'\n",
                            aop.id_);
                    SAFE(FAIL, WARN);
                }

                if (src_lt.shape_.size() != group_shape.size()) {
                    BENCHDNN_PRINT(0,
                            "Error: the ndims of `group-shape` attribute "
                            "should align with the input ndims for op with "
                            "id=\'%zu\'\n",
                            aop.id_);
                    SAFE(FAIL, WARN);
                }

                for (size_t idx = 0; idx < src_lt.shape_.size(); ++idx) {
                    if (src_lt.shape_[idx]
                            != scale_lt.shape_[idx] * group_shape[idx]) {
                        BENCHDNN_PRINT(0,
                                "Error: the input shape should equal with the "
                                "product of corresponding dimension of scale "
                                "shape and group shape, input shape: %lld, "
                                "scale shape: %lld, group shape: %lld\n",
                                (long long)src_lt.shape_[idx],
                                (long long)scale_lt.shape_[idx],
                                (long long)group_shape[idx]);
                        SAFE(FAIL, WARN);
                    }
                }

                if (aop.in_lts_.size() > 2) {
                    auto &zp_lt = aop.in_lts_[2];
                    if (scale_lt.shape_.size() != zp_lt.shape_.size()) {
                        BENCHDNN_PRINT(0,
                                "Error: the ndims of scale tensor should align "
                                "with the ndims of zero-point tensor for op "
                                "with id=\'%zu\'\n",
                                aop.id_);
                        SAFE(FAIL, WARN);
                    }

                    for (size_t idx = 0; idx < scale_lt.shape_.size(); ++idx) {
                        if (scale_lt.shape_[idx] != zp_lt.shape_[idx]) {
                            BENCHDNN_PRINT(0,
                                    "Error: the shape of zero-point tensor "
                                    "should be the same as the shape of scale "
                                    "tensor for op with id=\'%zu\'\n",
                                    aop.id_);
                            SAFE(FAIL, WARN);
                        }
                    }
                }
                continue;
            }

            if (group_shape_rewrite && !input_shape_rewrite) {
                // if user only rewrite group shape attribute, update the scale
                // shape and zps shape (if available) accordingly.
                dims_t new_group_quant_scale_zps_dims(
                        src_lt.shape_.size(), DNNL_GRAPH_UNKNOWN_DIM);
                if (src_lt.shape_.size() != group_shape.size()) {
                    BENCHDNN_PRINT(0,
                            "Error: the ndims of `group-shape` attribute "
                            "should align with the input ndims for op with "
                            "id=\'%zu\'\n",
                            aop.id_);
                    SAFE(FAIL, WARN);
                }

                for (size_t idx = 0; idx < src_lt.shape_.size(); ++idx) {
                    if (src_lt.shape_[idx] % group_shape[idx] != 0) {
                        BENCHDNN_PRINT(0,
                                "Error: the dimension of `group-shape` "
                                "attribute should be divisible by the "
                                "corresponding dimensions of the input shape, "
                                "group shape: %lld, input shape: %lld\n",
                                (long long)group_shape[idx],
                                (long long)src_lt.shape_[idx]);
                        SAFE(FAIL, WARN);
                    }
                    new_group_quant_scale_zps_dims[idx]
                            = src_lt.shape_[idx] / group_shape[idx];
                }

                auto &scale_lt = aop.in_lts_[1];
                scale_lt.shape_ = new_group_quant_scale_zps_dims;
                if (dgraph.lt_2_mtag_[scale_lt.id_] == "not_available") {
                    BENCHDNN_PRINT(0, "%s\n",
                            "Error: scale input does not support "
                            "non-contiguous memory.");
                    SAFE(FAIL, WARN);
                }
                scale_lt.stride_ = memory_tag2strides(
                        scale_lt.shape_, dgraph.lt_2_mtag_[scale_lt.id_]);

                if (aop.in_lts_.size() > 2) {
                    auto &zp_lt = aop.in_lts_[2];
                    zp_lt.shape_ = new_group_quant_scale_zps_dims;
                    if (dgraph.lt_2_mtag_[zp_lt.id_] == "not_available") {
                        BENCHDNN_PRINT(0, "%s\n",
                                "Error: zero point input does not support "
                                "non-contiguous memory.");
                        SAFE(FAIL, WARN);
                    }
                    zp_lt.stride_ = memory_tag2strides(
                            zp_lt.shape_, dgraph.lt_2_mtag_[zp_lt.id_]);
                }
            } else if (input_shape_rewrite && !group_shape_rewrite) {
                // if user only rewrites input shapes, update the group-shape
                // attribute accordingly.
                auto &scale_lt = aop.in_lts_[1];
                if (src_lt.shape_.size() != scale_lt.shape_.size()) {
                    BENCHDNN_PRINT(0,
                            "Error: the ndims of scale tensor should align "
                            "with the ndims of input tensor for op with "
                            "id=\'%zu\'\n",
                            aop.id_);
                    SAFE(FAIL, WARN);
                }

                group_shape = std::vector<int64_t>(src_lt.shape_.size(), 1);
                for (size_t idx = 0; idx < src_lt.shape_.size(); ++idx) {
                    if (src_lt.shape_[idx] % scale_lt.shape_[idx] != 0) {
                        BENCHDNN_PRINT(0,
                                "Error: the dimension of scale  shape should "
                                "be divisible by the corresponding dimensions "
                                "of the input  shape, scale shape: %lld, input "
                                "shape: %lld\n",
                                (long long)scale_lt.shape_[idx],
                                (long long)src_lt.shape_[idx]);
                        SAFE(FAIL, WARN);
                    }
                    group_shape[idx]
                            = src_lt.shape_[idx] / scale_lt.shape_[idx];
                }
            }
        }
    }

    return OK;
}

// Propagates shapes from graph inputs through every op in topological order
// and overwrites intermediate and output tensor shapes.
//
// The function only computes shapes; it doesn't validate the graph. Graph
// validation belongs to the library, because the library is what users get
// and benchdnn must not mask or duplicate its checks. Therefore:
// * When shapes can't be computed at all (an input rank too low to index, an
//   axis or a transpose order out of range, a spatial attribute shorter than
//   the number of spatial dims, a zero stride, an invalid `auto_pad` or
//   `weights_format`), the function prints the op id, name, kind and its
//   input tensors and returns FAIL. Continuing would read out of bounds or
//   produce numbers with no meaning.
// * When inputs are computable but conflict with each other (non-broadcastable
//   dims, a MatMul K mismatch, a reshape volume mismatch, a Select `cond` not
//   broadcastable to the output), the affected output dims are set to
//   DNNL_GRAPH_UNKNOWN_DIM and inference continues. The library rejects such a
//   graph, and the unknown dims point at the conflicting op. A library
//   accepting the conflicting inputs is a library bug.
// * Unknown input dims propagate as unknown output dims, so a single conflict
//   doesn't turn into a cascade of benchdnn failures downstream.
int flex_rewrite_t::infer_output_shape(
        deserialized_graph_t &dgraph, bool change_stride) {
    auto &shapes = dgraph.graph_tensors_;
    for (auto &aop : dgraph.ops_) {
        auto kind = opstr2kind(aop.kind_);
        size_t in0, in1, out0;
        int64_t n, c, axis, concat_dim, groups, in_size, out_size,
                dst_c_idx = 0;
        dims_t strides, kernel, pads_begin, pads_end, dilations, spatial_dims,
                output_padding;
        dims_t dst_spatial_dims, a_dims, b_dims, wei_oc_ic, dst_dims, order;
        std::string data_format, weights_format, auto_broadcast;
        bool floor, special_zero;
        // A non-empty reason means the shapes can't be computed at all, as
        // opposed to conflicting values, which are left for the library.
        std::string err;
        // set default value for some attributes
        if (aop.attrs_.find("data_format") != aop.attrs_.end()
                && aop.attrs_["data_format"].str_value_ == "NCX") {
            data_format = "NCX";
        } else {
            data_format = "NXC";
        }
        if (aop.attrs_.find("auto_broadcast") != aop.attrs_.end()
                && aop.attrs_["auto_broadcast"].str_value_ == "none") {
            auto_broadcast = "none";
        } else {
            auto_broadcast = "numpy";
        }
        if (aop.attrs_.find("weights_format") != aop.attrs_.end()) {
            weights_format = aop.attrs_["weights_format"].str_value_;
        } else if (aop.kind_.find("ConvTranspose") != std::string::npos) {
            // ConvTanspose fwd/bwd ops
            weights_format = "XOI";
        } else {
            // Conv fwd/bwd ops
            weights_format = "XIO";
        }
        if (aop.attrs_.find("groups") != aop.attrs_.end()) {
            groups = aop.attrs_["groups"].s64_value_;
        } else {
            groups = 1;
        }
        // Splits `src` and `wei` and computes pads shared by convolution-like
        // ops. Returns a non-empty reason if shapes can't be computed.
        const auto conv_prologue = [&](const dims_t &src, const dims_t &wei,
                                           bool deconv) -> std::string {
            if (src.size() < 2) return rank_reason(src.size(), 2);
            if (wei.size() < 2)
                return "weights rank " + std::to_string(wei.size())
                        + " is less than 2";
            split_ncx(data_format, src, n, c, spatial_dims);
            wei_oc_ic.clear();
            split_oix(weights_format, wei, wei_oc_ic, kernel);
            if (wei_oc_ic.empty())
                return "attribute \'weights_format\' has an invalid value \'"
                        + weights_format + "\'";
            strides = aop.attrs_["strides"].s64_vector_;
            dilations = aop.attrs_["dilations"].s64_vector_;
            std::string reason = calculate_paddings(pads_begin, pads_end, aop,
                    spatial_dims, strides, kernel, deconv);
            if (!reason.empty()) return reason;
            aop.attrs_["pads_begin"].s64_vector_ = pads_begin;
            aop.attrs_["pads_end"].s64_vector_ = pads_end;
            return {};
        };
        switch (kind) {
            // infer_identity_output_shape
            case dnnl::graph::op::kind::Abs:
            case dnnl::graph::op::kind::AbsBackward:
            case dnnl::graph::op::kind::BatchNormInference:
            case dnnl::graph::op::kind::Clamp:
            case dnnl::graph::op::kind::ClampBackward:
            case dnnl::graph::op::kind::Dequantize:
            case dnnl::graph::op::kind::DynamicDequantize:
            case dnnl::graph::op::kind::DynamicQuantize:
            case dnnl::graph::op::kind::Elu:
            case dnnl::graph::op::kind::EluBackward:
            case dnnl::graph::op::kind::Exp:
            case dnnl::graph::op::kind::GELU:
            case dnnl::graph::op::kind::GELUBackward:
            case dnnl::graph::op::kind::GenIndex:
            case dnnl::graph::op::kind::GreaterEqual:
            case dnnl::graph::op::kind::HardSigmoid:
            case dnnl::graph::op::kind::HardSigmoidBackward:
            case dnnl::graph::op::kind::HardSwish:
            case dnnl::graph::op::kind::HardSwishBackward:
            case dnnl::graph::op::kind::InterpolateBackward:
            case dnnl::graph::op::kind::LeakyReLU:
            case dnnl::graph::op::kind::Log:
            case dnnl::graph::op::kind::LogSoftmax:
            case dnnl::graph::op::kind::LogSoftmaxBackward:
            case dnnl::graph::op::kind::Mish:
            case dnnl::graph::op::kind::MishBackward:
            case dnnl::graph::op::kind::Pow:
            case dnnl::graph::op::kind::PReLU:
            case dnnl::graph::op::kind::Quantize:
            case dnnl::graph::op::kind::Reciprocal:
            case dnnl::graph::op::kind::ReLU:
            case dnnl::graph::op::kind::ReLUBackward:
            case dnnl::graph::op::kind::Reorder:
            case dnnl::graph::op::kind::RMSNorm:
            case dnnl::graph::op::kind::Round:
            case dnnl::graph::op::kind::Sigmoid:
            case dnnl::graph::op::kind::SigmoidBackward:
            case dnnl::graph::op::kind::SoftMaxBackward:
            case dnnl::graph::op::kind::SoftPlus:
            case dnnl::graph::op::kind::SoftPlusBackward:
            case dnnl::graph::op::kind::Sqrt:
            case dnnl::graph::op::kind::SqrtBackward:
            case dnnl::graph::op::kind::Square:
            case dnnl::graph::op::kind::Tanh:
            case dnnl::graph::op::kind::TanhBackward:
            case dnnl::graph::op::kind::TypeCast:
            case dnnl::graph::op::kind::Dropout:
            // infer_bias_add_output_shape
            case dnnl::graph::op::kind::BiasAdd:
                in0 = aop.in_lts_[0].id_;
                out0 = aop.out_lts_[0].id_;
                shapes[out0] = shapes[in0];
                break;
            // infer_pool_bwd_output_shape
            case dnnl::graph::op::kind::MaxPoolBackward:
                in0 = aop.in_lts_[0].id_;
                out0 = aop.out_lts_[0].id_;
                shapes[out0] = shapes[in0];
                if (shapes[in0].size() < 2) {
                    err = rank_reason(shapes[in0].size(), 2);
                    break;
                }
                split_ncx(data_format, shapes[in0], n, c, spatial_dims);
                strides = aop.attrs_["strides"].s64_vector_;
                kernel = aop.attrs_["kernel"].s64_vector_;
                err = calculate_paddings(pads_begin, pads_end, aop,
                        spatial_dims, strides, kernel, false);
                if (!err.empty()) break;
                aop.attrs_["pads_begin"].s64_vector_ = pads_begin;
                aop.attrs_["pads_end"].s64_vector_ = pads_end;
                break;
            // infer_elemwise_arithmetic_output_shape
            // need to handle auto_broadcast
            case dnnl::graph::op::kind::Add:
            case dnnl::graph::op::kind::Divide:
            case dnnl::graph::op::kind::Maximum:
            case dnnl::graph::op::kind::Minimum:
            case dnnl::graph::op::kind::Multiply:
            case dnnl::graph::op::kind::SquaredDifference:
            case dnnl::graph::op::kind::Subtract:
                in0 = aop.in_lts_[0].id_;
                in1 = aop.in_lts_[1].id_;
                out0 = aop.out_lts_[0].id_;
                if (auto_broadcast == "none") {
                    shapes[out0] = shapes[in0];
                } else {
                    broadcast(shapes[in0], shapes[in1], shapes[out0]);
                }
                break;
            // infer_pool_output_shape
            case dnnl::graph::op::kind::AvgPool:
            case dnnl::graph::op::kind::MaxPool:
                in0 = aop.in_lts_[0].id_;
                out0 = aop.out_lts_[0].id_;
                shapes[out0].clear();
                if (shapes[in0].size() < 2) {
                    err = rank_reason(shapes[in0].size(), 2);
                    break;
                }
                split_ncx(data_format, shapes[in0], n, c, spatial_dims);

                floor = true;
                if (aop.attrs_.find("rounding_type") != aop.attrs_.end()
                        && aop.attrs_["rounding_type"].str_value_ == "ceil") {
                    floor = false;
                }
                strides = aop.attrs_["strides"].s64_vector_;
                kernel = aop.attrs_["kernel"].s64_vector_;
                if (aop.attrs_.find("dilations") != aop.attrs_.end()) {
                    dilations = aop.attrs_["dilations"].s64_vector_;
                } else {
                    dilations.resize(kernel.size());
                    for (size_t i = 0; i < dilations.size(); i++) {
                        dilations[i] = 1;
                    }
                }
                err = calculate_paddings(pads_begin, pads_end, aop,
                        spatial_dims, strides, kernel, false);
                if (err.empty())
                    err = attr_size_reason(
                            "dilations", dilations, spatial_dims.size());
                if (!err.empty()) break;
                aop.attrs_["pads_begin"].s64_vector_ = pads_begin;
                aop.attrs_["pads_end"].s64_vector_ = pads_end;
                dst_spatial_dims.clear();
                for (size_t i = 0; i < spatial_dims.size(); i++) {
                    if (has_unknown({spatial_dims[i], kernel[i]})) {
                        dst_spatial_dims.push_back(DNNL_GRAPH_UNKNOWN_DIM);
                        continue;
                    }
                    auto padded = spatial_dims[i] + pads_begin[i] + pads_end[i];
                    auto dilated = dilations[i] * (kernel[i] - 1) + 1;
                    if (floor) {
                        dst_spatial_dims.push_back(
                                (padded - dilated) / strides[i] + 1);
                    } else {
                        dst_spatial_dims.push_back(
                                (padded - dilated - 1) / strides[i] + 2);
                    }
                }
                merge_ncx(data_format, shapes[out0], n, c, dst_spatial_dims);
                break;
            // infer_pool_bwd_output_shape
            case dnnl::graph::op::kind::AvgPoolBackward:
                out0 = aop.out_lts_[0].id_;
                shapes[out0] = aop.attrs_["src_shape"].s64_vector_;
                if (shapes[out0].size() < 2) {
                    err = "attribute \'src_shape\' rank "
                            + std::to_string(shapes[out0].size())
                            + " is less than 2";
                    break;
                }
                split_ncx(data_format, shapes[out0], n, c, spatial_dims);
                strides = aop.attrs_["strides"].s64_vector_;
                kernel = aop.attrs_["kernel"].s64_vector_;
                err = calculate_paddings(pads_begin, pads_end, aop,
                        spatial_dims, strides, kernel, false);
                if (!err.empty()) break;
                aop.attrs_["pads_begin"].s64_vector_ = pads_begin;
                aop.attrs_["pads_end"].s64_vector_ = pads_end;
                break;
            // infer_bn_fwd_train_output_shape
            case dnnl::graph::op::kind::BatchNormForwardTraining:
            // infer_bn_bwd_output_shape
            case dnnl::graph::op::kind::BatchNormTrainingBackward:
                in0 = aop.in_lts_[0].id_;
                out0 = aop.out_lts_[0].id_;
                shapes[out0] = shapes[in0];
                if (shapes[in0].size() < 2) {
                    err = rank_reason(shapes[in0].size(), 2);
                    break;
                }
                split_ncx(data_format, shapes[in0], n, c, spatial_dims);
                for (size_t i = 1; i < aop.out_lts_.size(); i++) {
                    shapes[aop.out_lts_[i].id_] = {c};
                }
                break;
            // infer_bias_bwd_output_shape
            case dnnl::graph::op::kind::BiasAddBackward:
                in0 = aop.in_lts_[0].id_;
                out0 = aop.out_lts_[0].id_;
                if (shapes[in0].size() < 2) {
                    err = rank_reason(shapes[in0].size(), 2);
                    break;
                }
                split_ncx(data_format, shapes[in0], n, c, spatial_dims);
                shapes[out0] = {c};
                break;
            // infer_concat_output_shape
            case dnnl::graph::op::kind::Concat:
                in0 = aop.in_lts_[0].id_;
                out0 = aop.out_lts_[0].id_;
                concat_dim = 0;
                axis = aop.attrs_["axis"].s64_value_;
                err = normalize_axis(axis, shapes[in0].size());
                for (size_t i = 0; i < aop.in_lts_.size() && err.empty(); i++) {
                    const auto &in_dims = shapes[aop.in_lts_[i].id_];
                    if (in_dims.size() <= static_cast<size_t>(axis)
                            || is_unknown(concat_dim)
                            || is_unknown(in_dims[axis]))
                        concat_dim = DNNL_GRAPH_UNKNOWN_DIM;
                    else
                        concat_dim += in_dims[axis];
                }
                if (!err.empty()) break;

                shapes[out0] = shapes[in0];
                shapes[out0][axis] = concat_dim;
                break;
            // infer_convtranspose_bwd_data_output_shape
            case dnnl::graph::op::kind::ConvTransposeBackwardData:
                dst_c_idx = 1;
            // infer_conv_output_shape
            case dnnl::graph::op::kind::Convolution:
                err = conv_prologue(shapes[aop.in_lts_[0].id_],
                        shapes[aop.in_lts_[1].id_], false);
                if (err.empty())
                    err = attr_size_reason(
                            "dilations", dilations, spatial_dims.size());
                if (!err.empty()) break;

                dst_spatial_dims.clear();
                for (size_t i = 0; i < spatial_dims.size(); i++) {
                    if (has_unknown({spatial_dims[i], kernel[i]})) {
                        dst_spatial_dims.push_back(DNNL_GRAPH_UNKNOWN_DIM);
                        continue;
                    }
                    auto padded = spatial_dims[i] + pads_begin[i] + pads_end[i];
                    auto dilated = dilations[i] * (kernel[i] - 1) + 1;
                    dst_spatial_dims.push_back(
                            (padded - dilated) / strides[i] + 1);
                }
                merge_ncx(data_format, shapes[aop.out_lts_[0].id_], n,
                        wei_oc_ic[dst_c_idx], dst_spatial_dims);
                break;
            // infer_conv_bwd_data_output_shape
            case dnnl::graph::op::kind::ConvolutionBackwardData:
                if (aop.attrs_.find("dst_shape") != aop.attrs_.end()) {
                    shapes[aop.out_lts_[0].id_]
                            = aop.attrs_["dst_shape"].s64_vector_;
                }
                err = conv_prologue(shapes[aop.in_lts_[0].id_],
                        shapes[aop.in_lts_[1].id_], false);
                break;
            // infer_convtranspose_output_shape
            case dnnl::graph::op::kind::ConvTranspose:
                err = conv_prologue(shapes[aop.in_lts_[0].id_],
                        shapes[aop.in_lts_[1].id_], true);
                if (err.empty())
                    err = attr_size_reason(
                            "dilations", dilations, spatial_dims.size());
                if (!err.empty()) break;

                if (aop.attrs_.find("output_padding") != aop.attrs_.end()) {
                    output_padding = aop.attrs_["output_padding"].s64_vector_;
                } else {
                    output_padding.clear();
                    for (size_t i = 0; i < spatial_dims.size(); i++) {
                        output_padding.push_back(0);
                    }
                }
                err = attr_size_reason(
                        "output_padding", output_padding, spatial_dims.size());
                if (!err.empty()) break;

                dst_spatial_dims.clear();
                for (size_t i = 0; i < spatial_dims.size(); i++) {
                    if (has_unknown({spatial_dims[i], kernel[i]})) {
                        dst_spatial_dims.push_back(DNNL_GRAPH_UNKNOWN_DIM);
                        continue;
                    }
                    auto padded
                            = output_padding[i] - pads_begin[i] - pads_end[i];
                    auto dilated = dilations[i] * (kernel[i] - 1) + 1;
                    dst_spatial_dims.push_back(
                            strides[i] * (spatial_dims[i] - 1) + dilated
                            + padded);
                }
                merge_ncx(data_format, shapes[aop.out_lts_[0].id_], n,
                        is_unknown(wei_oc_ic[dst_c_idx])
                                ? DNNL_GRAPH_UNKNOWN_DIM
                                : wei_oc_ic[dst_c_idx] * groups,
                        dst_spatial_dims);
                break;
            // infer_conv_bwd_weights_output_shape
            case dnnl::graph::op::kind::ConvolutionBackwardWeights:
            // infer_convtranspose_bwd_weights_output_shape
            case dnnl::graph::op::kind::ConvTransposeBackwardWeights:
                if (aop.attrs_.find("weights_shape") != aop.attrs_.end()) {
                    shapes[aop.out_lts_[0].id_]
                            = aop.attrs_["weights_shape"].s64_vector_;
                }
                err = conv_prologue(shapes[aop.in_lts_[0].id_],
                        shapes[aop.out_lts_[0].id_], false);
                break;
            // infer_interpolate_output_shape
            case dnnl::graph::op::kind::Interpolate:
                in0 = aop.in_lts_[0].id_;
                out0 = aop.out_lts_[0].id_;
                if (aop.attrs_.find("data_format") != aop.attrs_.end()
                        && aop.attrs_["data_format"].str_value_ == "NCX") {
                    data_format = "NCX";
                } else {
                    data_format = "NXC";
                }
                if (shapes[in0].size() < 2) {
                    err = rank_reason(shapes[in0].size(), 2);
                    break;
                }
                split_ncx(data_format, shapes[in0], n, c, spatial_dims);
                if (aop.attrs_.find("scales") != aop.attrs_.end()) {
                    const auto &scales = aop.attrs_["scales"].f32_vector_;
                    if (scales.size() < spatial_dims.size()) {
                        err = "attribute \'scales\' has "
                                + std::to_string(scales.size())
                                + " values, expected "
                                + std::to_string(spatial_dims.size());
                        break;
                    }
                    for (size_t i = 0; i < spatial_dims.size(); i++) {
                        if (is_unknown(spatial_dims[i])) continue;
                        spatial_dims[i] = spatial_dims[i] * scales[i];
                    }
                } else if (aop.attrs_.find("sizes") != aop.attrs_.end()) {
                    const auto &sizes = aop.attrs_["sizes"].s64_vector_;
                    err = attr_size_reason("sizes", sizes, spatial_dims.size());
                    if (!err.empty()) break;
                    for (size_t i = 0; i < spatial_dims.size(); i++) {
                        spatial_dims[i] = sizes[i];
                    }
                }
                merge_ncx(data_format, shapes[out0], n, c, spatial_dims);
                break;
            // infer_norm_output_shape
            case dnnl::graph::op::kind::GroupNorm:
                // infer shape for dst.
                in0 = aop.in_lts_[0].id_;
                out0 = aop.out_lts_[0].id_;
                shapes[out0] = shapes[in0];
                // attr `keep_stats` is optional, default is `true`
                if (aop.attrs_.find("keep_stats") == aop.attrs_.end()
                        || aop.attrs_["keep_stats"].bool_value_) {
                    // `true` means it has 3 output: dst, mean and var.
                    //  need to infer shape for mean and var
                    if (aop.out_lts_.size() == 3) {
                        int64_t groups = 0;
                        if (aop.attrs_.find("groups") == aop.attrs_.end()) {
                            fprintf(stderr,
                                    "graph: groups is required for "
                                    "GroupNorm!\n");
                            SAFE(FAIL, WARN);
                        } else {
                            groups = aop.attrs_["groups"].s64_value_;
                        }
                        size_t out1 = aop.out_lts_[1].id_;
                        size_t out2 = aop.out_lts_[2].id_;
                        shapes[out1].clear();
                        shapes[out2].clear();
                        if (shapes[in0].empty()) {
                            err = rank_reason(0, 1);
                            break;
                        }
                        // mean/var shape is N,C
                        std::vector<int64_t> mv_shape
                                = {shapes[in0][0], groups};
                        shapes[out1] = mv_shape;
                        shapes[out2] = mv_shape;
                    } else {
                        fprintf(stderr,
                                "graph: GroupNorm output number "
                                "mismatch!\n");
                        SAFE(FAIL, WARN);
                    }
                }
                break;
            // infer_norm_output_shape
            case dnnl::graph::op::kind::LayerNorm:
                in0 = aop.in_lts_[0].id_;
                out0 = aop.out_lts_[0].id_;
                shapes[out0] = shapes[in0];
                if (aop.attrs_.find("keep_stats") == aop.attrs_.end()
                        || aop.attrs_["keep_stats"].bool_value_) {
                    int64_t axis = -1;
                    if (aop.attrs_.find("begin_norm_axis")
                            != aop.attrs_.end()) {
                        axis = aop.attrs_["begin_norm_axis"].s64_value_;
                    }
                    err = normalize_axis(axis, shapes[in0].size());
                    if (!err.empty()) break;
                    if (aop.out_lts_.size() == 3) {
                        size_t out1 = aop.out_lts_[1].id_,
                               out2 = aop.out_lts_[2].id_;
                        shapes[out1].clear();
                        shapes[out2].clear();
                        for (int64_t i = 0; i < axis; i++) {
                            shapes[out1].push_back(shapes[in0][i]);
                            shapes[out2].push_back(shapes[in0][i]);
                        }
                    } else {
                        fprintf(stderr,
                                "graph: LayerNorm output number "
                                "mismatch!\n");
                        SAFE(FAIL, WARN);
                    }
                }
                break;
            // infer_norm_bwd_out_shape
            case dnnl::graph::op::kind::LayerNormBackward:
                in0 = aop.in_lts_[0].id_;
                out0 = aop.out_lts_[0].id_;
                shapes[out0] = shapes[in0];
                if (aop.attrs_.find("use_affine") == aop.attrs_.end()
                        || aop.attrs_["use_affine"].bool_value_) {
                    shapes[aop.out_lts_[1].id_] = shapes[aop.in_lts_[4].id_];
                    shapes[aop.out_lts_[2].id_] = shapes[aop.in_lts_[5].id_];
                }
                break;
            // infer_matmul_output_shape
            case dnnl::graph::op::kind::MatMul:
                a_dims = shapes[aop.in_lts_[0].id_];
                b_dims = shapes[aop.in_lts_[1].id_];
                out0 = aop.out_lts_[0].id_;
                if (a_dims.size() > 1
                        && aop.attrs_.find("transpose_a") != aop.attrs_.end()
                        && aop.attrs_["transpose_a"].bool_value_) {
                    auto tmp = a_dims[a_dims.size() - 1];
                    a_dims[a_dims.size() - 1] = a_dims[a_dims.size() - 2];
                    a_dims[a_dims.size() - 2] = tmp;
                }
                if (b_dims.size() > 1
                        && aop.attrs_.find("transpose_b") != aop.attrs_.end()
                        && aop.attrs_["transpose_b"].bool_value_) {
                    auto tmp = b_dims[b_dims.size() - 1];
                    b_dims[b_dims.size() - 1] = b_dims[b_dims.size() - 2];
                    b_dims[b_dims.size() - 2] = tmp;
                }
                if (a_dims.empty() || b_dims.empty()) {
                    err = rank_reason(
                            std::min(a_dims.size(), b_dims.size()), 1);
                    break;
                }
                // A reduction dimension mismatch doesn't affect the output
                // shape and is left for the library to report.
                if (a_dims.size() == 1 && b_dims.size() == 1) {
                    shapes[out0] = {};
                } else if (a_dims.size() == 1) {
                    b_dims.erase(b_dims.end() - 2);
                    shapes[out0] = b_dims;
                } else if (b_dims.size() == 1) {
                    a_dims.pop_back();
                    shapes[out0] = a_dims;
                } else {
                    const int64_t M = a_dims[a_dims.size() - 2];
                    const int64_t N = b_dims[b_dims.size() - 1];
                    dims_t a_batch(a_dims.begin(), a_dims.end() - 2);
                    dims_t b_batch(b_dims.begin(), b_dims.end() - 2);
                    broadcast(a_batch, b_batch, shapes[out0]);
                    shapes[out0].push_back(M);
                    shapes[out0].push_back(N);
                }
                break;
            // infer_prelu_bwd_output_shape
            case dnnl::graph::op::kind::PReLUBackward:
                shapes[aop.out_lts_[0].id_] = shapes[aop.in_lts_[0].id_];
                shapes[aop.out_lts_[1].id_] = shapes[aop.in_lts_[1].id_];
                break;
            // infer_reduce_output_shape
            case dnnl::graph::op::kind::ReduceL1:
            case dnnl::graph::op::kind::ReduceL2:
            case dnnl::graph::op::kind::ReduceMax:
            case dnnl::graph::op::kind::ReduceMean:
            case dnnl::graph::op::kind::ReduceMin:
            case dnnl::graph::op::kind::ReduceProd:
            case dnnl::graph::op::kind::ReduceSum:
                in0 = aop.in_lts_[0].id_;
                out0 = aop.out_lts_[0].id_;

                if (aop.attrs_.find("axes") != aop.attrs_.end()) {
                    const auto &in_dims = shapes[in0];
                    auto axes = aop.attrs_["axes"].s64_vector_;
                    auto keep_dims = false;
                    if (aop.attrs_.find("keep_dims") != aop.attrs_.end()) {
                        keep_dims = aop.attrs_["keep_dims"].bool_value_;
                    }
                    std::vector<bool> reduced(in_dims.size(), false);
                    for (auto a : axes) {
                        err = normalize_axis(a, in_dims.size());
                        if (!err.empty()) break;
                        reduced[a] = true;
                    }
                    if (!err.empty()) break;
                    dims_t out_dims;
                    for (size_t i = 0; i < in_dims.size(); i++) {
                        if (!reduced[i])
                            out_dims.push_back(in_dims[i]);
                        else if (keep_dims)
                            out_dims.push_back(1);
                    }
                    shapes[out0] = out_dims;
                }
                break;
            // infer_select_output_shape
            case dnnl::graph::op::kind::Select:
                in0 = aop.in_lts_[0].id_;
                out0 = aop.out_lts_[0].id_;
                if (auto_broadcast == "none") {
                    shapes[out0] = shapes[in0];
                    if (shapes[aop.in_lts_[1].id_] != shapes[out0]
                            || shapes[aop.in_lts_[2].id_] != shapes[out0])
                        std::fill(shapes[out0].begin(), shapes[out0].end(),
                                DNNL_GRAPH_UNKNOWN_DIM);
                } else {
                    broadcast(shapes[aop.in_lts_[1].id_],
                            shapes[aop.in_lts_[2].id_], shapes[out0]);
                    // `cond` is one-way broadcast to the output.
                    one_way_broadcast(shapes[in0], shapes[out0]);
                }
                break;
            // infer_static_reshape_output_shape
            case dnnl::graph::op::kind::StaticReshape:
                in0 = aop.in_lts_[0].id_;
                out0 = aop.out_lts_[0].id_;
                dst_dims = aop.attrs_["shape"].s64_vector_;
                special_zero = aop.attrs_["special_zero"].bool_value_;
                axis = -1;
                for (size_t i = 0; i < dst_dims.size(); i++) {
                    if (dst_dims[i] == 0 && special_zero) {
                        if (i >= shapes[in0].size()) {
                            err = "attribute \'shape\' copies dimension "
                                    + std::to_string(i)
                                    + " that is out of range for rank "
                                    + std::to_string(shapes[in0].size());
                            break;
                        }
                        dst_dims[i] = shapes[in0][i];
                    } else if (dst_dims[i] == -1) {
                        axis = i;
                    }
                }
                if (!err.empty()) break;
                if (axis != -1) {
                    in_size = out_size = 1;
                    bool is_known = true;
                    for (size_t i = 0; i < shapes[in0].size(); i++) {
                        is_known = is_known && !is_unknown(shapes[in0][i]);
                        in_size *= shapes[in0][i];
                    }
                    for (size_t i = 0; i < dst_dims.size(); i++) {
                        if (static_cast<int64_t>(i) == axis) continue;
                        is_known = is_known && !is_unknown(dst_dims[i]);
                        out_size *= dst_dims[i];
                    }
                    // A volume mismatch is left for the library to report.
                    if (is_known && out_size != 0 && in_size % out_size == 0)
                        dst_dims[axis] = in_size / out_size;
                }
                shapes[out0] = dst_dims;
                break;
            // infer_static_transpose_output_shape
            case dnnl::graph::op::kind::StaticTranspose:
                in0 = aop.in_lts_[0].id_;
                out0 = aop.out_lts_[0].id_;
                shapes[out0].clear();
                order = aop.attrs_["order"].s64_vector_;
                if (order.empty()) {
                    for (size_t i = 0; i < shapes[in0].size(); i++) {
                        shapes[out0].push_back(
                                shapes[in0][shapes[in0].size() - i - 1]);
                    }
                } else {
                    if (order.size() != shapes[in0].size()) {
                        err = "attribute \'order\' has "
                                + std::to_string(order.size())
                                + " values, expected "
                                + std::to_string(shapes[in0].size());
                        break;
                    }
                    for (auto a : order) {
                        err = normalize_axis(a, shapes[in0].size());
                        if (!err.empty()) break;
                        shapes[out0].push_back(shapes[in0][a]);
                    }
                }
                break;
            // infer_softmax_output_shape
            case dnnl::graph::op::kind::SoftMax:
                in0 = aop.in_lts_[0].id_;
                out0 = aop.out_lts_[0].id_;
                shapes[out0] = shapes[in0];
                if (aop.out_lts_.size() > 1) {
                    // infer softmax stats shape
                    size_t out1 = aop.out_lts_[1].id_;
                    // the axis attribute is optional, default is 1
                    int64_t axis = 1;
                    if (aop.attrs_.find("axis") != aop.attrs_.end()) {
                        axis = aop.attrs_["axis"].s64_value_;
                    }
                    err = normalize_axis(axis, shapes[out0].size());
                    if (!err.empty()) break;
                    logical_tensor::dims out1_dims = shapes[out0];
                    out1_dims[axis] = 1;
                    shapes[out1] = out1_dims;
                }

                break;
            // infer_unsupported_output_shape
            case dnnl::graph::op::kind::Wildcard:
            // no output, do nothing
            case dnnl::graph::op::kind::End:
            case dnnl::graph::op::kind::LastSymbol: break;
        }

        if (!err.empty()) {
            print_infer_error(aop, shapes, dgraph.get_input_ports(), err);
            SAFE(FAIL, WARN);
        }

        // update the shape and strides for input tensors.
        const auto &input_ports = dgraph.get_input_ports();
        for (auto &lt : aop.in_lts_) {
            if (std::find(input_ports.begin(), input_ports.end(), lt.id_)
                    == input_ports.end()) {
                // for graph input ports, no action is needed, as they have
                // been handled during the input shape rewrite stage. And for
                // other intermediate tensors, set the input shape and strides
                // based on the inference of parents ops.
                if (dgraph.lt_2_mtag_[lt.id_] == "not_available") {
                    BENCHDNN_PRINT(0, "%s\n",
                            "Error: intermediate tensors do not support "
                            "non-contiguous format");
                    SAFE(FAIL, WARN);
                }
                lt.shape_ = shapes[lt.id_];
                lt.stride_ = memory_tag2strides(
                        lt.shape_, dgraph.lt_2_mtag_[lt.id_]);
            }
        }

        // update the shape and strides for output tensors.
        update_output_info(aop, dgraph, change_stride);
    }
    return OK;
}

/// @brief Get a new shape and new strides from CML. Re-written shapes and strides
/// must pass compatibility check.
/// @param in_shape String input from CML.
/// @param shape Parsed updated shape.
/// @param stride Parsed updated strides.
/// @param msg Error message info when function returns `false` value.
/// @return `true` if an inport info is valid and `false` otherwise. A message `msg`
/// describes an error occurred.
bool flex_rewrite_t::get_inport_shape_stride(const std::string &in_shape,
        std::string &shape, std::string &stride, std::string &mtag,
        std::string &msg) {
    assert(shape.empty() && stride.empty() && mtag.empty());
    if (in_shape == "0" || in_shape == "scalar") {
        shape = in_shape;
        return true;
    }
    // valid stride: "acdb"
    const auto all_letters = [](const std::string &ss) -> bool {
        return std::all_of(ss.cbegin(), ss.cend(), [](int c) {
            assert(c < UINT8_MAX);
            return std::isalpha(c);
        });
    };
    // valid shape: "2x32x4x4"
    const auto all_digit_cross = [](const std::string &ss) -> bool {
        return std::all_of(ss.cbegin(), ss.cend(), [](int c) {
            assert(c < UINT8_MAX);
            return std::isdigit(c) || c == 'x';
        });
    };

    size_t in_length = in_shape.size();
    size_t delimiter_pos = in_shape.find('*');
    const static std::string err_msg
            = "A shape is expected in the form of `NUMxNUMxNUM...` or "
              "`scalar`. A tag must be composed of letters only.";
    if (delimiter_pos != std::string::npos) {
        // strides rewrite is provided
        if (delimiter_pos == in_length - 1) {
            // invalid CML info, e.g. "1x2x3*"
            msg = "A memory tag or strides should be provided after the '*'.";
            return false;
        }
        shape = in_shape.substr(0, delimiter_pos);
        std::string mtag_or_stride
                = in_shape.substr(delimiter_pos + 1, in_length);

        // if new shape does not contain numbers and `x` only
        if (delimiter_pos != 0 && !all_digit_cross(shape)) return false;

        if (all_letters(mtag_or_stride))
            // if only memory tag is provied, such as --in-shapes=0:*abdc.
            mtag = mtag_or_stride;
        else if (all_digit_cross(mtag_or_stride))
            // if only strides are provied, such as --in-shapse=0:*1x16x4
            stride = mtag_or_stride;
        else
            return false;
        return true;
    } else if (all_letters(in_shape)) {
        // if a new memory tag is provided without a delimiter
        msg = "A memory tag or strides should be provided after the '*'.";
        return false;
    } else if (all_digit_cross(in_shape)) {
        // if only a new shape is provided, such as --in-shapes=0:1x8x4
        shape = in_shape;
        return true;
    } else {
        // a valid input info is rather strict, return false if the input info
        // is none of the above
        msg = err_msg;
        return false;
    }

    return true;
}

int flex_rewrite_t::inports_shape_rewrite(
        deserialized_graph_t &dgraph, bool &change_stride) {
    // reminder mb rewrite status
    if (mb_ != 0 && dgraph.graph_inputs_with_mb_.empty()) {
        BENCHDNN_PRINT(0,
                "Error: flex_rewrite_t: can't rewrite mb value with \'%ld\'.\n",
                (long)mb_);
        return FAIL;
    }

    const auto set_default_deserialized_lt_t = [](deserialized_lt_t &lt) {
        auto ndims = lt.shape_.size();
        logical_tensor::dims infer_dim(ndims, -1);
        lt.shape_ = infer_dim;
        lt.stride_ = infer_dim;
    };

    // check stride provided from cml, return false, if one is not a valid tag
    // for example: when stride is "dcba", return true;
    // when stride size is 4, "zcba" & "aabc" are all invalid stride
    const auto is_valid_tag = [](const std::string &stride) -> bool {
        assert(!stride.empty());
        for (size_t i = 0; i < stride.size(); ++i) {
            if (stride.find(char('a' + i)) == std::string::npos) {
                return false;
            }
        }
        return true;
    };

    const auto &input_ports = dgraph.get_input_ports();
    const auto &output_ports = dgraph.get_output_ports();
    for_(auto &aop : dgraph.ops_)
    for (auto &lt : aop.in_lts_) {
        // if 'lt' is not a inport, set default logical tensor info
        if (std::find(input_ports.begin(), input_ports.end(), lt.id_)
                == input_ports.end()) {
            // At the same time check if in_shapes contain non-inport tensors.
            // Output port tensors are allowed (they will be handled later).
            if (in_shapes_.find(lt.id_) != in_shapes_.end()
                    && std::find(
                               output_ports.begin(), output_ports.end(), lt.id_)
                            == output_ports.end()) {
                BENCHDNN_PRINT(0,
                        "Error: \'in-shapes\' option contains a tensor with "
                        "id=\'%zu\' which is not an input or output for a "
                        "given graph.\n",
                        lt.id_);
                SAFE(FAIL, WARN);
            }
            set_default_deserialized_lt_t(lt);
            continue;
        }

        const bool has_mb_rewrite = mb_ != 0
                && std::find(dgraph.graph_inputs_with_mb_.begin(),
                           dgraph.graph_inputs_with_mb_.end(), lt.id_)
                        != dgraph.graph_inputs_with_mb_.end();
        if (in_shapes_.find(lt.id_) != in_shapes_.end()
                && in_shapes_[lt.id_] != "default") {

            std::string new_shape, new_mtag, new_stride, message;
            bool result = get_inport_shape_stride(in_shapes_[lt.id_], new_shape,
                    new_stride, new_mtag, message);
            if (!result) {
                BENCHDNN_PRINT(0,
                        "Error: `--in-shapes` is not valid. Reason: %s\n",
                        message.c_str());
                SAFE(FAIL, WARN);
            }

            // Rewrite logic covers the following scenarios:
            // shape, stride: ["scalar", ""]
            // shape, stride: ["1x32x4", ""] including ["0", ""]
            // shape, stride: ["1x32x4", "abc"]
            // shape, stride: ["", "abc"]
            // shape,  stride:   ["1x32x4", "256x128x1"]
            // shape,  stride:   ["", "256x128x1"]
            // and checks has been done accordingliy
            size_t ndims = lt.shape_.size(); // the original rank from JSON
            // shape "scalar" means this logical tensor is rank 0 with shape: []
            const bool zero_rank = new_shape == "scalar";
            // if the current logical tensor is rewritten to rank-0
            if (zero_rank) {
                lt.shape_ = dims_t {};
                lt.stride_ = dims_t {};
                dgraph.graph_tensors_[lt.id_] = dims_t {};
                dgraph.lt_2_mtag_[lt.id_] = "";
                continue;
            }
            if (!new_shape.empty()) {
                auto new_shape_dims = string_to_shape(new_shape);
                if (has_mb_rewrite) { new_shape_dims[0] = mb_; }

                // if only rewrite the shape, use dense format
                if (new_mtag.empty() && new_stride.empty()) {
                    change_stride = true;
                    // use default stride
                    dgraph.lt_2_mtag_[lt.id_]
                            = get_default_tag(new_shape_dims.size());
                }

                // update new value to dgraph
                lt.shape_ = new_shape_dims;
                ndims = new_shape_dims.size();
                dgraph.graph_tensors_[lt.id_] = new_shape_dims;
            }

            if (!new_mtag.empty()) {
                if (new_mtag.size() != ndims) {
                    BENCHDNN_PRINT(0,
                            "Error: the tag provided is not valid: `%s`, the "
                            "tag size must be `%d`.\n",
                            new_mtag.c_str(), static_cast<int>(ndims));
                    SAFE(FAIL, WARN);
                }
                if (!is_valid_tag(new_mtag)) {
                    BENCHDNN_PRINT(0,
                            "Error: the tag provided is not valid: `%s`: "
                            "unexpected letters encountered.\n",
                            new_mtag.c_str());
                    SAFE(FAIL, WARN);
                }
                if (dgraph.lt_2_mtag_[lt.id_] != new_mtag) {
                    change_stride = true;
                    dgraph.lt_2_mtag_[lt.id_] = new_mtag;
                }
                lt.stride_ = memory_tag2strides(
                        lt.shape_, dgraph.lt_2_mtag_[lt.id_]);

            } else if (!new_stride.empty()) {
                auto new_stride_dims = string_to_shape(new_stride);
                if (new_stride_dims.size() != ndims) {
                    BENCHDNN_PRINT(0,
                            "Error: the strides provided is not valid: `%s`, "
                            "the "
                            "strides size must be `%d`.\n",
                            new_stride.c_str(), static_cast<int>(ndims));
                    SAFE(FAIL, WARN);
                }

                change_stride = true;
                std::string tmp_mtag
                        = strides2memory_tag(lt.shape_, new_stride_dims, false);
                if (!is_contiguous_memory(
                            new_stride_dims, lt.shape_, tmp_mtag)) {
                    dgraph.lt_2_mtag_[lt.id_] = "not_available";
                }
                lt.stride_ = new_stride_dims;
            } else {
                lt.stride_ = memory_tag2strides(
                        lt.shape_, dgraph.lt_2_mtag_[lt.id_]);
            }

        } else if (has_mb_rewrite) {
            // if no shape and strides rewriting is provided, respect the
            // information from the JSON file.
            lt.shape_[0] = mb_;
            dgraph.graph_tensors_[lt.id_] = lt.shape_;
        }
    }

    for_(auto &aop : dgraph.ops_)
    for (auto &lt : aop.out_lts_) {
        set_default_deserialized_lt_t(lt);
    }
    return OK;
}

int flex_rewrite_t::outports_shape_rewrite(deserialized_graph_t &dgraph) {
    const auto &output_ports = dgraph.get_output_ports();

    // check stride provided from cml, return false, if one is not a valid tag
    const auto is_valid_tag = [](const std::string &stride) -> bool {
        assert(!stride.empty());
        for (size_t i = 0; i < stride.size(); ++i) {
            if (stride.find(char('a' + i)) == std::string::npos) {
                return false;
            }
        }
        return true;
    };

    for_(auto &aop : dgraph.ops_)
    for (auto &lt : aop.out_lts_) {
        if (std::find(output_ports.begin(), output_ports.end(), lt.id_)
                == output_ports.end())
            continue;
        if (in_shapes_.find(lt.id_) == in_shapes_.end()
                || in_shapes_[lt.id_] == "default")
            continue;

        std::string new_shape, new_mtag, new_stride, message;
        bool result = get_inport_shape_stride(
                in_shapes_[lt.id_], new_shape, new_stride, new_mtag, message);
        if (!result) {
            BENCHDNN_PRINT(0,
                    "Error: `--in-shapes` is not valid for output tensor "
                    "id=\'%zu\'. Reason: %s\n",
                    lt.id_, message.c_str());
            SAFE(FAIL, WARN);
        }

        size_t ndims = lt.shape_.size();

        // Handle rank-0 scalar output.
        if (new_shape == "scalar") {
            lt.shape_ = dims_t {};
            lt.stride_ = dims_t {};
            dgraph.graph_tensors_[lt.id_] = dims_t {};
            dgraph.lt_2_mtag_[lt.id_] = "";
            continue;
        }

        if (!new_shape.empty()) {
            auto new_shape_dims = string_to_shape(new_shape);
            lt.shape_ = new_shape_dims;
            ndims = new_shape_dims.size();
            dgraph.graph_tensors_[lt.id_] = new_shape_dims;

            // if only shape is provided, use dense format
            if (new_mtag.empty() && new_stride.empty()) {
                dgraph.lt_2_mtag_[lt.id_]
                        = get_default_tag(new_shape_dims.size());
            }
        }

        if (!new_mtag.empty()) {
            if (new_mtag.size() != ndims) {
                BENCHDNN_PRINT(0,
                        "Error: the tag provided for output tensor "
                        "id=\'%zu\' is not valid: `%s`, the tag size must "
                        "be `%d`.\n",
                        lt.id_, new_mtag.c_str(), static_cast<int>(ndims));
                SAFE(FAIL, WARN);
            }
            if (!is_valid_tag(new_mtag)) {
                BENCHDNN_PRINT(0,
                        "Error: the tag provided for output tensor "
                        "id=\'%zu\' is not valid: `%s`: unexpected letters "
                        "encountered.\n",
                        lt.id_, new_mtag.c_str());
                SAFE(FAIL, WARN);
            }
            dgraph.lt_2_mtag_[lt.id_] = new_mtag;
            lt.stride_ = memory_tag2strides(lt.shape_, new_mtag);
        } else if (!new_stride.empty()) {
            auto new_stride_dims = string_to_shape(new_stride);
            if (new_stride_dims.size() != ndims) {
                BENCHDNN_PRINT(0,
                        "Error: the strides provided for output tensor "
                        "id=\'%zu\' is not valid: `%s`, the strides size "
                        "must be `%d`.\n",
                        lt.id_, new_stride.c_str(), static_cast<int>(ndims));
                SAFE(FAIL, WARN);
            }
            std::string tmp_mtag
                    = strides2memory_tag(lt.shape_, new_stride_dims, false);
            if (!is_contiguous_memory(new_stride_dims, lt.shape_, tmp_mtag)) {
                dgraph.lt_2_mtag_[lt.id_] = "not_available";
            } else {
                dgraph.lt_2_mtag_[lt.id_] = tmp_mtag;
            }
            lt.stride_ = new_stride_dims;
        } else {
            lt.stride_
                    = memory_tag2strides(lt.shape_, dgraph.lt_2_mtag_[lt.id_]);
        }
    }
    return OK;
}

int flex_rewrite_t::op_attrs_rewrite(deserialized_graph_t &dgraph) {
    std::vector<size_t> op_ids_;
    op_ids_.reserve(dgraph.ops_.size());
    for (const auto &aop : dgraph.ops_) {
        op_ids_.emplace_back(aop.id_);
    }

    for (const auto &temp_attrs : op_attrs_) {
        auto iter = std::find(op_ids_.begin(), op_ids_.end(), temp_attrs.first);
        if (iter == op_ids_.end()) {
            BENCHDNN_PRINT(0, "graph: rewrite: no op id %zd in the graph.\n",
                    temp_attrs.first);
            SAFE(FAIL, WARN);
        }
        auto &temp_op = dgraph.ops_[std::distance(op_ids_.begin(), iter)];
        const auto attrs = parse_attrs(temp_attrs.second);
        for (const auto &new_attr : attrs) {
            const auto &attr_name = new_attr.first;
            const auto &new_val = new_attr.second;
            // Clear an attribute if the new value is "undef".
            if (new_val == "undef") {
                temp_op.attrs_.erase(attr_name);
                continue;
            }
            std::string attr_type = "undef";
            // If the `new_attr` is missing from the original JSON (hence not in
            // `temp_op.attrs_`), deduce the attribute value type using
            // `attrstr2type()` and inject the attribute and value to
            // `temp_op.attrs_`. This allows users to rewrite op attributes not
            // present in the target JSON file.
            if (temp_op.attrs_.count(attr_name)) {
                attr_type = temp_op.attrs_[attr_name].type_;
            } else {
                attr_type = attrstr2type(attr_name);
                temp_op.attrs_[attr_name].type_ = attr_type;
            }

            if (attr_type == "string") {
                temp_op.attrs_[attr_name].str_value_ = new_val;
            } else if (attr_type == "bool") {
                temp_op.attrs_[attr_name].bool_value_
                        = parser::parsers::str2bool(new_val);
            } else if (attr_type == "s64") {
                temp_op.attrs_[attr_name].s64_value_ = stoll(new_val);
            } else if (attr_type == "s64[]") {
                temp_op.attrs_[attr_name].s64_vector_
                        = string_to_shape(new_val);
            } else if (attr_type == "f32") {
                temp_op.attrs_[attr_name].f32_value_ = atof(new_val.c_str());
            } else if (attr_type == "f32[]") {
                temp_op.attrs_[attr_name].f32_vector_
                        = string_to_f32_vec(new_val);
            } else {
                BENCHDNN_PRINT(0,
                        "graph: rewrite: unsupported attribute type `%s` for "
                        "attr `%s` in op %zd.\n",
                        attr_type.c_str(), attr_name.c_str(), temp_attrs.first);
                SAFE(FAIL, WARN);
            }
        }
    }

    return OK;
}

int flex_rewrite_t::quantized_graph_rewrite(deserialized_graph_t &dgraph) {
    for (auto &aop : dgraph.ops_) {
        if (aop.kind_ != "Dequantize" && aop.kind_ != "Quantize") continue;

        auto &attr = aop.attrs_;
        const auto is_int8 = is_int8_quantization(aop);
        if (attr.find("scales") == attr.end()
                || attr.find("qtype") == attr.end()
                || attr["qtype"].str_value_ != "per_channel")
            continue;
        if (is_int8 && attr.find("zps") == attr.end()) continue;

        const auto &pre_scales = attr["scales"].f32_vector_;
        const auto pre_scales_size = pre_scales.size();
        int64_t axis = 1;
        auto ndims = aop.in_lts_.front().shape_.size();
        if (attr.find("axis") != attr.end()) {
            axis = (attr["axis"].s64_value_ + ndims) % ndims;
        }
        const int64_t scales_zp_dim = aop.in_lts_.front().shape_[axis];
        std::vector<float> scales(scales_zp_dim);

        for (int64_t i = 0; i < scales_zp_dim; i++)
            scales[i] = pre_scales[i % pre_scales_size];
        aop.attrs_["scales"].f32_vector_ = scales;

        if (is_int8) {
            auto pre_zps = attr["zps"].s64_vector_;
            std::vector<int64_t> zps;
            for (int64_t i = 0; i < scales_zp_dim; i++) {
                if (static_cast<size_t>(i) < pre_zps.size()) {
                    zps.push_back(pre_zps[i]);
                } else {
                    zps.push_back(0);
                }
            }
            aop.attrs_["zps"].s64_vector_ = zps;
        }
    }

    return OK;
}

int flex_rewrite_t::dt_rewrite(deserialized_graph_t &dgraph) {
    if (dt_ == dnnl_data_type_undef) return OK;

    // We can only do data type rewriting for pure floating-point graph.
    static const std::vector<dnnl_data_type_t> fp_dts {
            dnnl_f32, dnnl_bf16, dnnl_f16};
    if (!std::any_of(fp_dts.begin(), fp_dts.end(),
                [this](const dnnl_data_type_t &dt) { return dt_ == dt; })) {
        BENCHDNN_PRINT(0, "graph: rewrite: `%s` data type is not supported\n",
                dt2str(dt_));
        SAFE(FAIL, WARN);
    }

    static const std::vector<std::string> lowp_ops {
            "TypeCast",
            "Quantize",
            "Dequantize",
            "DynamicQuantize",
            "DynamicDequantize",
    };
    // If the graph contains mix-precision ops, we cannot rewrite the data type
    // trivially.
    for (auto &aop : dgraph.ops_) {
        if (std::any_of(lowp_ops.begin(), lowp_ops.end(),
                    [&aop](const std::string &k) { return aop.kind_ == k; })) {
            BENCHDNN_PRINT(0,
                    "graph: rewrite: the graph contains operation `%s`\n",
                    aop.kind_.c_str());
            SAFE(FAIL, WARN);
        }
    }

    // Normalization ops need additional handling. See the comments of function
    // `dt_rewrite_norm`.
    static const std::vector<std::string> norm_ops {
            "BatchNormForwardTraining",
            "BatchNormInference",
            "BatchNormTrainingBackward",
            "GroupNorm",
            "LayerNorm",
            "LayerNormBackward",
    };

    // rewrite
    std::string str_dt(dt2str(dt_));
    for (auto &aop : dgraph.ops_) {
        if (aop.kind_ == "Select") {
            dt_rewrite_select(aop, str_dt);
        } else if (std::any_of(norm_ops.begin(), norm_ops.end(),
                           [&aop](const std::string &k) {
            return aop.kind_ == k;
        })) {
            dt_rewrite_norm(aop, str_dt);
        } else if (aop.kind_ == "GenIndex") {
            // GenIndex: only rewrite src dtype
            aop.in_lts_[0].data_type_ = str_dt;
        } else if (aop.kind_ == "GreaterEqual") {
            // GreaterEqual: only rewrite src dtype when it's floating-point
            if (std::any_of(fp_dts.begin(), fp_dts.end(),
                        [&aop](const dnnl_data_type_t &fp_dt) {
                return aop.in_lts_[0].data_type_ == dt2str(fp_dt);
            })) {
                aop.in_lts_[0].data_type_ = str_dt;
                aop.in_lts_[1].data_type_ = str_dt;
            }
        } else if (aop.kind_ == "Add" || aop.kind_ == "Subtract") {
            // Add/Sub: only rewrite dtype when it's floating-point
            if (std::any_of(fp_dts.begin(), fp_dts.end(),
                        [&aop](const dnnl_data_type_t &fp_dt) {
                return aop.in_lts_[0].data_type_ == dt2str(fp_dt);
            })) {
                aop.in_lts_[0].data_type_ = str_dt;
                aop.in_lts_[1].data_type_ = str_dt;
                aop.out_lts_[0].data_type_ = str_dt;
            }

        } else {
            for (auto &lt : aop.in_lts_) {
                lt.data_type_ = str_dt;
            }

            for (auto &lt : aop.out_lts_) {
                lt.data_type_ = str_dt;
            }
        }
    }

    return OK;
}

int flex_rewrite_t::op_kind_rewrite(deserialized_graph_t &dgraph) {
    if (op_kind_map_.size() == 1 && op_kind_map_.begin()->second == "default")
        return OK;

    for (const auto &v : op_kind_map_) {
        // find the op with the matched ID in dgraph.ops_
        auto it = std::find_if(dgraph.ops_.begin(), dgraph.ops_.end(),
                [&v](const deserialized_op_t &aop) {
            return aop.id_ == v.first;
        });
        if (it == dgraph.ops_.end()) {
            BENCHDNN_PRINT(0,
                    "graph: rewrite: operation with ID `%zd` is not found in "
                    "the graph\n",
                    v.first);
            SAFE(FAIL, WARN);
        }

        // Handle op removal when target kind is "undef".
        if (v.second == "undef") {
            SAFE(remove_op(dgraph, it), WARN);
            continue;
        }

        auto &aop = *it;
        auto op_driver = aop.opkind2driver();

        auto target_kind = opstr2kind(v.second);
        if (target_kind == dnnl::graph::op::kind::LastSymbol) {
            BENCHDNN_PRINT(0,
                    "graph: rewrite: invalid target op kind %s is "
                    "provided\n",
                    v.second.c_str());
            SAFE(FAIL, WARN);
        }

        // rewrite the op kind
        aop.kind_ = v.second;
        // Only support op kind rewrite for binary and eltwise ops.
        auto target_driver = aop.opkind2driver();
        if (target_driver != dnnl_driver_t::binary
                && target_driver != dnnl_driver_t::eltwise) {
            BENCHDNN_PRINT(0,
                    "graph: rewrite: target op kind %s for id `%zd` is not "
                    "supported\n",
                    v.second.c_str(), v.first);
            SAFE(FAIL, WARN);
        }

        // check if the target driver aligns with original driver
        if (op_driver != target_driver) {
            BENCHDNN_PRINT(0,
                    "graph: rewrite: target op kind `%s` does not "
                    "match the op kind `%s` in the graph\n",
                    v.second.c_str(), aop.kind_.c_str());
            SAFE(FAIL, WARN);
        }
    }

    return OK;
}

int flex_rewrite_t::remove_op(deserialized_graph_t &dgraph,
        std::vector<deserialized_op_t>::iterator op_it) {
    auto &aop = *op_it;
    const auto &kind = aop.kind_;

    const bool is_unary_op = is_unary(kind);
    const bool is_binary_op = is_binary(kind);

    if (!is_unary_op && !is_binary_op) {
        BENCHDNN_PRINT(0,
                "graph: rewrite: removal of op with ID `%zd` (kind `%s`) is "
                "not supported. Only unary and binary ops can be removed.\n",
                aop.id_, kind.c_str());
        SAFE(FAIL, WARN);
    }

    if (aop.out_lts_.size() != 1) {
        BENCHDNN_PRINT(0,
                "graph: rewrite: removal of op with ID `%zd` failed. "
                "Op must have exactly one output.\n",
                aop.id_);
        SAFE(FAIL, WARN);
    }

    const size_t out_lt_id = aop.out_lts_[0].id_;
    size_t passthrough_lt_id = SIZE_MAX;

    if (is_unary_op) {
        // Unary op: single input passes through to the output.
        if (aop.in_lts_.size() != 1) {
            BENCHDNN_PRINT(0,
                    "graph: rewrite: removal of unary op with ID `%zd` "
                    "failed. Expected exactly one input.\n",
                    aop.id_);
            SAFE(FAIL, WARN);
        }
        passthrough_lt_id = aop.in_lts_[0].id_;
    } else {
        // Binary op: find which input has a producer in the graph.
        // An input has a producer if its tensor ID is the output of another op.
        size_t producer_count = 0;
        for (const auto &in_lt : aop.in_lts_) {
            bool has_producer = false;
            for (const auto &other_op : dgraph.ops_) {
                if (other_op.id_ == aop.id_) continue;
                for (const auto &other_out : other_op.out_lts_) {
                    if (other_out.id_ == in_lt.id_) {
                        has_producer = true;
                        break;
                    }
                }
                if (has_producer) break;
            }
            if (has_producer) {
                passthrough_lt_id = in_lt.id_;
                producer_count++;
            }
        }
        if (producer_count == 0) {
            BENCHDNN_PRINT(0,
                    "graph: rewrite: removal of binary op with ID `%zd` "
                    "failed. No input has a producer in the graph.\n",
                    aop.id_);
            SAFE(FAIL, WARN);
        }
        if (producer_count > 1) {
            BENCHDNN_PRINT(0,
                    "graph: rewrite: removal of binary op with ID `%zd` "
                    "failed. Both inputs have producers; cannot determine "
                    "which to pass through.\n",
                    aop.id_);
            SAFE(FAIL, WARN);
        }
    }

    const auto passthrough_it
            = std::find_if(aop.in_lts_.begin(), aop.in_lts_.end(),
                    [passthrough_lt_id](const deserialized_lt_t &lt) {
        return lt.id_ == passthrough_lt_id;
    });

    // Rewire: replace all references to the removed op's output tensor with
    // the passthrough input tensor in downstream ops.
    for (auto &other_op : dgraph.ops_) {
        if (other_op.id_ == aop.id_) continue;
        for (auto &in_lt : other_op.in_lts_) {
            if (in_lt.id_ == out_lt_id) { in_lt = *passthrough_it; }
        }
    }

    // Remove the op from the graph.
    dgraph.ops_.erase(op_it);

    return OK;
}

int flex_rewrite_t::tensor_property_rewrite(deserialized_graph_t &dgraph) {
    if (tensor_property_.size() == 1
            && tensor_property_.begin()->second == "default")
        return OK;

    static const std::vector<std::string> valid_properties
            = {"undef", "variable", "constant", "host_scalar"};

    for (const auto &v : tensor_property_) {
        // Validate the property value.
        const auto &prop = v.second;
        if (std::find(valid_properties.begin(), valid_properties.end(), prop)
                == valid_properties.end()) {
            BENCHDNN_PRINT(0,
                    "graph: rewrite: invalid property type `%s` for tensor ID "
                    "`%zd`. Valid values are: undef, variable, constant, "
                    "host_scalar.\n",
                    prop.c_str(), v.first);
            SAFE(FAIL, WARN);
        }

        // Find the tensor with the matched ID and rewrite its property.
        bool found_id = false;
        for (auto &aop : dgraph.ops_) {
            for (auto &lt : aop.in_lts_) {
                if (lt.id_ == v.first) {
                    lt.property_type_ = prop;
                    found_id = true;
                }
            }
            for (auto &lt : aop.out_lts_) {
                if (lt.id_ == v.first) {
                    lt.property_type_ = prop;
                    found_id = true;
                }
            }
        }

        if (!found_id) {
            BENCHDNN_PRINT(0,
                    "graph: rewrite: tensor ID `%zd` is not found in the "
                    "graph\n",
                    v.first);
            SAFE(FAIL, WARN);
        }
    }

    return OK;
}

int flex_rewrite_t::dt_map_rewrite(deserialized_graph_t &dgraph) {
    // check the IDs and data types in dt_map.
    for (const auto &v : dt_map_) {
        if (v.second == dnnl_data_type_undef) return OK;

        bool found_id = false;
        for (auto &aop : dgraph.ops_) {
            for (auto &lt : aop.in_lts_) {
                if (lt.id_ == v.first) found_id = true;
            }

            for (auto &lt : aop.out_lts_) {
                if (lt.id_ == v.first) found_id = true;
            }
        }

        if (!found_id) {
            BENCHDNN_PRINT(0,
                    "graph: rewrite: ID `%zd` is not found in the graph\n",
                    v.first);
            SAFE(FAIL, WARN);
        }
    }

    // rewrite
    for (const auto &v : dt_map_) {
        const std::string str_dt(dt2str(v.second));
        for (auto &aop : dgraph.ops_) {
            for (auto &lt : aop.in_lts_) {
                if (lt.id_ == v.first) lt.data_type_ = str_dt;
            }

            for (auto &lt : aop.out_lts_) {
                if (lt.id_ == v.first) lt.data_type_ = str_dt;
            }
        }
    }

    return OK;
}

int flex_rewrite_t::graph_attrs_rewrite(deserialized_graph_t &dgraph) {

    // if the fpmath mode is specified by users through cml, replace the fpmath
    // mode from JSON file with the value from cml.
    if (fpmath_mode_.override_json_value_) dgraph.set_fpmath_mode(fpmath_mode_);

    for (auto &aop : dgraph.ops_) {
        // save the graph-level config for ops
        const auto &mode = dgraph.get_fpmath_mode();
        aop.fpmath_mode_ = mode.first;
        aop.fpmath_mode_apply_to_int_ = mode.second;
    }

    return OK;
}

/// @brief Update the output shape & stride & members after infer output shape
/// @param aop The current op of the graph
/// @param dgraph A deserialized graph
/// @param change_stride A boolean value indicating whether the graph input strides
/// have been changed.
int flex_rewrite_t::update_output_info(deserialized_op_t &aop,
        deserialized_graph_t &dgraph, bool change_stride) {
    auto kind = opstr2kind(aop.kind_);
    auto &shapes = dgraph.graph_tensors_;
    // if a input stride is not changed, the output stride should not be changed as well
    if (!change_stride) {
        for (auto &lt : aop.out_lts_) {
            if (dgraph.lt_2_mtag_[lt.id_] == "not_available") {
                BENCHDNN_PRINT(0, "%s\n",
                        "Error: output and intermediate tensors do not support "
                        "non-contiguous format");
                SAFE(FAIL, WARN);
            }
            lt.shape_ = shapes[lt.id_];
            lt.stride_ = memory_tag2strides(
                    shapes[lt.id_], dgraph.lt_2_mtag_[lt.id_]);
        }
        return OK;
    }
    // step1: get dominate stride info
    // get the src stride, normally index 0 input tensor
    const auto &dominate_tag = dgraph.lt_2_mtag_[aop.in_lts_.front().id_];
    const bool is_mtag_available = (dominate_tag != "not_available");
    // step2: determine out stride info
    switch (kind) {
        // category 1: all output lts have the same dim size
        case dnnl::graph::op::kind::Abs:
        case dnnl::graph::op::kind::AbsBackward:
        case dnnl::graph::op::kind::Add:
        case dnnl::graph::op::kind::AvgPool:
        case dnnl::graph::op::kind::AvgPoolBackward:
        case dnnl::graph::op::kind::BatchNormInference:
        case dnnl::graph::op::kind::BiasAdd:
        case dnnl::graph::op::kind::Clamp:
        case dnnl::graph::op::kind::ClampBackward:
        case dnnl::graph::op::kind::Concat:
        case dnnl::graph::op::kind::Convolution:
        case dnnl::graph::op::kind::ConvolutionBackwardData:
        case dnnl::graph::op::kind::ConvolutionBackwardWeights:
        case dnnl::graph::op::kind::ConvTranspose:
        case dnnl::graph::op::kind::ConvTransposeBackwardData:
        case dnnl::graph::op::kind::ConvTransposeBackwardWeights:
        case dnnl::graph::op::kind::Dequantize:
        case dnnl::graph::op::kind::Divide:
        case dnnl::graph::op::kind::Dropout:
        case dnnl::graph::op::kind::DynamicDequantize:
        case dnnl::graph::op::kind::DynamicQuantize:
        case dnnl::graph::op::kind::Elu:
        case dnnl::graph::op::kind::EluBackward:
        case dnnl::graph::op::kind::Exp:
        case dnnl::graph::op::kind::GELU:
        case dnnl::graph::op::kind::GELUBackward:
        case dnnl::graph::op::kind::GenIndex:
        case dnnl::graph::op::kind::GreaterEqual:
        case dnnl::graph::op::kind::GroupNorm:
        case dnnl::graph::op::kind::HardSigmoid:
        case dnnl::graph::op::kind::HardSigmoidBackward:
        case dnnl::graph::op::kind::HardSwish:
        case dnnl::graph::op::kind::HardSwishBackward:
        case dnnl::graph::op::kind::Interpolate:
        case dnnl::graph::op::kind::InterpolateBackward:
        case dnnl::graph::op::kind::LayerNorm:
        case dnnl::graph::op::kind::LeakyReLU:
        case dnnl::graph::op::kind::Log:
        case dnnl::graph::op::kind::LogSoftmax:
        case dnnl::graph::op::kind::LogSoftmaxBackward:
        case dnnl::graph::op::kind::Maximum:
        case dnnl::graph::op::kind::MatMul:
        case dnnl::graph::op::kind::MaxPool:
        case dnnl::graph::op::kind::MaxPoolBackward:
        case dnnl::graph::op::kind::Minimum:
        case dnnl::graph::op::kind::Mish:
        case dnnl::graph::op::kind::MishBackward:
        case dnnl::graph::op::kind::Multiply:
        case dnnl::graph::op::kind::Pow:
        case dnnl::graph::op::kind::PReLU:
        case dnnl::graph::op::kind::PReLUBackward:
        case dnnl::graph::op::kind::Quantize:
        case dnnl::graph::op::kind::Reciprocal:
        case dnnl::graph::op::kind::ReduceL1:
        case dnnl::graph::op::kind::ReduceL2:
        case dnnl::graph::op::kind::ReduceMax:
        case dnnl::graph::op::kind::ReduceMean:
        case dnnl::graph::op::kind::ReduceMin:
        case dnnl::graph::op::kind::ReduceProd:
        case dnnl::graph::op::kind::ReduceSum:
        case dnnl::graph::op::kind::ReLU:
        case dnnl::graph::op::kind::ReLUBackward:
        case dnnl::graph::op::kind::Round:
        case dnnl::graph::op::kind::Select:
        case dnnl::graph::op::kind::Sigmoid:
        case dnnl::graph::op::kind::SigmoidBackward:
        case dnnl::graph::op::kind::SoftMaxBackward:
        case dnnl::graph::op::kind::SoftPlus:
        case dnnl::graph::op::kind::SoftPlusBackward:
        case dnnl::graph::op::kind::Sqrt:
        case dnnl::graph::op::kind::Square:
        case dnnl::graph::op::kind::SqrtBackward:
        case dnnl::graph::op::kind::Subtract:
        case dnnl::graph::op::kind::Tanh:
        case dnnl::graph::op::kind::TanhBackward:
        case dnnl::graph::op::kind::TypeCast: {
            for (auto &lt : aop.out_lts_) {
                // shape has been determined in 'shapes' by infer_out_shape()
                // so update shape in lt here
                lt.shape_ = shapes[lt.id_];
                if (is_mtag_available) {
                    dgraph.lt_2_mtag_[lt.id_] = dominate_tag;
                } else {
                    dgraph.lt_2_mtag_[lt.id_]
                            = get_default_tag(lt.shape_.size());
                }
                lt.stride_ = memory_tag2strides(
                        lt.shape_, dgraph.lt_2_mtag_[lt.id_]);
            }
            break;
        }
        // SoftMax: primary output inherits input tag; stats output reuses
        // its original tag if available, otherwise inherits from input.
        case dnnl::graph::op::kind::SoftMax: {
            for (size_t idx = 0; idx < aop.out_lts_.size(); idx++) {
                auto &lt = aop.out_lts_[idx];
                lt.shape_ = shapes[lt.id_];
                if (idx == 0) {
                    // Primary output: always inherit from input.
                    if (is_mtag_available) {
                        dgraph.lt_2_mtag_[lt.id_] = dominate_tag;
                    } else {
                        dgraph.lt_2_mtag_[lt.id_]
                                = get_default_tag(lt.shape_.size());
                    }
                    lt.stride_ = memory_tag2strides(
                            lt.shape_, dgraph.lt_2_mtag_[lt.id_]);
                } else {
                    // Stats output: reuse original tag if available,
                    // otherwise inherit from input.
                    const auto &orig_tag = dgraph.lt_2_mtag_[lt.id_];
                    if (!orig_tag.empty()) {
                        lt.stride_ = memory_tag2strides(lt.shape_, orig_tag);
                    } else if (is_mtag_available) {
                        dgraph.lt_2_mtag_[lt.id_] = dominate_tag;
                        lt.stride_ = memory_tag2strides(
                                lt.shape_, dgraph.lt_2_mtag_[lt.id_]);
                    } else {
                        dgraph.lt_2_mtag_[lt.id_]
                                = get_default_tag(lt.shape_.size());
                        lt.stride_ = memory_tag2strides(
                                lt.shape_, dgraph.lt_2_mtag_[lt.id_]);
                    }
                }
            }
            break;
        }
        // category 2: there exists logical tensors with output dimention size of 1
        case dnnl::graph::op::kind::BatchNormForwardTraining:
        case dnnl::graph::op::kind::BatchNormTrainingBackward:
        case dnnl::graph::op::kind::LayerNormBackward: {
            for (auto &lt : aop.out_lts_) {
                lt.shape_ = shapes[lt.id_];
                if (lt.shape_.size() != 1) {
                    if (is_mtag_available) {
                        dgraph.lt_2_mtag_[lt.id_] = dominate_tag;
                    } else {
                        dgraph.lt_2_mtag_[lt.id_]
                                = get_default_tag(lt.shape_.size());
                    }
                    lt.stride_ = memory_tag2strides(
                            lt.shape_, dgraph.lt_2_mtag_[lt.id_]);
                } else {
                    dgraph.lt_2_mtag_[lt.id_] = "a";
                    lt.stride_ = memory_tag2strides(shapes[lt.id_], "a");
                }
            }
            break;
        }
        // category 3. special ops, set dst stride as "abcd...", as the purppose
        // of those ops are modifing the input stride, and the output stride can
        // not be specified via flex rewrite currently, therefore a default stride
        // represented by "abcd..." is set to the output
        case dnnl::graph::op::kind::Reorder:
        case dnnl::graph::op::kind::StaticReshape:
        case dnnl::graph::op::kind::StaticTranspose: {
            assert(aop.out_lts_.size() == 1);
            auto &lt = aop.out_lts_.front();
            lt.shape_ = shapes[lt.id_];
            dgraph.lt_2_mtag_[lt.id_] = get_default_tag(lt.shape_.size());
            lt.stride_ = memory_tag2strides(
                    shapes[lt.id_], dgraph.lt_2_mtag_[lt.id_]);
            break;
        }
        // catecory 4. no real cases for those ops or they are not supported, so
        // just skip them
        case dnnl::graph::op::kind::BiasAddBackward:
        case dnnl::graph::op::kind::End:
        case dnnl::graph::op::kind::SquaredDifference:
        case dnnl::graph::op::kind::Wildcard: break;
        default:
            BENCHDNN_PRINT(0, "%s is not supported\n", aop.kind_.c_str());
            SAFE(FAIL, WARN);
    }

    return OK;
}

} // namespace graph
