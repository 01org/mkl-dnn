/*******************************************************************************
* Copyright 2024 Intel Corporation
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

#ifndef GRAPH_BACKEND_DNNL_KERNELS_SDP_HPP
#define GRAPH_BACKEND_DNNL_KERNELS_SDP_HPP

#include <algorithm>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "graph/backend/dnnl/kernels/kernel_base.hpp"
#include "graph/backend/dnnl/kernels/large_partition.hpp"
#include "graph/backend/dnnl/kernels/sdp_decomp.hpp"
#include "graph/backend/dnnl/kernels/sdp_decomp_training.hpp"
#include "graph/backend/dnnl/kernels/sdp_primitive.hpp"

#include "graph/backend/dnnl/dnnl_partition_impl.hpp"

#define VDISPATCH_GRAPH_SDP(msg, ...) \
    VINFO(graph, create, dispatch, compile, msg, ##__VA_ARGS__)

namespace dnnl {
namespace impl {
namespace graph {
namespace dnnl_impl {

// The second template param dt is used to indicate the internal data type of
// int8 sdp pattern. It doesn't take any effect if quantized param is false.
template <bool quantized = false, memory::data_type dt = memory::data_type::f32>
struct sdp_base_t : public kernel_base_t {
private:
    std::shared_ptr<kernel_base_t> kernel;

    // Kernels use the throwing C++ API internally, so an exception must turn
    // into a status for the next kernel in the dispatch chain to be tried.
    status_t compile_kernel(const dnnl_partition_impl_t *part, engine_t *eng,
            const std::vector<logical_tensor_t> &inputs,
            const std::vector<logical_tensor_t> &outputs) {
        try {
            return kernel->compile_impl(part, eng, inputs, outputs);
        } catch (const dnnl::error &e) {
            VDISPATCH_GRAPH_SDP("%s failed to compile: %s",
                    kernel->str().c_str(), e.what());
            return static_cast<status_t>(e.status);
        }
    }

public:
    status_t compile_impl(const dnnl_partition_impl_t *part, engine_t *eng,
            const std::vector<logical_tensor_t> &inputs,
            const std::vector<logical_tensor_t> &outputs) override {
        const bool use_larger_partition = force_larger_partition();

        status_t ret = status::unimplemented;

        if (use_larger_partition) {
            kernel = std::make_shared<larger_partition_kernel_t>();
            ret = compile_kernel(part, eng, inputs, outputs);
        } else {
            kernel = std::make_shared<sdp_primitive_kernel_t<quantized>>();
            ret = compile_kernel(part, eng, inputs, outputs);

            if (ret != status::success) {
                kernel = std::make_shared<sdp_decomp_kernel_t<quantized, dt>>();
                ret = compile_kernel(part, eng, inputs, outputs);
            }

            // TODO(xxx): merge with the decomp kernel above.
            if (ret != status::success) {
                kernel = std::make_shared<sdp_decomp_training_kernel_t>();
                ret = compile_kernel(part, eng, inputs, outputs);
            }

            if (ret != status::success) {
                kernel = std::make_shared<larger_partition_kernel_t>();
                ret = compile_kernel(part, eng, inputs, outputs);
            }
        }

        if (ret == status::success)
            VDISPATCH_GRAPH_SDP(
                    "sdpa is dispatched to %s", kernel->str().c_str());
        else
            VDISPATCH_GRAPH_SDP("sdpa is failed to dispatch");
        return ret;
    }

    // An internal env var is provided to force the larger-partition SDPA
    // implementation. Currently it's for oneDNN debug and testing only.
    bool force_larger_partition() const {
        const int force = graph::utils::getenv_int_internal(
                "GRAPH_SDPA_FORCE_PRIMITIVE", 0);
        return force > 0;
    }

    status_t execute_impl(stream_t *strm, const std::vector<tensor_t> &inputs,
            const std::vector<tensor_t> &outputs,
            const tensor_t *scratchpad_buf) override {
        return kernel->execute_impl(strm, inputs, outputs, scratchpad_buf);
    }

#ifdef DNNL_WITH_SYCL
    status_t sycl_execute_impl(stream_t *strm,
            const std::vector<tensor_t> &inputs,
            const std::vector<tensor_t> &outputs,
            const tensor_t *scratchpad_buf,
            const std::vector<::sycl::event> &sycl_deps,
            ::sycl::event *sycl_event) override {
        return kernel->sycl_execute_impl(
                strm, inputs, outputs, scratchpad_buf, sycl_deps, sycl_event);
    }
#endif

#if DNNL_GPU_RUNTIME == DNNL_RUNTIME_OCL
    status_t ocl_execute_impl(stream_t *strm,
            const std::vector<tensor_t> &inputs,
            const std::vector<tensor_t> &outputs,
            const tensor_t *scratchpad_buf,
            const std::vector<ocl_event_t> &deps, ocl_event_t &event) override {
        return kernel->ocl_execute_impl(
                strm, inputs, outputs, scratchpad_buf, deps, event);
    }
#endif

    std::string str() const override { return kernel->str(); }
    size_t get_scratchpad_size() const override {
        return kernel->get_scratchpad_size();
    }
};
} // namespace dnnl_impl
} // namespace graph
} // namespace impl
} // namespace dnnl

#endif
