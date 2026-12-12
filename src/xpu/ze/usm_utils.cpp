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

#include "common/stream.hpp"

#include "xpu/ze/memory_storage.hpp"
#include "xpu/ze/stream_impl.hpp"

namespace dnnl {
namespace impl {
namespace xpu {
namespace ze {

namespace {
status_t fill(impl::stream_t *stream, void *ptr, uint8_t pattern, size_t size) {
    if (size == 0) return status::success;

    auto *ze_stream_impl
            = utils::downcast<xpu::ze::stream_impl_t *>(stream->impl());

    CHECK(append_memory_fill(ze_stream_impl->list(),
            ze_stream_impl->list_mutex(), ptr, &pattern, sizeof(pattern), size,
            nullptr, 0, nullptr));

    return status::success;
}
} // namespace

} // namespace ze
} // namespace xpu
} // namespace impl
} // namespace dnnl

// TODO: benchdnn is the only user of these exports. Allocating USM through the
// native Level Zero API, as the gtests runtime API tests do, would let both
// share the helpers and drop the exports.
extern "C" void DNNL_API *dnnl_impl_xpu_ze_usm_malloc_device(
        dnnl_engine_t engine, size_t size) {
    return dnnl::impl::xpu::ze::memory_storage_t::malloc_device(engine, size);
}

extern "C" void DNNL_API *dnnl_impl_xpu_ze_usm_malloc_shared(
        dnnl_engine_t engine, size_t size) {
    return dnnl::impl::xpu::ze::memory_storage_t::malloc_shared(engine, size);
}

extern "C" void DNNL_API dnnl_impl_xpu_ze_usm_free(
        dnnl_engine_t engine, void *ptr) {
    dnnl::impl::xpu::ze::memory_storage_t::free(engine, ptr);
}

extern "C" dnnl_status_t DNNL_API dnnl_impl_xpu_ze_usm_memset(
        dnnl_stream_t stream, void *ptr, int value, size_t size) {
    uint8_t pattern = (uint8_t)value;
    return dnnl::impl::xpu::ze::fill(stream, ptr, pattern, size);
}
