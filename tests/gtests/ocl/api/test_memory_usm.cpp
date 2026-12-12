/*******************************************************************************
* Copyright 2021 Intel Corporation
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

#include "dnnl_test_common.hpp"
#include "gtest/gtest.h"

#include "oneapi/dnnl/dnnl.hpp"
#include "oneapi/dnnl/dnnl_ocl.hpp"

#include <cstdint>
#include <vector>
#include <CL/cl_ext.h>

namespace dnnl {

namespace {
template <typename F>
F get_usm_func(const engine &eng, const char *name) {
    cl_platform_id platform = nullptr;
    TEST_OCL_CHECK(clGetDeviceInfo(ocl_interop::get_device(eng),
            CL_DEVICE_PLATFORM, sizeof(platform), &platform, nullptr));
    auto f = reinterpret_cast<F>(
            clGetExtensionFunctionAddressForPlatform(platform, name));
    // A missing `cl_intel_unified_shared_memory` extension must fail the test
    // rather than crash the whole binary on a null call.
    EXPECT_NE(f, nullptr) << name << " is not available.";
    return f;
}

using usm_malloc_func_t = void *(*)(cl_context, cl_device_id, const cl_ulong *,
        size_t, cl_uint, cl_int *);

void *usm_malloc(const engine &eng, size_t size, const char *name) {
    auto f = get_usm_func<usm_malloc_func_t>(eng, name);
    if (!f) return nullptr;
    cl_int err = CL_SUCCESS;
    void *ptr = f(ocl_interop::get_context(eng), ocl_interop::get_device(eng),
            nullptr, size, 0, &err);
    TEST_OCL_CHECK(err);
    return ptr;
}

void *usm_malloc_device(const engine &eng, size_t size) {
    return usm_malloc(eng, size, "clDeviceMemAllocINTEL");
}

void *usm_malloc_shared(const engine &eng, size_t size) {
    return usm_malloc(eng, size, "clSharedMemAllocINTEL");
}

void usm_free(const engine &eng, void *ptr) {
    using F = cl_int (*)(cl_context, void *);
    auto f = get_usm_func<F>(eng, "clMemFreeINTEL");
    if (!f) return;
    TEST_OCL_CHECK(f(ocl_interop::get_context(eng), ptr));
}

void usm_memcpy(const stream &strm, void *dst, const void *src, size_t size) {
    using F = cl_int (*)(cl_command_queue, cl_bool, void *, const void *,
            size_t, cl_uint, const cl_event *, cl_event *);
    auto f = get_usm_func<F>(strm.get_engine(), "clEnqueueMemcpyINTEL");
    if (!f) return;
    TEST_OCL_CHECK(f(ocl_interop::get_command_queue(strm), CL_FALSE, dst, src,
            size, 0, nullptr, nullptr));
}

cl_uint usm_get_alloc_type(const engine &eng, const void *ptr) {
    using F = cl_int (*)(
            cl_context, const void *, cl_uint, size_t, void *, size_t *);
    auto f = get_usm_func<F>(eng, "clGetMemAllocInfoINTEL");
    cl_uint alloc_type = CL_MEM_TYPE_UNKNOWN_INTEL;
    if (!f) return alloc_type;
    TEST_OCL_CHECK(f(ocl_interop::get_context(eng), ptr,
            CL_MEM_ALLOC_TYPE_INTEL, sizeof(alloc_type), &alloc_type, nullptr));
    return alloc_type;
}

void fill_data(void *usm_ptr, memory::dim n, const engine &eng) {
    auto alloc_type = usm_get_alloc_type(eng, usm_ptr);
    if (alloc_type == CL_MEM_TYPE_HOST_INTEL
            || alloc_type == CL_MEM_TYPE_SHARED_INTEL) {
        for (int i = 0; i < n; i++)
            ((float *)usm_ptr)[i] = float(i);
    } else {
        std::vector<float> host_ptr(n);
        for (int i = 0; i < n; i++)
            host_ptr[i] = float(i);

        auto s = stream(eng);
        usm_memcpy(s, usm_ptr, host_ptr.data(), n * sizeof(float));
        s.wait();
    }
}

using usm_unique_ptr_t = std::unique_ptr<void, std::function<void(void *)>>;
usm_unique_ptr_t allocate_usm(size_t size, const engine &eng) {
    return usm_unique_ptr_t(usm_malloc_shared(eng, size),
            [&](void *ptr) { usm_free(eng, ptr); });
}

} // namespace

class ocl_memory_usm_test_t : public ::testing::Test {};

HANDLE_EXCEPTIONS_FOR_TEST(ocl_memory_usm_test_t, Constructor) {
    SKIP_IF(engine::get_count(engine::kind::gpu) == 0, "Engine not found.");

    engine eng(engine::kind::gpu, 0);
    memory::dim n = 100;
    memory::desc mem_d({n}, memory::data_type::f32, memory::format_tag::x);

    auto ptr = allocate_usm(sizeof(float) * n, eng);

    auto mem = ocl_interop::make_memory(
            mem_d, eng, ocl_interop::memory_kind::usm, ptr.get());

    ASSERT_EQ(ptr.get(), mem.get_data_handle());
    ASSERT_EQ(ocl_interop::memory_kind::usm, ocl_interop::get_memory_kind(mem));

    {
        for (int i = 0; i < n; i++) {
            ((float *)ptr.get())[i] = float(i);
        }
    }

    {
        float *ptr_f32 = (float *)mem.get_data_handle();
        GTEST_EXPECT_NE(ptr_f32, nullptr);
        for (int i = 0; i < n; i++) {
            ASSERT_EQ(ptr_f32[i], float(i));
        }
    }
}

HANDLE_EXCEPTIONS_FOR_TEST(ocl_memory_usm_test_t, ConstructorNone) {
    SKIP_IF(engine::get_count(engine::kind::gpu) == 0, "Engine not found.");

    engine eng(engine::kind::gpu, 0);
    memory::desc mem_d({0}, memory::data_type::f32, memory::format_tag::x);

    auto mem = ocl_interop::make_memory(
            mem_d, eng, ocl_interop::memory_kind::usm, DNNL_MEMORY_NONE);

    ASSERT_EQ(nullptr, mem.get_data_handle());
    ASSERT_EQ(ocl_interop::memory_kind::usm, ocl_interop::get_memory_kind(mem));
}

HANDLE_EXCEPTIONS_FOR_TEST(ocl_memory_usm_test_t, ConstructorAllocate) {
    SKIP_IF(engine::get_count(engine::kind::gpu) == 0, "Engine not found.");

    engine eng(engine::kind::gpu, 0);
    memory::dim n = 100;
    memory::desc mem_d({n}, memory::data_type::f32, memory::format_tag::x);

    auto mem = ocl_interop::make_memory(
            mem_d, eng, ocl_interop::memory_kind::usm, DNNL_MEMORY_ALLOCATE);

    ASSERT_EQ(ocl_interop::memory_kind::usm, ocl_interop::get_memory_kind(mem));

    void *ptr = mem.get_data_handle();
    GTEST_EXPECT_NE(ptr, nullptr);
    fill_data(ptr, n, eng);

    float *mapped_ptr = mem.map_data<float>();
    GTEST_EXPECT_NE(mapped_ptr, nullptr);
    for (int i = 0; i < n; i++) {
        ASSERT_EQ(mapped_ptr[i], float(i));
    }
    mem.unmap_data(mapped_ptr);
}

HANDLE_EXCEPTIONS_FOR_TEST(ocl_memory_usm_test_t, DefaultConstructor) {
    SKIP_IF(engine::get_count(engine::kind::gpu) == 0, "Engine not found.");

    engine eng(engine::kind::gpu, 0);
    memory::dim n = 100;
    memory::desc mem_d({n}, memory::data_type::f32, memory::format_tag::x);

    auto mem = ocl_interop::make_memory(
            mem_d, eng, ocl_interop::memory_kind::usm);

    ASSERT_EQ(ocl_interop::memory_kind::usm, ocl_interop::get_memory_kind(mem));

    void *ptr = mem.get_data_handle();
    GTEST_EXPECT_NE(ptr, nullptr);
    fill_data(ptr, n, eng);

    float *mapped_ptr = mem.map_data<float>();
    GTEST_EXPECT_NE(mapped_ptr, nullptr);
    for (int i = 0; i < n; i++) {
        ASSERT_EQ(mapped_ptr[i], float(i));
    }
    mem.unmap_data(mapped_ptr);
}

HANDLE_EXCEPTIONS_FOR_TEST(ocl_memory_usm_test_t, HostScalarConstructor) {
    SKIP_IF(engine::get_count(engine::kind::gpu) == 0, "Engine not found.");

    engine eng(engine::kind::gpu, 0);

    auto scalar_md = memory::desc::host_scalar(memory::data_type::f32);

    EXPECT_THROW(memory mem = ocl_interop::make_memory(
                         scalar_md, eng, ocl_interop::memory_kind::usm),
            dnnl::error);
}

template <typename AllocFuncT, typename FreeFuncT>
void test_usm_map_unmap(
        const AllocFuncT &alloc_func, const FreeFuncT &free_func) {
    SKIP_IF(engine::get_count(engine::kind::gpu) == 0, "Engine not found.");

    engine eng(engine::kind::gpu, 0);
    memory::dim n = 100;
    memory::desc mem_d({n}, memory::data_type::f32, memory::format_tag::x);

    auto *ptr = alloc_func(eng, mem_d.get_size());
    ASSERT_NE(ptr, nullptr);

    auto mem = ocl_interop::make_memory(
            mem_d, eng, ocl_interop::memory_kind::usm, ptr);

    ASSERT_EQ(ocl_interop::memory_kind::usm, ocl_interop::get_memory_kind(mem));

    {
        float *mapped_ptr = mem.template map_data<float>();
        GTEST_EXPECT_NE(mapped_ptr, nullptr);
        fill_data(mapped_ptr, n, eng);
        mem.unmap_data(mapped_ptr);
    }

    {
        float *mapped_ptr = mem.template map_data<float>();
        GTEST_EXPECT_NE(mapped_ptr, nullptr);
        for (int i = 0; i < n; i++) {
            ASSERT_EQ(mapped_ptr[i], float(i));
        }
        mem.unmap_data(mapped_ptr);
    }
    free_func(eng, ptr);
}

/// This test checks if passing system allocated memory(e.g. using malloc)
/// will throw if passed into the make_memory, unless shared system USM is supported
TEST(ocl_memory_usm_test, ErrorMakeMemoryUsingSystemMemory) {
    SKIP_IF(engine::get_count(engine::kind::gpu) == 0, "Engine not found.");

    engine eng(engine::kind::gpu, 0);
    memory::dim n = 100;
    memory::desc mem_d({n}, memory::data_type::f32, memory::format_tag::x);

    std::vector<float> system_buf(n);
    bool system_memory_supported = false;

#ifdef cl_intel_unified_shared_memory
    cl_device_id device = ocl_interop::get_device(eng);
    cl_device_unified_shared_memory_capabilities_intel
            system_memory_capabilities_intel
            = 0;

    ASSERT_EQ(
            clGetDeviceInfo(device,
                    CL_DEVICE_SHARED_SYSTEM_MEM_CAPABILITIES_INTEL,
                    sizeof(cl_device_unified_shared_memory_capabilities_intel),
                    &system_memory_capabilities_intel, nullptr),
            CL_SUCCESS);

    system_memory_supported = system_memory_capabilities_intel
            & CL_UNIFIED_SHARED_MEMORY_ACCESS_INTEL;
#endif

    if (system_memory_supported) {
        EXPECT_NO_THROW(
                memory mem = ocl_interop::make_memory(mem_d, eng,
                        ocl_interop::memory_kind::usm, system_buf.data()));
    } else {
        EXPECT_THROW(memory mem = ocl_interop::make_memory(mem_d, eng,
                             ocl_interop::memory_kind::usm, system_buf.data()),
                dnnl::error);
    }
}

HANDLE_EXCEPTIONS_FOR_TEST(ocl_memory_usm_test_t, DeviceMapUnmap) {
    test_usm_map_unmap(usm_malloc_device, usm_free);
}

HANDLE_EXCEPTIONS_FOR_TEST(ocl_memory_usm_test_t, SharedMapUnmap) {
    test_usm_map_unmap(usm_malloc_shared, usm_free);
}

HANDLE_EXCEPTIONS_FOR_TEST(ocl_memory_usm_test_t, TestSparseMemoryCreation) {
    engine eng(engine::kind::gpu, 0);
    const int nnz = 12;
    memory::desc md;

    // COO.
    ASSERT_NO_THROW(md = memory::desc::coo({64, 128}, memory::data_type::f32,
                            nnz, memory::data_type::s32));

    memory mem;
    // Default memory constructor.
    EXPECT_NO_THROW(mem = memory(md, eng));
    // Default interop API to create a memory object.
    EXPECT_NO_THROW(mem
            = ocl_interop::make_memory(md, eng, ocl_interop::memory_kind::usm));
    // User provided buffers.
    auto ocl_values = allocate_usm(md.get_size(0), eng);
    ASSERT_NE(ocl_values, nullptr);

    auto ocl_row_indices = allocate_usm(md.get_size(1), eng);
    ASSERT_NE(ocl_row_indices, nullptr);

    auto ocl_col_indices = allocate_usm(md.get_size(2), eng);
    ASSERT_NE(ocl_col_indices, nullptr);

    EXPECT_NO_THROW(mem
            = ocl_interop::make_memory(md, eng, ocl_interop::memory_kind::usm,
                    {ocl_values.get(), ocl_row_indices.get(),
                            ocl_col_indices.get()}));

    ASSERT_NO_THROW(mem.set_data_handle(nullptr, 0));
    ASSERT_NO_THROW(mem.set_data_handle(nullptr, 1));
    ASSERT_NO_THROW(mem.set_data_handle(nullptr, 2));

    ASSERT_EQ(mem.get_data_handle(0), nullptr);
    ASSERT_EQ(mem.get_data_handle(1), nullptr);
    ASSERT_EQ(mem.get_data_handle(2), nullptr);
}

HANDLE_EXCEPTIONS_FOR_TEST(ocl_memory_usm_test_t, TestSparseMemoryMapUnmap) {
    engine eng(engine::kind::gpu, 0);

    const int nnz = 2;
    memory::desc md;

    // COO.
    ASSERT_NO_THROW(md = memory::desc::coo({2, 2}, memory::data_type::f32, nnz,
                            memory::data_type::s32));

    // User provided buffers.
    std::vector<float> coo_values = {1.5, 2.5};
    std::vector<int> row_indices = {0, 1};
    std::vector<int> col_indices = {0, 1};

    // User provided buffers.
    auto ocl_values = allocate_usm(md.get_size(0), eng);
    ASSERT_NE(ocl_values, nullptr);

    auto ocl_row_indices = allocate_usm(md.get_size(1), eng);
    ASSERT_NE(ocl_row_indices, nullptr);

    auto ocl_col_indices = allocate_usm(md.get_size(2), eng);
    ASSERT_NE(ocl_col_indices, nullptr);

    auto s = stream(eng);
    usm_memcpy(s, ocl_values.get(), coo_values.data(), md.get_size(0));
    usm_memcpy(s, ocl_row_indices.get(), row_indices.data(), md.get_size(1));
    usm_memcpy(s, ocl_col_indices.get(), col_indices.data(), md.get_size(2));
    s.wait();

    memory coo_mem;
    EXPECT_NO_THROW(coo_mem
            = ocl_interop::make_memory(md, eng, ocl_interop::memory_kind::usm,
                    {ocl_values.get(), ocl_row_indices.get(),
                            ocl_col_indices.get()}));

    float *mapped_coo_values = nullptr;
    int *mapped_row_indices = nullptr;
    int *mapped_col_indices = nullptr;

    ASSERT_NO_THROW(mapped_coo_values = coo_mem.map_data<float>(0));
    ASSERT_NO_THROW(mapped_row_indices = coo_mem.map_data<int>(1));
    ASSERT_NO_THROW(mapped_col_indices = coo_mem.map_data<int>(2));

    for (size_t i = 0; i < coo_values.size(); i++)
        ASSERT_EQ(coo_values[i], mapped_coo_values[i]);

    for (size_t i = 0; i < row_indices.size(); i++)
        ASSERT_EQ(row_indices[i], mapped_row_indices[i]);

    for (size_t i = 0; i < col_indices.size(); i++)
        ASSERT_EQ(col_indices[i], mapped_col_indices[i]);

    ASSERT_NO_THROW(coo_mem.unmap_data(mapped_coo_values, 0));
    ASSERT_NO_THROW(coo_mem.unmap_data(mapped_row_indices, 1));
    ASSERT_NO_THROW(coo_mem.unmap_data(mapped_col_indices, 2));
}

} // namespace dnnl
