/*******************************************************************************
* Copyright 2020 Intel Corporation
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
#include "src/common/primitive_cache.hpp"

namespace {
void custom_unsetenv(const char *name) {
#ifdef _WIN32
    _putenv((std::string(name) + "=").c_str());
#else
    ::unsetenv(name);
#endif
}
} // namespace

namespace dnnl {

void fill_primitive_cache(
        int n, const engine &eng = engine(get_test_engine_kind(), 0)) {
    using tag = memory::format_tag;
    using dt = memory::data_type;

    for (int i = 0; i < n; i++) {
        // fill primitive cache with n primitives
        auto md = memory::desc({i, 1, 1, 1}, dt::f32, tag::nchw);
        auto relu_pd = eltwise_forward::primitive_desc(eng,
                prop_kind::forward_inference, algorithm::eltwise_relu, md, md,
                0.f, 0.f);
        auto relu = eltwise_forward(relu_pd);
    }
}

TEST(primitive_cache_test, TestDefaultCapacity) {
    custom_unsetenv("ONEDNN_PRIMITIVE_CACHE_CAPACITY");
    custom_unsetenv("DNNL_PRIMITIVE_CACHE_CAPACITY");
    auto default_capacity = get_primitive_cache_capacity();
#ifndef DNNL_DISABLE_PRIMITIVE_CACHE
    ASSERT_EQ(default_capacity, 1024);
#else
    ASSERT_EQ(default_capacity, 0);
#endif
}

#ifndef DNNL_DISABLE_PRIMITIVE_CACHE

TEST(primitive_cache_test, TestInitState) {
    ASSERT_EQ(get_primitive_cache_size(), 0);
}

TEST(primitive_cache_test, TestSetCapacity) {
    set_primitive_cache_capacity(18);
    ASSERT_EQ(get_primitive_cache_capacity(), 18);
}

TEST(primitive_cache_test, TestClearCache) {
    set_primitive_cache_capacity(8);
    fill_primitive_cache(8);
    ASSERT_EQ(get_primitive_cache_size(), 8);

    set_primitive_cache_capacity(0);
    ASSERT_EQ(get_primitive_cache_size(), 0);
}

TEST(primitive_cache_test, TestEviction) {
    set_primitive_cache_capacity(0);
    set_primitive_cache_capacity(22);
    fill_primitive_cache(30);
    ASSERT_EQ(get_primitive_cache_size(), 22);
}

TEST(primitive_cache_test, TestSizeLessCapacity) {
    set_primitive_cache_capacity(0);
    set_primitive_cache_capacity(15);
    fill_primitive_cache(12);
    set_primitive_cache_capacity(13);
    ASSERT_EQ(get_primitive_cache_size(), 12);
}

TEST(primitive_cache_test, TestSizeGreaterCapacity) {
    set_primitive_cache_capacity(0);
    set_primitive_cache_capacity(15);
    fill_primitive_cache(12);
    set_primitive_cache_capacity(10);
    ASSERT_EQ(get_primitive_cache_size(), 10);
}

TEST(primitive_cache_test, TestCacheHit) {
    set_primitive_cache_capacity(0);
    set_primitive_cache_capacity(2);

    // This is designed to verify that different engines objects would trigger
    // cache misses due to different engine_id values.
    //
    // It's important to keep engines in the outer scope as underlying interop
    // objects, if re-created, might return the same address if the engine
    // object creation is moved inside the `fill_primitive_cache` function.
    // This behavior is observed for ZE backend, though not observed for OCL and
    // SYCL backends.
    engine eng0(get_test_engine_kind(), 0);
    engine eng1(get_test_engine_kind(), 0);
    fill_primitive_cache(1, eng0);
    fill_primitive_cache(1, eng1);

#if DNNL_CPU_RUNTIME != DNNL_RUNTIME_SYCL
    if (get_test_engine_kind() == engine::kind::cpu) {
        // Regular CPU engines are always considered equal.
        ASSERT_EQ(get_primitive_cache_size(), 1);
        return;
    }
#endif
    ASSERT_EQ(get_primitive_cache_size(), 2);
}

TEST(primitive_cache_test, TestConvUnitDimStrides) {
    SKIP_IF(get_test_engine_kind() != engine::kind::cpu,
            "Test is CPU specific.");

    using dt = memory::data_type;

    engine eng(engine::kind::cpu, 0);
    primitive_attr attr;
    attr.set_scratchpad_mode(scratchpad_mode::user);

    auto check = [&](const memory::desc &src_a, const memory::desc &src_b,
                         const memory::desc &wei, const memory::desc &dst_a,
                         const memory::desc &dst_b, const memory::dims &strides,
                         const memory::dims &pad_l, const memory::dims &pad_r) {
        set_primitive_cache_capacity(0);
        set_primitive_cache_capacity(16);

        convolution_forward::primitive_desc pd_a(eng,
                prop_kind::forward_inference, algorithm::convolution_direct,
                src_a, wei, memory::desc(), dst_a, strides, pad_l, pad_r, attr);
        convolution_forward::primitive_desc pd_b(eng,
                prop_kind::forward_inference, algorithm::convolution_direct,
                src_b, wei, memory::desc(), dst_b, strides, pad_l, pad_r, attr);

        ASSERT_STREQ(pd_a.impl_info_str(), pd_b.impl_info_str());
        ASSERT_EQ(pd_a.scratchpad_desc().get_size(),
                pd_b.scratchpad_desc().get_size());

        convolution_forward prim_a(pd_a);
        const int cache_size_after_a = get_primitive_cache_size();
        ASSERT_GE(cache_size_after_a, 1);
        convolution_forward prim_b(pd_b);
        ASSERT_EQ(get_primitive_cache_size(), cache_size_after_a);
    };

    memory::desc io_1d_a({1, 1, 2}, dt::f32, {2, 2, 1});
    memory::desc io_1d_b({1, 1, 2}, dt::f32, {2, 1, 1});
    ASSERT_NO_FATAL_FAILURE(check(io_1d_a, io_1d_b,
            memory::desc({1, 1, 2}, dt::f32, memory::format_tag::any), io_1d_a,
            io_1d_b, {1}, {0}, {1}));

    memory::desc src_2d_a({1, 1, 8, 8}, dt::f32, {64, 64, 8, 1});
    memory::desc src_2d_b({1, 1, 8, 8}, dt::f32, {64, 1, 8, 1});
    memory::desc dst_2d({1, 16, 6, 6}, dt::f32, memory::format_tag::nchw);
    ASSERT_NO_FATAL_FAILURE(check(src_2d_a, src_2d_b,
            memory::desc({16, 1, 3, 3}, dt::f32, memory::format_tag::any),
            dst_2d, dst_2d, {1, 1}, {0, 0}, {0, 0}));
}
#endif

} // namespace dnnl
