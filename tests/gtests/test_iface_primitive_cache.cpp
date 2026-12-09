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

TEST(primitive_cache_test, TestConvolutionUnitDimensionStrides) {
    SKIP_IF(get_test_engine_kind() != engine::kind::cpu, "CPU test");
    const int old_capacity = get_primitive_cache_capacity();
    struct restore_capacity_t {
        int capacity;
        ~restore_capacity_t() { set_primitive_cache_capacity(capacity); }
    } restore_capacity {old_capacity};
    auto eng = get_test_engine();
    using dt = memory::data_type;
    using tag = memory::format_tag;
    auto src_a = memory::desc({1, 1, 16}, dt::f32, tag::ncw);
    auto src_b = memory::desc({1, 1, 16}, dt::f32, tag::nwc);
    auto weights_a = memory::desc({1, 1, 3}, dt::f32, tag::abc);
    auto dst_a = memory::desc({1, 1, 14}, dt::f32, tag::ncw);
    auto dst_b = memory::desc({1, 1, 14}, dt::f32, tag::nwc);
    ASSERT_EQ(src_a, src_b);
    ASSERT_EQ(dst_a, dst_b);
    primitive_attr attr;
    attr.set_scratchpad_mode(scratchpad_mode::user);
    auto make_pd = [&](const memory::desc &src, const memory::desc &weights,
                           const memory::desc &dst) {
        return convolution_forward::primitive_desc(eng,
                prop_kind::forward_inference, algorithm::convolution_direct,
                src, weights, dst, {1}, {0}, {0}, attr);
    };
    auto check_match = [](const convolution_forward::primitive_desc &pd,
                               const convolution_forward &primitive) {
        const char *actual_impl = nullptr;
        ASSERT_EQ(dnnl_success,
                dnnl_primitive_desc_query(primitive.get_primitive_desc(),
                        dnnl_query_impl_info_str, 0, &actual_impl));
        ASSERT_STREQ(pd.impl_info_str(), actual_impl);
        const auto actual_scratchpad = dnnl_primitive_desc_query_md(
                primitive.get_primitive_desc(), dnnl_query_scratchpad_md, 0);
        ASSERT_EQ(pd.scratchpad_desc().get_size(),
                dnnl_memory_desc_get_size(actual_scratchpad));
    };
    set_primitive_cache_capacity(0);
    set_primitive_cache_capacity(1024);

    auto pd_a = make_pd(src_a, weights_a, dst_a);
    auto pd_b = make_pd(src_b, weights_a, dst_b);
    auto primitive_a = convolution_forward(pd_a);
    const int size_after_a = get_primitive_cache_size();
    auto primitive_b = convolution_forward(pd_b);

    EXPECT_GT(get_primitive_cache_size(), size_after_a);
    check_match(pd_a, primitive_a);
    check_match(pd_b, primitive_b);
}

#endif

} // namespace dnnl
