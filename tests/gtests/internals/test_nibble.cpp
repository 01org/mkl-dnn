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

#include "dnnl_test_common.hpp"
#include "gtest/gtest.h"

#include "src/common/float4.hpp"
#include "src/common/nibble.hpp"
#include "src/common/nstl.hpp"
#include "src/common/sub_byte.hpp"
#include "src/common/type_helpers.hpp"

namespace dnnl {

template <typename T>
void test_limits(float max, float lowest, float epsilon) {
    ASSERT_EQ(max, static_cast<float>(impl::nstl::numeric_limits<T>::max()));
    ASSERT_EQ(lowest,
            static_cast<float>(impl::nstl::numeric_limits<T>::lowest()));
    ASSERT_EQ(epsilon,
            static_cast<float>(impl::nstl::numeric_limits<T>::epsilon()));
}

TEST(test_limits, int4) {
    test_limits<impl::int4_t>(7.f, -8.f, 0.f);
}

TEST(test_limits, uint4) {
    test_limits<impl::uint4_t>(15.f, 0.f, 0.f);
}

TEST(test_limits, uint3) {
    test_limits<impl::uint3_t>(7.f, 0.f, 0.f);
}

TEST(test_limits, uint5) {
    test_limits<impl::uint5_t>(31.f, 0.f, 0.f);
}

TEST(test_limits, int6) {
    test_limits<impl::int6_t>(31.f, -32.f, 0.f);
}

TEST(test_limits, f4_e2m1) {
    test_limits<impl::float4_e2m1_t>(6.0f, -6.0f, 0.5f);
}

template <typename T>
void test_conversions() {
    impl::parallel_nd(0xff, [=](uint8_t u8) {
        // Each uint8_t contains a pair of 4-bit numbers.
        // Convert T -> f32 and back again,
        // expecting bitwise identical values.
        impl::nibble2_t T_pair(u8);
        float num1 = static_cast<T>(T_pair.get(0));
        float num2 = static_cast<T>(T_pair.get(1));
        // Check that the all numbers are in the range
        float T_lowest
                = static_cast<float>(impl::nstl::numeric_limits<T>::lowest());
        float T_max = static_cast<float>(impl::nstl::numeric_limits<T>::max());
        ASSERT_TRUE(num1 >= T_lowest && num1 <= T_max);
        ASSERT_TRUE(num2 >= T_lowest && num2 <= T_max);

        // Check that the numbers are extracted in the right order
        if (u8 <= 0xf)
            ASSERT_TRUE(num2 == 0);
        else
            // only case for num2 == -num2 is with fp types and signed 0.
            ASSERT_TRUE(num2 != 0 || num2 == -num2);

        // The target value must be initialized
        impl::nibble2_t new_T_pair(static_cast<T>(T_pair.get(0)).raw_bits_,
                static_cast<T>(T_pair.get(1)).raw_bits_);
        ASSERT_EQ(T_pair.get(), new_T_pair.get());
    });
}

TEST(test_int4_conversion, int4) {
    test_conversions<impl::int4_t>();
}

TEST(test_int4_conversion, uint4) {
    test_conversions<impl::uint4_t>();
}

TEST(test_e2m1_conversion, f4_e2m1) {
    test_conversions<impl::float4_e2m1_t>();
}

TEST(test_int3_conversion, uint3) {
    for (int v = 0; v <= 7; ++v)
        ASSERT_EQ(static_cast<float>(impl::uint3_t(v)), static_cast<float>(v));

    ASSERT_EQ(static_cast<float>(impl::uint3_t(8.f)), 0.f);
    ASSERT_EQ(static_cast<float>(impl::uint3_t(9.f)), 1.f);
}

TEST(test_int5_conversion, uint5) {
    for (int v = 0; v <= 31; ++v) {
        ASSERT_EQ(static_cast<float>(impl::uint5_t(v)), static_cast<float>(v));
        ASSERT_EQ(static_cast<float>(impl::uint5_t(static_cast<float>(v))),
                static_cast<float>(v));
    }
    ASSERT_EQ(static_cast<float>(impl::uint5_t(32.f)), 0.f);
}

TEST(test_int6_conversion, int6) {
    for (int v = -32; v <= 31; ++v) {
        const impl::int6_t val(static_cast<float>(v));
        ASSERT_EQ(static_cast<float>(val), static_cast<float>(v));
        // Raw bits are 6-bit two's complement
        ASSERT_EQ(val.raw_bits_, v & 0x3f);
        ASSERT_EQ(static_cast<float>(impl::int6_t(val.raw_bits_)),
                static_cast<float>(v));
    }
    ASSERT_EQ(static_cast<float>(impl::int6_t(32.f)), -32.f);
}

TEST(test_sizing, uint3) {
    using namespace impl;
    const auto u3 = data_type::u3;
    // whole 3-byte groups of 8 values
    EXPECT_EQ(types::elements_to_bytes(u3, 1), size_t(3));
    EXPECT_EQ(types::elements_to_bytes(u3, 8), size_t(3));
    EXPECT_EQ(types::elements_to_bytes(u3, 9), size_t(6));
    EXPECT_EQ(types::elements_to_bytes(u3, 16), size_t(6));
    EXPECT_EQ(types::bytes_to_elements(u3, 3), size_t(8));
    EXPECT_EQ(types::bytes_to_elements(u3, 6), size_t(16));
    EXPECT_EQ(types::data_type_bits(u3), 3);
}

TEST(test_sizing, uint5_int6) {
    using namespace impl;
    const auto u5 = data_type::u5;
    const auto s6 = data_type::s6;
    // whole 5-byte groups of 8 u5 values
    EXPECT_EQ(types::elements_to_bytes(u5, 1), size_t(5));
    EXPECT_EQ(types::elements_to_bytes(u5, 8), size_t(5));
    EXPECT_EQ(types::elements_to_bytes(u5, 9), size_t(10));
    EXPECT_EQ(types::bytes_to_elements(u5, 10), size_t(16));
    EXPECT_EQ(types::data_type_bits(u5), 5);
    // whole 3-byte groups of 4 s6 values
    EXPECT_EQ(types::elements_to_bytes(s6, 1), size_t(3));
    EXPECT_EQ(types::elements_to_bytes(s6, 4), size_t(3));
    EXPECT_EQ(types::elements_to_bytes(s6, 5), size_t(6));
    EXPECT_EQ(types::bytes_to_elements(s6, 6), size_t(8));
    EXPECT_EQ(types::data_type_bits(s6), 6);
}

TEST(test_type_helpers, is_integral_dt) {
    using namespace impl::data_type;
    for (auto dt : {s64, s32, s8, u8, s4, u4, u2, u3, u5, s6})
        EXPECT_TRUE(impl::types::is_integral_dt(dt)) << dt;
    for (auto dt : {f64, f32, tf32, bf16, f16, e8m0, f8_e5m2, f8_e4m3, f4_e2m1,
                 boolean})
        EXPECT_FALSE(impl::types::is_integral_dt(dt)) << dt;
}

// Packs `vals` with sub_byte_set, checks the bytes and that every element
// reads back, then rewrites the middle element and checks its neighbors
template <int bits>
void test_sub_byte_layout(
        const std::vector<uint8_t> &vals, const std::vector<uint8_t> &bytes) {
    ASSERT_EQ(vals.size() % impl::sub_byte_nelems(bits), 0u);
    std::vector<uint8_t> buf(bytes.size(), 0xff);
    for (size_t i = 0; i < vals.size(); i++)
        impl::sub_byte_set<bits>(buf.data(), i, vals[i]);
    EXPECT_EQ(buf, bytes);
    for (size_t i = 0; i < vals.size(); i++)
        EXPECT_EQ(impl::sub_byte_get<bits>(buf.data(), i), vals[i]) << i;

    const size_t mid = vals.size() / 2;
    impl::sub_byte_set<bits>(buf.data(), mid, 0);
    for (size_t i = 0; i < vals.size(); i++)
        EXPECT_EQ(impl::sub_byte_get<bits>(buf.data(), i), i == mid ? 0 : vals[i])
                << i;
}

TEST(test_sub_byte_layout, u3) {
    // 111 110 101 100 011 010 001 000
    test_sub_byte_layout<3>({0, 1, 2, 3, 4, 5, 6, 7}, {0x88, 0xC6, 0xFA});
}

TEST(test_sub_byte_layout, u5) {
    // 11111 11011 10111 10011 01111 01011 00111 00011
    test_sub_byte_layout<5>({3, 7, 11, 15, 19, 23, 27, 31},
            {0xE3, 0xAC, 0x37, 0xEF, 0xFE});
}

TEST(test_sub_byte_layout, s6) {
    // -32, -1, 31, 5: 000101 011111 111111 100000
    test_sub_byte_layout<6>({0x20, 0x3f, 0x1f, 0x05}, {0xE0, 0xFF, 0x15});
}

// GGUF Q5_K and Q6_K split the codes of 256 weights into bit planes; their
// repack into u5 and s6 must decode to the values of llama.cpp's
// dequantize_row_q5_K and dequantize_row_q6_K (ggml-quants.c)
TEST(test_sub_byte_layout, gguf_q5_k_to_u5) {
    uint8_t qh[32], qs[128];
    for (int i = 0; i < 32; i++)
        qh[i] = static_cast<uint8_t>(i * 37 + 11);
    for (int i = 0; i < 128; i++)
        qs[i] = static_cast<uint8_t>(i * 73 + 5);

    int ref[256];
    const uint8_t *ql = qs;
    uint8_t u1 = 1, u2 = 2;
    for (int j = 0, w = 0; j < 256; j += 64) {
        for (int l = 0; l < 32; ++l)
            ref[w++] = (ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0);
        for (int l = 0; l < 32; ++l)
            ref[w++] = (ql[l] >> 4) + (qh[l] & u2 ? 16 : 0);
        ql += 32;
        u1 <<= 2;
        u2 <<= 2;
    }

    // Weight w = 64 * c + 32 * h + l: bits 0-3 in the low (h = 0) or high
    // (h = 1) nibble of qs[32 * c + l], bit 4 is bit w / 32 of qh[l]
    uint8_t u5[160];
    for (int w = 0; w < 256; w++) {
        const int c = w / 64, h = (w / 32) % 2, l = w % 32;
        const int q = ((qs[32 * c + l] >> (4 * h)) & 0xF)
                | (((qh[l] >> (w / 32)) & 1) << 4);
        impl::sub_byte_set<5>(u5, w, static_cast<uint8_t>(q));
    }
    for (int w = 0; w < 256; w++)
        ASSERT_EQ(static_cast<float>(
                          impl::uint5_t(impl::sub_byte_get<5>(u5, w))),
                static_cast<float>(ref[w]))
                << w;
}

TEST(test_sub_byte_layout, gguf_q6_k_to_s6) {
    uint8_t ql[128], qh[64];
    for (int i = 0; i < 128; i++)
        ql[i] = static_cast<uint8_t>(i * 73 + 5);
    for (int i = 0; i < 64; i++)
        qh[i] = static_cast<uint8_t>(i * 37 + 11);

    int ref[256];
    for (int n = 0; n < 2; n++) {
        const uint8_t *l_ = ql + 64 * n, *h_ = qh + 32 * n;
        int *y = ref + 128 * n;
        for (int l = 0; l < 32; ++l) {
            y[l + 0] = ((l_[l + 0] & 0xF) | (((h_[l] >> 0) & 3) << 4)) - 32;
            y[l + 32] = ((l_[l + 32] & 0xF) | (((h_[l] >> 2) & 3) << 4)) - 32;
            y[l + 64] = ((l_[l + 0] >> 4) | (((h_[l] >> 4) & 3) << 4)) - 32;
            y[l + 96] = ((l_[l + 32] >> 4) | (((h_[l] >> 6) & 3) << 4)) - 32;
        }
    }

    // Weight w = 128 * n + 32 * k + l: bits 0-3 in the low (k < 2) or high
    // nibble of ql[64 * n + 32 * (k % 2) + l], bits 4-5 in qh[32 * n + l] bits
    // 2 * k and 2 * k + 1; flipping bit 5 gives q - 32 in two's complement
    uint8_t s6[192];
    for (int w = 0; w < 256; w++) {
        const int n = w / 128, k = (w / 32) % 4, l = w % 32;
        const int q = ((ql[64 * n + 32 * (k % 2) + l] >> (4 * (k / 2))) & 0xF)
                | (((qh[32 * n + l] >> (2 * k)) & 3) << 4);
        impl::sub_byte_set<6>(s6, w, static_cast<uint8_t>(q ^ 0x20));
    }
    for (int w = 0; w < 256; w++)
        ASSERT_EQ(static_cast<float>(
                          impl::int6_t(impl::sub_byte_get<6>(s6, w))),
                static_cast<float>(ref[w]))
                << w;
}

} // namespace dnnl
