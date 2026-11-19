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

#ifndef COMMON_SUB_BYTE_HPP
#define COMMON_SUB_BYTE_HPP

#include <cassert>
#include <cstdint>
#include <type_traits>

#include "c_types_map.hpp"

namespace dnnl {
namespace impl {

// Holds a `bits`-wide integer in the low bits of a byte, in two's complement
// when signed
template <int bits, bool is_signed>
struct sub_byte_int_t {
    static_assert(1 < bits && bits < 8, "unsupported sub-byte width");

    template <typename IntegerType,
            typename SFINAE = typename std::enable_if<
                    std::is_integral<IntegerType>::value>::type>
    constexpr sub_byte_int_t(IntegerType raw)
        : raw_bits_(static_cast<uint8_t>(raw)) {
#if __cplusplus >= 201402L
        assert(is_signed ? (-128 <= raw && raw <= 127)
                         : (0 <= raw && raw <= 255));
#endif
    }
    // Keeps the low bits of the integer part, like a narrowing conversion
    sub_byte_int_t(float val_f32) {
        const int v = is_signed ? static_cast<int8_t>(val_f32)
                                : static_cast<uint8_t>(val_f32);
        raw_bits_ = static_cast<uint8_t>(v & mask);
    }

    operator float() const {
        const int v = raw_bits_ & mask;
        return static_cast<float>(is_signed ? (v ^ sign_bit) - sign_bit : v);
    }

    uint8_t raw_bits_;

private:
    static constexpr int mask = (1 << bits) - 1;
    static constexpr int sign_bit = 1 << (bits - 1);
};

using uint2_t = sub_byte_int_t<2, false>;
using uint3_t = sub_byte_int_t<3, false>;
using uint4_t = sub_byte_int_t<4, false>;
using int4_t = sub_byte_int_t<4, true>;
using uint5_t = sub_byte_int_t<5, false>;
using int6_t = sub_byte_int_t<6, true>;

static_assert(sizeof(uint2_t) == 1, "uint2_t must be 1 byte");
static_assert(sizeof(uint3_t) == 1, "uint3_t must be 1 byte");
static_assert(sizeof(uint4_t) == 1, "uint4_t must be 1 byte");
static_assert(sizeof(int4_t) == 1, "int4_t must be 1 byte");
static_assert(sizeof(uint5_t) == 1, "uint5_t must be 1 byte");
static_assert(sizeof(int6_t) == 1, "int6_t must be 1 byte");

// Returns the element width in bits for sub-byte data types and 0 otherwise
constexpr int sub_byte_bits(data_type_t dt) {
    return dt == data_type::u2    ? 2
            : dt == data_type::u3 ? 3
            : (dt == data_type::s4 || dt == data_type::u4
                      || dt == data_type::f4_e2m1)
            ? 4
            : dt == data_type::u5 ? 5
            : dt == data_type::s6 ? 6
                                  : 0;
}

// Returns the number of elements in a storage unit, the smallest number of
// bytes that holds whole elements: 8 / gcd(bits, 8), e.g., 8 u3 elements in 3
// bytes, 8 u5 elements in 5 bytes and 4 s6 elements in 3 bytes
constexpr int sub_byte_nelems(int bits) {
    return bits > 0 ? 8 / (bits & -bits) : 1;
}

// Sub-byte elements are packed contiguously from the least significant bit:
// element `idx` occupies bits [idx * bits, (idx + 1) * bits) and may straddle
// two bytes, e.g., u3 elements 2 and 5:
//
//         bit7 bit6 bit5 bit4 bit3 bit2 bit1 bit0
// byte0   v2.1 v2.0 v1.2 v1.1 v1.0 v0.2 v0.1 v0.0
// byte1   v5.0 v4.2 v4.1 v4.0 v3.2 v3.1 v3.0 v2.2
// byte2   v7.2 v7.1 v7.0 v6.2 v6.1 v6.0 v5.2 v5.1

// Returns the raw bits of element `idx`
template <int bits>
uint8_t sub_byte_get(const uint8_t *base, int64_t idx) {
    static_assert(1 < bits && bits < 8, "unsupported sub-byte width");
    assert(idx >= 0);
    constexpr int mask = (1 << bits) - 1;
    const int64_t bit = idx * bits, byte = bit >> 3;
    const int sh = static_cast<int>(bit & 7);
    int v = base[byte] >> sh;
    if (sh + bits > 8) v |= base[byte + 1] << (8 - sh);
    return static_cast<uint8_t>(v & mask);
}

// Writes the low `bits` bits of `val` into element `idx`, keeping the other
// elements that share its bytes
template <int bits>
void sub_byte_set(uint8_t *base, int64_t idx, uint8_t val) {
    static_assert(1 < bits && bits < 8, "unsupported sub-byte width");
    assert(idx >= 0);
    constexpr int mask = (1 << bits) - 1;
    const int64_t bit = idx * bits, byte = bit >> 3;
    const int sh = static_cast<int>(bit & 7);
    const int v = val & mask;
    base[byte] = static_cast<uint8_t>((base[byte] & ~(mask << sh)) | (v << sh));
    if (sh + bits > 8) {
        const int lo = 8 - sh; // bits that went into the first byte
        base[byte + 1] = static_cast<uint8_t>(
                (base[byte + 1] & ~(mask >> lo)) | (v >> lo));
    }
}

} // namespace impl
} // namespace dnnl

#endif
