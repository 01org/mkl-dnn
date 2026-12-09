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

#include "matmul/matmul.hpp"
#include "self/self.hpp"

namespace self {

static int check_parse_desc() {
    prb_vdims_t concise;
    SELF_CHECK_EQ(matmul::parse_desc(concise, "8x16x32"), OK);
    prb_vdims_t canonical;
    SELF_CHECK_EQ(matmul::parse_desc(canonical, "8x32:32x16"), OK);
    SELF_CHECK_EQ(concise.vdims == canonical.vdims, true);

    prb_vdims_t batched_concise;
    SELF_CHECK_EQ(matmul::parse_desc(batched_concise, "2x3x8x16x32_ntest"), OK);
    prb_vdims_t batched_canonical;
    SELF_CHECK_EQ(
            matmul::parse_desc(batched_canonical, "2x3x8x32:2x3x32x16_ntest"),
            OK);
    SELF_CHECK_EQ(batched_concise.vdims == batched_canonical.vdims, true);
    SELF_CHECK_EQ(batched_concise.name == "test", true);
    SELF_CHECK_EQ(batched_canonical.name == "test", true);

    prb_vdims_t invalid;
    SELF_CHECK_EQ(matmul::parse_desc(invalid, "64x32"), FAIL);

    return OK;
}

void matmul() {
    RUN(check_parse_desc());
}

} // namespace self
