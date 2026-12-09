#===============================================================================
# Copyright 2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#===============================================================================


set(DIR ${CMAKE_CURRENT_SOURCE_DIR})

add_unit_test(cpu dropout_philox
    FILTERS
        test_dropout_philox.*
    SOURCES
        ${DIR}/test_dropout_philox.cpp)

# Checking all format pairs takes too long for CI and sanitizer runs.
if(NOT DNNL_USE_CLANG_SANITIZER
        AND DNNL_TEST_SET_COVERAGE GREATER DNNL_TEST_SET_CI)
    add_unit_test(cpu reorder_formats
        FILTERS
            reorder_formats_test_t.*
        SOURCES
            ${DIR}/test_reorder_formats.cpp)
endif()

if(DNNL_TARGET_ARCH STREQUAL "X64")
    add_subdirectory(x64)
endif()
