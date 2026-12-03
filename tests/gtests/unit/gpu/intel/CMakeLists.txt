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

# The NEO debug keys trigger the PVC WAR bug by forcing the round-robin thread
# arbitration policy. They are read by the Linux driver only.
if(UNIX)
    add_unit_test(gpu intel_pvc_war_wa
        ENVIRONMENT
            NEOReadDebugKeys=1
            OverrideThreadArbitrationPolicy=1
        FILTERS
            *test_regression_conv_pvc_war_t.*
        SOURCES
            ${DIR}/test_pvc_war_wa.cpp)
endif()
