# Migrating oneDNN to C++20

## Summary

oneDNN is built as C++11 on Linux and macOS and as C++14 (the MSVC default) on
Windows. The SYCL and ZenDNN configurations are already C++17, and PyTorch,
OpenVINO, TensorFlow and XLA build oneDNN as C++20. Keeping C++11 costs
hand-written replacements for standard facilities, 46 `__cplusplus` checks in
26 files, and mixed-standard builds that are exposed to One Definition Rule
(ODR) violations.

This RFC proposes building the library, tests and examples as C++20 starting
from the next minor release. The C API stays C99, and the C++ API headers stay
C++11-compatible until v4.0.

## Decision

### Options

Under the [Toolchain policy](#toolchain-policy), C++17 and C++20 lead to the
same compiler minimums. The options differ only in the number of migrations
and in when the C++20-specific costs are paid.

**Option 1: C++17 first, C++20 later.**

- Cost: two build-requirement changes. Code written in between uses C++17
  forms and is rewritten later. Consumers, such as the OpenVINO GPU plugin,
  change their builds twice.
- Gain: GCC 9–10 and Clang 11–13 keep working longer, but only if the
  minimums are set below the policy. None of the inspected consumers or
  platforms use these compilers.
- Open: when the C++20 step happens (the next minor release at the
  earliest, the yearly toolchain review, or v4.0).

**Option 2 (recommended): C++20 directly.**

- Cost on top of C++17: fixing the
  [C++20 language changes](#language-behaviour-changes) for `-Werror`
  builds, moving SYCL device and host code to `-std=c++20`, and adding
  `-std=c++20` to the C++17 TensorFlow/XLA configurations.
- Gain: the C++20 [benefits](#benefits), one migration, and the same mode as
  the frameworks.

Rejected alternatives:

- **Status quo (C++11)** keeps the shims and the mixed-standard hazards and
  blocks GoogleTest updates.
- **C++14** brings little beyond `std::make_unique` and keeps the
  `optional`/`any` shims.
- **Build change in v4.0** delays all benefits with no compatibility gain,
  since a build requirement can change in a minor release.

### Impact on oneDNN requirements

Both options result in the same support matrix:

| Requirement | Today | Proposed |
|:--|:--|:--|
| Build standard | C++11 (C++14 on MSVC, C++17 with SYCL) | C++20 (C++17 for the first step of Option 1) |
| GCC | 8.0 | **11** |
| Clang | 11.0 | **14** |
| MSVC | 19.29 (VS 2019 16.10) | **19.30 (VS 2022)** |
| Intel oneAPI DPC++/C++ | per oneAPI release | **2024.2** |
| Apple Clang | not documented | **Xcode 13** |
| CMake | 3.13 | 3.13 |
| C++ API headers | C++11 | C++11; may use up to C++20 from v4.0 |
| C API | C99 | C99 |

There are no API or ABI changes, so under the oneDNN [versioning policy] the
change is allowed in a minor release.

Operating systems:

- This RFC doesn't change the list of supported operating systems: oneDNN
  binary distributions follow the oneAPI support matrix, including in 2027.0.
- Every supported platform has GCC 11 or newer as its system compiler,
  except SLES 15 (GCC 7). It needs the vendor-supported `gcc11`–`gcc13`
  packages, as it would for C++17. RHEL 8 (GCC 8.5) is not supported
  starting from oneAPI 2027.
- On Windows, oneAPI 2026 already supports only Visual Studio 2022 and 2026.

Consumers:

- PyTorch, OpenVINO CPU and TensorFlow/XLA already build oneDNN as C++20.
- The OpenVINO GPU plugin moves from C++11 to C++20 without changes; its own
  build already requires C++20.
- The C++17 TensorFlow/XLA Bazel configurations need `-std=c++20` on the
  oneDNN target.

### Questions for decision

1. Option 1 or Option 2? With Option 1, when does the C++20 step happen?
2. Is raising the minimums to GCC 11 and Clang 14 acceptable in a minor
   release? Are there users on GCC 9–10 or Clang 11–13, for example with
   aarch64 or RISC-V cross toolchains?

---

**TL;DR ends here.** The rest of the document is supporting information.

## Background

### Current state

| Location | Standard | Notes |
|:--|:--|:--|
| `CMakeLists.txt` | C++11 | UNIX/MINGW only, and only if `CMAKE_CXX_STANDARD` is undefined and SYCL is off. |
| MSVC | C++14 | Compiler default, no explicit flag. |
| SYCL builds | C++17 | DPC++ default; `cmake/host_compiler.cmake` passes it to the host compiler. |
| `src/cpu/CMakeLists.txt`, `src/cpu/x64/CMakeLists.txt` | C++17 | Private `cxx_std_17` for ZenDNN. |
| `cmake/ACL.cmake` | C++14 | Arm Compute Library builds. |
| `examples/CMakeLists.txt.in` | C++11 | The only check that public headers compile as C++11. |

Documented requirements:

- `README.md` and `doc/common_concepts/api.md`: C++11 (C API: C99).
- `doc/getting_started/build_options.md`: GCC 8.0, Clang 11.0 and MSVC 19.29
  as minimum DPC++ host compilers; GCC 11.2+ or Clang 14+ for ZenDNN.

### Ecosystem

| Project | Own build | How oneDNN is built |
|:--|:--|:--|
| OpenVINO | C++20 (enforces Clang 14, AppleClang 13, MSVC 19.28) | CPU: `add_subdirectory`, so **C++20**. GPU: `ExternalProject_Add`, oneDNN default (C++11). |
| PyTorch | C++20 (enforces GCC 11.3, Clang 16) | CPU: `add_subdirectory`, so **C++20**. XPU: `ExternalProject_Add` with `-std=c++20`. |
| TensorFlow | C++20; C++17 for Android, iOS, ROCm and SYCL | Bazel rules: the v3.14.1 target inherits **C++20**, the v3.7.3 target is pinned to C++17. |
| XLA | C++20, including SYCL | Same Bazel rules as TensorFlow. |
| Abseil, Protobuf, GoogleTest, LLVM | C++17 minimum | — |
| SYCL 2020 / DPC++ | C++17 | — |

Except for the OpenVINO GPU plugin and the C++17 TensorFlow configurations, no
major consumer builds oneDNN in a mode older than C++20. As a result, C++20
builds of oneDNN are tested mostly downstream.

Sources:
OpenVINO ([cxx_standard.cmake](https://github.com/openvinotoolkit/openvino/blob/995edc05176b09a730c8d1ea3cc0eaa2169200e9/cmake/developer_package/compile_flags/cxx_standard.cmake#L19-L57),
[intel_cpu thirdparty](https://github.com/openvinotoolkit/openvino/blob/8a56a2336508720f17e0c80d2c996f3de41a13d4/src/plugins/intel_cpu/thirdparty/CMakeLists.txt#L152)),
PyTorch ([CMakeLists.txt](https://github.com/pytorch/pytorch/blob/2435648a40bb95f272d7e44017135d07cebf01ce/CMakeLists.txt#L155-L196),
[FindMKLDNN.cmake](https://github.com/pytorch/pytorch/blob/0e0167be4dbadb3d8c87d3f8545f9966289c5cdf/cmake/Modules/FindMKLDNN.cmake#L69-L197)),
TensorFlow and XLA ([TF .bazelrc](https://github.com/tensorflow/tensorflow/blob/32dc091ec295a1e1c8522a25b93b6e951a7c47df/.bazelrc#L381-L514),
[XLA tensorflow.bazelrc](https://github.com/openxla/xla/blob/c15be0e15c7234e0a542f091be7551ed14f27ec1/tensorflow.bazelrc#L327-L424),
[mkldnn_v1.BUILD](https://github.com/openxla/xla/blob/main/third_party/mkl_dnn/mkldnn_v1.BUILD#L145-L147)),
[Abseil](https://github.com/abseil/abseil-cpp/blob/485cb766bb42c250bb0f66dbffff7b39f1c477d3/absl/base/policy_checks.h#L74-L82),
[Protobuf](https://github.com/protocolbuffers/protobuf/blob/e5bed28d750c106809c00ab179f56ed5826474b0/CMakeLists.txt#L17-L18),
[GoogleTest](https://github.com/google/googletest/blob/be8e93c4af1a74234d7d3e3bc2ff0bfa99443bd5/googletest/README.md#L125-L132),
[LLVM](https://github.com/llvm/llvm-project/blob/c64e484d0f8a6d196d95686dcdf4b87c542fb987/llvm/CMakeLists.txt#L85-L102),
[Google Foundational C++ Support Policy].

[Google Foundational C++ Support Policy]: https://opensource.google/documentation/policies/cplusplus-support

### Supported platforms

Default system compilers of the supported Linux platforms:

| OS | System GCC | GCC 11+ available |
|:--|:--|:--|
| RHEL 9 / Rocky 9 | 11.5 | yes (system) |
| RHEL 10 / Rocky 10 | 14.4 | yes (system) |
| SLES 15 SPx | 7 | `gcc11` to `gcc13` packages |
| Ubuntu 22.04 | 11 | yes (system) |
| Ubuntu 24.04 | 13.2 | yes (system) |
| Debian 12 | 12.2 | yes (system) |
| Amazon Linux 2023 | 11 | yes (system) |

SLES 15 can't use its system compiler for C++17 either, because C++17 needs
GCC 9.1.

### Toolchain policy

This RFC states the existing practice explicitly:

- The minimum GCC and Clang are the oldest default system compilers among
  the supported operating systems. Where a system compiler is older, a
  vendor-supported compiler on that system is required.
- The minimum MSVC is the oldest Visual Studio in Microsoft Mainstream
  Support.
- The minimums are reviewed yearly. A raise is announced one release in
  advance.

This matches the [Google Foundational C++ Support Policy] (GCC 11.2,
Clang 14, Visual Studio 2022).

### C++20 feature support

First compiler version with each C++20 feature that oneDNN is likely to use
([cppreference](https://en.cppreference.com/w/cpp/compiler_support/20)):

| Toolchain | Proposed minimum | Concepts | `<span>`, `<bit>` | `<ranges>` | `<format>` |
|:--|:--|:--|:--|:--|:--|
| GCC / libstdc++ | 11 | 10 | 10 | 10 | 13 |
| Clang / libc++ | 14 | 10 | 7 / 9 | 16 | 17 |
| MSVC | 19.30 | 19.23 | 19.26 | 19.29 | 19.29 |
| Intel oneAPI DPC++/C++ | 2024.2 | yes | yes | yes | yes |
| Apple Clang | Xcode 13 | yes | yes | — | — |

Features to avoid at these minimums, enforced in review and by `.clang-tidy`
where possible:

- `<format>`, modules, coroutines, `std::jthread`, `std::pmr`, parallel
  algorithms, calendar/time-zone `<chrono>` and floating-point `to_chars`;
- `<ranges>` views beyond simple algorithms (Clang before 16 fails with
  libstdc++);
- `consteval` beyond what the minimum-compiler CI job accepts;
- `std::source_location` directly. Use `utils::source_location` instead: it
  forwards to the standard one when available and uses `__builtin_FILE()`
  and `__builtin_LINE()` otherwise.

`<filesystem>` is allowed in tests and tools, but not in the library.

## Benefits

Migration is incremental: the initial change removes only the shims, and
everything else happens in normal development.

| Facility | Std | Replaces | Occurrences |
|:--|:--|:--|:--|
| `std::make_unique` | 14 | `utils::make_unique` | 320 |
| `std::optional`, `std::any` | 17 | `utils::optional_t`, `graph::utils::any_t` | ~60, 79 |
| `std::gcd`, `std::lcm` | 17 | `math::gcd`/`lcm` and a graph copy | 74 |
| Fold expressions | 17 | Recursive `utils::one_of`/`everyone_is` | 4000+ call sites, unchanged |
| `if constexpr`, `_v`/`_t` traits | 17 | `enable_if` overload pairs, `::value` | 267 `enable_if` |
| Nested namespaces | 17 | `namespace dnnl { namespace impl {` | ~2100 files |
| `[[maybe_unused]]`, `[[nodiscard]]` | 17 | `UNUSED`/`MAYBE_UNUSED`, manual `status_t` checks | 374 |
| `[=, this]` | 20 | `COMPAT_THIS_CAPTURE` | 262 |
| Concepts | 20 | Remaining `enable_if` constraints | — |
| Defaulted comparisons | 20 | Hand-written `operator==` | 26 guarded |
| `std::bit_cast`, `<bit>` | 20 | `utils::bit_cast`, builtins | 85 |
| `std::span`, designated initializers, `contains`/`starts_with` | 20 | Pointer-and-size pairs, positional init, `find() != end()` | — |
| `constexpr`/`consteval`, `utils::source_location` | 17/20 | Function-like macros that don't need the preprocessor | part of 2387 |

Macros that return from the caller (`CHECK`, `VCHECK_*`) or skip evaluating
their arguments (`VERROR`) stay macros.

Examples:

```cpp
// Before: two SFINAE overloads.
template <typename T, typename std::enable_if<std::is_integral<T>::value,
                              int>::type = 0>
T f(T x) { return x; }
template <typename T, typename std::enable_if<!std::is_integral<T>::value,
                              int>::type = 0>
T f(T x) { return -x; }

// After.
template <typename T>
T f(T x) {
    if constexpr (std::is_integral_v<T>) return x;
    else return -x;
}
```

```cpp
// Before.
struct tile_t {
    dim_t block;
    dim_t stride;
    bool operator==(const tile_t &other) const {
        return block == other.block && stride == other.stride;
    }
};

// After.
struct tile_t {
    dim_t block;
    dim_t stride;
    bool operator==(const tile_t &) const = default;
};
```

## Compatibility

| Area | Potential issue | Assessment |
|:--|:--|:--|
| C API and ABI | None: `extern "C"` symbols don't depend on the C++ standard. | No impact. The C++ API is header-only over the C API. |
| C++ API headers | C++17/20 constructs would break older consumers. | Headers stay C++11 and are tested. |
| `threadpool_iface` | `std::function`/`std::shared_ptr` layouts; `ASYNCHRONOUS` is an inline variable only since C++17. | Layouts don't depend on `-std` in libstdc++, libc++ or the MSVC STL. `ASYNCHRONOUS` is never ODR-used. No impact. |
| Internal symbols exported for tests | `noexcept` function types and `char8_t` mangle differently. | Not used in exported signatures; tests are rebuilt with the library. No impact. |
| libstdc++ C++20 types | Their ABI is experimental at GCC 11. | No C++20 library type crosses the library boundary. No impact. |
| Mixed-standard builds (ZenDNN) | ODR violations: `utils::optional_t`, `cpp_compat.hpp` and 26 `operator== = default` in `src/gpu/intel` differ per mode; aligned `new`/`delete` mismatch. | Exists today; the migration removes it. |

### Language behaviour changes

- `[=]` capturing `this` is deprecated: `COMPAT_THIS_CAPTURE` (262 uses)
  becomes `[=, this]`.
- Rewritten comparison operators can make asymmetric `operator==` overloads
  ambiguous.
- Arithmetic between different enumerations, or an enumeration and a
  floating-point type, and compound assignment to `volatile` are deprecated.
- A class with a user-declared constructor is no longer an aggregate (P1008).
- `throw()` (12 uses in the AMD and NVIDIA SYCL utilities) and
  `std::result_of`/`std::uncaught_exception` (only in `cpp_compat.hpp`) are
  removed.

C++17 changes (evaluation order, `std::byte`) are low-risk. The fixes are
mechanical: frameworks already compile oneDNN as C++20, and `src/gpu/intel`
is routinely built as C++20 in development. The first step is a `-Werror`
C++20 build on GCC, Clang and MSVC.

### Third-party code and parent projects

- Bundled dependencies already compile as C++20 in framework builds.
  Arm Compute Library as C++20 is *unverified*.
- Parent projects that set `CMAKE_CXX_STANDARD` below 20 and use
  `add_subdirectory` keep working, because oneDNN sets the standard per
  target (see [Build system](#build-system)).

## Implementation

### Build as C++20

- The library, tests, benchdnn and examples are built as C++20 on all
  platforms and with all runtimes, including SYCL device and host code.
- The ZenDNN `cxx_std_17` and ACL C++14 overrides and the `__cplusplus`
  fallbacks are removed.

### C++ API headers

- The headers in `include/oneapi/dnnl/` stay C++11-compatible, and CI keeps
  checking it (see [Testing](#testing)). The existing API is not rewritten
  with standard library analogues (`std::string_view`, `std::span`).
- Starting from v4.0, the headers may use features up to C++20. There is no
  `#error` check and no `INTERFACE` `cxx_std_20` on `DNNL::dnnl`. The lowest
  standard the headers compile with is tested and documented.
- The C API stays C99.

[versioning policy]: https://uxlfoundation.github.io/oneDNN/dev_guide_versioning.html

### Build system

- `CMakeLists.txt`:
  - default `CMAKE_CXX_STANDARD` to 20 on all platforms;
  - add `cxx_std_20` as a `PRIVATE` compile feature of the internal targets,
    so a lower parent `CMAKE_CXX_STANDARD` is raised for oneDNN only;
  - reject a lower `CMAKE_CXX_STANDARD` when oneDNN is the top-level project;
  - check the compiler against the minimums.
- `cmake/host_compiler.cmake`: `-std=c++20` for DPC++ and the host compiler.
- `cmake/platform.cmake`: pass `/std:c++20` on MSVC with CMake before
  3.20.4, which otherwise uses `/std:c++latest`.
- `cmake/ACL.cmake`, `src/cpu/CMakeLists.txt`, `src/cpu/x64/CMakeLists.txt`:
  drop the C++14 and C++17 overrides.
- `examples/CMakeLists.txt.in`: build as C++20.
- `.clang-tidy`: enable the matching `modernize-*` checks for new code.

### Documentation

- `README.md`, `doc/getting_started/build_options.md`: C++20 and the
  compiler minimums for all builds.
- `doc/common_concepts/api.md`: the C++ API requires C++11; from v4.0, the
  tested lowest standard.
- Release notes: announce the build-requirement change and the v4.0 header
  policy.

### Testing

- All CI configurations build as C++20; the matrix stays the same.
- A header-compatibility test compiles every public `.hpp` as C++11 and
  C++17 (GCC, Clang) and C++14 (MSVC). It replaces the implicit check done by
  `examples/` today.
- A CI job at the minimum compilers (GCC 11, Clang 14, MSVC 19.30).

### Execution plan

1. Release notes of the current minor release announce the change.
2. Build system and documentation changes, C++20 warning fixes,
   header-compatibility test and minimum-compiler CI job.
3. Removal of the shims and `__cplusplus` fallbacks in mechanical PRs.
4. Opportunistic modernization in normal development, guided by
   `.clang-tidy`.

### Implementation questions

1. Should the nested-namespace conversion (~2100 files) be done in one
   commit (listed in `.git-blame-ignore-revs`) or opportunistically?
2. Should `utils::source_location` report only the file base name in release
   builds, as `__FILE__` usage does today, or should build paths be stripped
   with `-ffile-prefix-map`?
