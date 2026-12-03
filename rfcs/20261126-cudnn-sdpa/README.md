# RFC: NVIDIA cuDNN implementation for the SDPA primitive

## Introduction

oneDNN implements scaled dot-product attention (SDPA) as an internal
primitive (`src/common/sdpa_pd.hpp`). The Graph API matches attention
patterns and turns them into this primitive
(`doc/graph_api/fusion_patterns/sdpa.md`). Implementations exist for Intel
GPUs only: `src/gpu/gpu_sdpa_list.cpp` registers
`intel::sdpa::micro_fwd_t` as the forward implementation.

On the NVIDIA backend the implementation list is therefore empty, and the
Graph API's Intel-only guard also prevents it from selecting the SDPA
primitive kernel. The attention pattern can still be partitioned, but
compilation selects a decomposed path with separate matmul, softmax and
matmul operations and materialized intermediates. Attention is a large part
of LLM inference time, so this is a visible gap for NVIDIA users of oneDNN.

This RFC proposes adding a forward-inference implementation built on the
cuDNN frontend graph API. It follows the pattern of the existing cuDNN
implementations in `src/gpu/nvidia` (convolution, matmul, softmax) and adds
no public API.

On NVIDIA B300 (sm_103), the fused Graph API f16 MHA partition had
per-case medians of 0.17 to 0.36 ms per attention call across the measured
decode and prefill cases (head size 128, `benchdnn --graph --mode=c`, warm
`ONEDNN_VERBOSE` partition times, median of five processes per case; CUDA
13.2, cuDNN 9.27.0, frontend 1.23.0). Individual runs spread wider than
these medians: one decode case (h2, KV 128) ranged from 0.153 to 1.798 ms.
These are absolute fused-path times; we do not use numbers from our
framework integration. The measurements used the proposed implementation on
a branch that also carries paged attention; this RFC branch contains the
document only.

## Proposal

### Scope of the first PR

- Forward inference only.
- f16 inputs and output, f32 accumulation, f32 or f16 attention scale.
- Mask types: none, buffer mask, top-left and bottom-right causal mask.
- Plain BHSD layouts; Q and output also accept BSHD.
- No backward, no quantized K/V, no paged KV, no fp8.

The SDPA primitive stays internal. No header under `include/oneapi/dnnl` is
changed, so there is no API or ABI impact.

### Placement and registration

New files:

- `src/gpu/nvidia/cudnn_sdpa.hpp`
- `src/gpu/nvidia/cudnn_sdpa.cpp`

An entry is added to `src/gpu/gpu_sdpa_list.cpp`. Registration is
conditional on the build gate in addition to the vendor guard:

```cpp
#if DNNL_GPU_VENDOR == DNNL_VENDOR_NVIDIA && defined(DNNL_CUDNN_SDPA_ENABLED)
#include "gpu/nvidia/cudnn_sdpa.hpp"
#endif
...
#if defined(DNNL_CUDNN_SDPA_ENABLED)
        GPU_INSTANCE_NVIDIA(nvidia::cudnn_sdpa_fwd_t)
#endif
```

When `DNNL_CUDNN_SDPA_ENABLED` is undefined (for example, without suitable
frontend headers), the registration is compiled out: the implementation is
not selectable, not merely rejected at dispatch time.
When enabled, the descriptor name is `cuda:cudnn:sdpa`, visible in verbose
output and selectable by `--impl` in benchdnn.

### Supported configurations

| Area | Scope |
|---|---|
| Propagation | forward inference |
| Data types | f16 for Q, K, V and output; f16 or f32 scale; f16 or f32 mask |
| Accumulation | f32 for the KQ and VS matmuls |
| Masks | none, buffer mask, top-left and bottom-right causal |
| Layouts | plain BHSD; Q and output also accept BSHD |
| Head size | multiple of 8, at most 256 |
| Strides | outer dimension strides are multiples of 8 |
| GQA | query heads divisible by KV heads |
| Quantization | none; K/V scales and zero points are rejected |
| Runtime arguments | some runtime dimensions are accepted; head size and KV head count must be known when creating the descriptor. Concrete layouts and strides are checked at execution; runtime-stride support is not claimed separately |
| Hardware | compute capability major version at least 8 |

The table lists implementation acceptance conditions, not a validation
matrix. Unsupported descriptors return `status::unimplemented` from
`pd_t::init()`; invalid concrete runtime descriptors may instead be rejected
at execution.

### Execution model

On an in-order SYCL stream a host task is a barrier: it waits for the
preceding device work and blocks the work that follows it. Using a host task
for each SDPA execution can therefore serialize host submission and device
execution. The direct path issues CUDA calls without one when the queue is
in-order and the required arguments have USM device pointers. Before any cuDNN
work reads an input it waits for the incoming dependency events on the native
stream (`cuStreamWaitEvent`), so producers on other queues complete first, and
after that work it publishes one SYCL barrier event
(`ext_oneapi_submit_barrier`) for interop consumers. The wait is device-side
when the dependency event exposes a native handle; if it does not, the
implementation falls back to waiting on the host, which blocks the CPU (see
below). Neither of these two dependency-handling paths inserts a SYCL host
task. The `interop_task` path is used for non-USM arguments and out-of-order
queues and takes its dependencies and completion event from the SYCL interop
API.

The table below is the contract of the proposed implementation and the tests
that exercise it. The source change is not part of this RFC PR; the GPU and
result of each run are summarized under "Testing".

| Path | Guarantee | Covered by |
|---|---|---|
| In-order queue, required arguments in USM | Incoming dependency events complete before cuDNN reads inputs; one published barrier event completes after the CUDA work | Tests on sm_80 (A100) and sm_103 (B300) that poison the arguments on the primitive's own stream, restore them from a slow producer on another queue through an explicit event, and read the result back through the published event on a third queue |
| Non-USM arguments or out-of-order queue | The `interop_task` path honors incoming SYCL dependency events and exposes a completion event after the cuDNN work | The same dependency tests with interop buffers and on an out-of-order queue, on sm_80 (A100) and sm_103 (B300) |
| Multiple streams | The shared cuDNN graph and staging buffers are not reused until earlier work on another stream completes; unrelated external streams are not implicitly ordered | Two interleaved streams with distinct inputs, scales and outputs, with event chaining and result checks, on sm_80 (A100) and sm_103 (B300). The selected plan requires no workspace, so separation of user scratchpads is not exercised by this test |

If a stream exposes no native event handle, the implementation falls back to
waiting on the host; that branch is not exercised by these tests.

### KV staging and graph caching

The cuDNN graph is built for a padded KV extent, so one graph serves multiple
executions with different KV lengths that fit the same padding bucket; the
extent is rounded up to a fixed bucket of 64 in the current implementation.
For eligible single-query decode on the direct USM path (compatible f16 K/V
alignment and strides), one SYCL kernel stages K/V, the mask when needed, and
`seq_len`; otherwise, the implementation keeps a CUDA copy path for staging.

Within an engine, cuDNN graphs are cached and reused by SDPA primitives with
matching graph-cache keys. The key covers the layouts, the mask shape and
type, the scale type, the mask and causal flags, and the padded KV extent, so
unrelated descriptors do not share a graph. When the cached graph uses a
padded mask buffer, the mask is restaged on each execution; reusing the same
tensor address does not skip staging because its contents may change.

### Build-time controls

- cuDNN 9.27.0 or later.
- cuDNN frontend headers 1.23 or later. The frontend is header-only, so it
  adds no runtime library dependency.
- One translation unit needs CUDA device code and therefore
  `-fsycl-targets=nvptx64-nvidia-cuda`.

The current build detects the frontend headers and the cuDNN version and
compiles the implementation out when either is missing or too old, so the
NVIDIA backend keeps its cuDNN 7.6 minimum and is built without this
optional implementation against older cuDNN. The device-code flag is applied
to the translation unit that needs it rather than the whole directory.

The exact mechanism (a CMake option, automatic detection, or both) is an
open question below.

### Runtime controls

The proposed implementation does not introduce runtime environment
variables. The tunables (graph cache, padding extent, bucket size) are
compile-time constants. A diagnostic switch can be added later with
documentation in `src/gpu/nvidia/README.md`.

### Fallback

The proposal also extends the Graph API SDPA kernel guard from Intel-only to
Intel and NVIDIA. AMD and generic builds keep the current behavior: the kernel
reports `unimplemented` and the partition uses the decomposition. In
`sdp_base_t::compile_impl`, if the primitive kernel fails to compile, the
Graph API tries the decomposition and then the remaining compile-time
candidates. This does not provide automatic fallback from errors in cuDNN
execution. The guard comparison and the per-GPU results are listed under
"Testing".

### Changes to the common SDPA code

Two small fixes to the common SDPA code are needed and will be submitted
separately:

- a null check in `sdpa_primitive_desc_create()` before the descriptor is
  dereferenced;
- an `ndims >= 2` check in `sdpa_desc_check()`, which currently computes
  `ndims - 2` without a lower bound.

We intentionally do not add NVIDIA-specific constraints to the
backend-independent SDPA descriptor validation
(`src/common/sdpa_utils.hpp`). `kq_attr` and `vs_attr` carry the attributes of
the two matmuls inside SDPA, including K/V scales and zero points. The NVIDIA
implementation rejects the attributes it cannot represent in `pd_t::init()`;
imposing the same limits in the common validation would also reject the K/V
quantization that other backends support.

### Testing

- benchdnn: `--sdpa --impl=cuda:cudnn:sdpa`, correctness and performance,
  including the shapes in `tests/benchdnn/inputs/sdpa`.
- Graph API: the MHA cases under
  `tests/benchdnn/inputs/graph/complex_fusion/mha`, including the fused
  path, and the 5-D GQA graphs with shape and data-type rewrites.
- Dependency contract: xpu tests for explicit incoming and outgoing events,
  interop buffers, an out-of-order queue, and two interleaved streams.
- Intel GPU regression: the MHA and SDPA benchdnn cases, with and without the
  guard change.
- Unit tests for descriptor rejection and for the numerical results of the
  supported configurations.

Validation coverage already obtained, by GPU:

| Area | GPU |
|---|---|
| SDPA gtests (29 of 31 cases, 2 skipped by design), benchdnn SDPA, Graph API MHA case | sm_80 (A100) and sm_103 (B300) |
| Whole SDPA gtest binary (36 cases: 34 passed, 2 skipped by design), including the five dependency-contract tests (incoming events, interop buffers, out-of-order queue, two interleaved streams, chained decode) | sm_80 (A100) and sm_103 (B300) |
| benchdnn SDPA and Graph API MHA fused | sm_80 (A100) |
| Attention-only 5-D Graph API GQA: query/KV head configurations of LLaMA-3-8B (32/8) and Qwen2-7B (28/4), decode and prefill, f32 buffer mask; the fused path matches the reference within the test tolerances | sm_103 (B300) |
| Guard change: Graph API forward cases with and without the change | Intel Arc Pro B70 |
| GENERIC: changed translation unit compiles with the GENERIC vendor header (no runtime) | compile only |

The 5-D Graph API GQA results are B300 only. The dependency-contract tests
ran on both GPUs.

`tests/gtests/internals/test_sdpa.cpp` is owned by the Intel GPU team. We
would prefer a separate file for NVIDIA-specific cases, and can move the
generic descriptor tests into the shared file if that is preferred.

### Alternatives considered

**Do nothing.** Attention stays unfused on NVIDIA. This describes the
pre-proposal path.

**A generic SYCL SDPA kernel** under `src/gpu/generic/sycl`. It would need
no new dependency and would also work on other vendors, but it duplicates
a large amount of attention kernel work that cuDNN already provides.

**Calling cuDNN from the framework.** This is what our integration does
today. It works, but every consumer has to reimplement the dispatch, the
graph caching and the KV padding, and oneDNN users get no benefit.

**Extending the Graph API pattern to existing operations.** The pattern
already exists and works on other backends. The gap is the primitive
implementation, not the pattern.

### Execution plan

1. Implementation PR, split into commits:
   - common SDPA input-validation fixes (null descriptor and `ndims >= 2`);
   - add the implementation and register it;
   - issue CUDA directly from USM arguments instead of a host task;
   - honor incoming dependencies on the direct path and cover the contract
     with tests;
   - use one staging kernel for eligible decode cases, retain the copy path,
     and enable device code;
   - extend the Graph API SDPA kernel to Intel and NVIDIA, leaving AMD and
     generic builds unchanged;
   - update `src/gpu/nvidia/README.md`;
   - add descriptor and numerical tests.
2. Out of scope for this proposal: backward, quantized K/V, paged KV, bf16,
   and f32 Q/K/V/output data types. The f32 accumulation and the f32 or f16
   attention scale and mask described above remain in scope.

## User Experience Impact

### Limitations related to OS, compiler and tool versions

- Linux only, as for the rest of the NVIDIA backend.
- DPC++ with CUDA support, with device code generation enabled.
- cuDNN 9.27.0 or later is checked at build time, and again at primitive
  creation against the cuDNN loaded at run time. The minimums are the
  versions used by the cited gtests, benchdnn and Graph API validation on
  both sm_80 and sm_103; older versions are not claimed.
- cuDNN frontend headers 1.23 or later are required at build time, the
  version used by the cited tests.
- The compute capability acceptance check is major version at least 8;
  actual tests cited here were on sm_80 and sm_103 only.

### Additional dependencies

The frontend is header-only, so the runtime artifact set does not change.
The build gains a header dependency that is not shipped by cuDNN itself.

### Binary size impact

Measured on a branch that contains this implementation and no paged
attention, so the build gate isolates it. Enabling the implementation grows
`libdnnl.so.3.16` by 2,920,480 bytes unstripped and 2,531,456 bytes after
`strip --strip-unneeded` (5.51%), on one pair of Release builds. The
device-code bundle grows by 23,472 bytes; the rest is host code and data,
dominated by the inlined cuDNN frontend templates. The size impact on the
OpenVINO GPU plugin, which links oneDNN statically, has not been measured.

### Scope limits

- For a non-inverted, device-resident f32 attention scale, the value is
  copied on the stream without host-side finiteness validation; a NaN or
  infinite value may reach the cuDNN graph. Host-accessible scalars, f16
  scales and inverted scales are read and checked for non-finite values
  (and for zero when inverted).
- bf16 inputs are not supported by this implementation. The descriptor
  returns `status::unimplemented`; Graph API compilation may select another
  kernel, but success for those graphs has not been established.
- Backward attention is outside this proposal, so the Intel-only guard in
  `src/graph/backend/dnnl/kernels/sdp_bwd_primitive.cpp` is kept.
- GQA works through the Graph API only with the 5-D graph form: a 4-D graph
  with StaticReshape cannot be reparameterized with `--in-shapes` (compile
  failure), and an implicit causal mask expressed with GenIndex/Select stops
  at primitive creation.

## Open Questions

### Decisions requested from maintainers

We seek RFC approval before opening an implementation PR, particularly for:

1. Extending the Graph API SDPA kernel selection to Intel and NVIDIA, with
   AMD and generic builds unchanged.
2. Frontend-header detection/build controls and the per-translation-unit
   CUDA device-code requirement.
3. The direct CUDA launch and SYCL event contract described under "Execution
   model": incoming dependencies waited for on the native stream, one
   published barrier event, and the `interop_task` path for non-USM arguments
   and out-of-order queues.
4. The initial f16-only scope, test placement, and including the two generic
   SDPA validation fixes in the implementation PR.
