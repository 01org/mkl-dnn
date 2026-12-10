# Proposal for a severity-based level scheme for verbose mode

## Introduction
oneDNN verbose mode is controlled with a set of library-specific flags
(`error`, `warn`, `check`, `profile`, `dispatch`, `debuginfo`, `all`) that
describe oneDNN internals rather than how important a message is.
Common logging frameworks such as spdlog instead use a standard ordered set of
severity levels (`trace`, `debug`, `info`, `warn`, `error`, `critical`), and
users already know how these levels behave.
oneDNN already maps its flags to these levels internally for the experimental
logging feature, but the mapping is not visible to users and is not fully
consistent.
This RFC proposes accepting the standard severity levels in `ONEDNN_VERBOSE`
so that verbose mode is easier to use and matches other logging tools.
The change must keep existing `ONEDNN_VERBOSE` values and the
`dnnl_set_verbose()` API working, and version any change to the verbose
output format so that existing parsers can be updated.
The main challenges are that some level names (`error`, `trace`) already exist
as flags with a different meaning, and that today's flags can be combined
freely while severity levels are ordered.
The following sections describe these problems, the options for solving them,
and the proposed implementation.

## Considerations and Objectives
The main concern is compatibility with the values `ONEDNN_VERBOSE` already
accepts. There are currently two sets of flags, and both are handled by the
same parser and can be used together:

1. Legacy numeric flags: `ONEDNN_VERBOSE=<0|1|2>`. `0` disables verbose
   output, `1` enables execution profiling, and `2` enables creation and
   execution profiling. Both `1` and `2` also enable `error` and `warn`.
2. Named flags:
   `ONEDNN_VERBOSE=<none|error|warn|check|profile|dispatch|all|debuginfo=<level>>`.
   Each flag enables one kind of message, and flags can be combined, for
   example `ONEDNN_VERBOSE=profile,dispatch`.

This RFC introduces a third set of flags based on standard logging severity
levels:

3. Severity levels: `ONEDNN_VERBOSE=<critical|error|warning|info|debug|trace>`.

With these levels, users can control verbose output with the same terms used
by common logging frameworks.

The new severity levels must work alongside the existing numeric and named
flags without changing what the existing flags do.

To decide which messages each severity level covers, this RFC uses the
spdlog levels as a reference, together with the mapping from named flags to
spdlog levels that the experimental logging feature
(`ONEDNN_EXPERIMENTAL_LOGGING`) already uses:

| spdlog level | Named flags (experimental logging)         | Severity level |
|:-------------|:-------------------------------------------|:---------------|
| `trace`      | `all`, `trace`*                            | `trace`        |
| `debug`      | `debuginfo=<level>`                        | `debug`        |
| `info`       | `profile`, `dispatch`, `check`             | `info`         |
| `warn`       | `warn`                                     | `warning`      |
| `err`        | `check`                                    | `error`        |
| `critical`   | `error`                                    | `critical`     |
| `off`        | `none`                                     | `none`         |

[*trace]: `trace` is a new combinable flag proposed in [#6527] and [#6530]
    that marks the start and end of primitive creation and execution.

The experimental logging feature is not part of the public API, so this
mapping can be changed if that makes the new levels more consistent (see
[Proposal 3](#proposal-3-severity-option-in-onednn_verbose-recommended)).

Taken as-is, this mapping conflicts with the existing named flags in two
places, because the same name would mean two different things:

- **`error`:** the named flag `error` turns on only the most severe
  messages, which this mapping places at `critical`. The severity level
  `error` would instead also turn on execution-time `check` messages. The
  meaning of `ONEDNN_VERBOSE=error` would then depend on which set of flags
  it is read as.
- **`trace`:** in [#6530] `trace` is a combinable flag that adds start and
  end markers. In common logging frameworks `trace` is the most verbose
  level and turns on all output, which corresponds to the named flag `all`.

There is also a difference in how the two sets behave. Named flags are
independent and can be combined in any way, for example `dispatch` without
`profile`. Severity levels are ordered, so each level also turns on
everything more severe than it.

The [Proposals](#proposals) section describes different ways to resolve
these conflicts.

[#6527]: https://github.com/uxlfoundation/oneDNN/pull/6527
[#6530]: https://github.com/uxlfoundation/oneDNN/pull/6530
[#2692]: https://github.com/uxlfoundation/oneDNN/pull/2692
[#6776]: https://github.com/uxlfoundation/oneDNN/pull/6776

The proposed implementation should cover the following items:

- **Parse the severity levels.** Extend the `ONEDNN_VERBOSE` parser to
      accept `critical`, `error`, `warning`, `info`, `debug` and `trace`. Each
      level is converted once, at initialization, into the same internal flag
      bitmask that the named flags use, so the checks in the library hot paths
      do not change.
- **Define the level-to-flag mapping.** Document which named flags each
      severity level turns on. Because levels are ordered, each level also
      includes everything more severe than it.
- **Resolve the name conflicts.** Decide how `error` and `trace` are
      interpreted, following the chosen proposal.
- **Define how the sets combine.** Specify the result when severity levels
      are mixed with numeric or named flags (for example `warning,dispatch`) and
      with `filter=<regex>`. Keep `error` as the default when `ONEDNN_VERBOSE` is
      not set.
- **Decide the output format.** Choose whether verbose output shows the
      severity level, and whether the format version tag changes. The options
      are described in [Implementation](#implementation).
- **Update the verbose converter.** If the output format changes, add a
      parser for the new format to `scripts/verbose_converter` while keeping the
      `v0` and `v1` parsers.
- **Keep feature behavior the same.** Make sure each level turns on the same
      behavior as the matching named flags, including profiling timers and
      creation/execution checks.
- **Define how `debuginfo` is handled.** Decide how developer debug output
      relates to the severity levels.
- **Update documentation and tests.** Update the verbose mode and
      experimental logging documentation, and add tests for parsing the new
      levels and for mixing them with existing flags.

## Proposals

### Proposal 1: Separate severity level variable (not recommended)

Add a new environment variable, `ONEDNN_SEVERITY_LEVEL`, that accepts only the
severity levels. `ONEDNN_VERBOSE` keeps its current values and meaning.

```
ONEDNN_SEVERITY_LEVEL=error ./app                           # severity level `error`
ONEDNN_VERBOSE=error ./app                                  # named flag `error`
ONEDNN_SEVERITY_LEVEL=warning ONEDNN_VERBOSE=dispatch ./app # level plus a named flag
```

Pros:
- The standard level names are used without changes.
- `ONEDNN_VERBOSE` and its existing users are not affected.
- Severity and message kind are controlled separately, which is how many
  logging frameworks work. Options such as `filter=<regex>` stay in
  `ONEDNN_VERBOSE` and apply to both.

Cons:
- Verbose mode is controlled by two separate variables, so its state is
  split and harder to understand. This is the main reason this option is not
  recommended.
- Adds another environment variable that users need to learn.
- When both variables are set, a precedence rule is needed, for example
  taking the union of the enabled messages or letting one override the
  other.

### Proposal 2: Prefixed severity levels (not recommended)

Give the severity levels a prefix so they never clash with the named flags,
for example `xcritical`, `xerror`, `xwarning`, `xinfo`, `xdebug` and `xtrace`.

```
ONEDNN_VERBOSE=xerror ./app            # severity level `error`
ONEDNN_VERBOSE=xwarning,dispatch ./app # severity level mixed with a named flag
```

Pros:
- No ambiguity and no extra control.
- Severity levels and named flags can be mixed in one setting.

Cons:
- The names are not the standard ones, which defeats the main goal of this
  RFC.

### Proposal 3: `severity=` option in `ONEDNN_VERBOSE` (recommended)

Add a `severity=<level>` option to `ONEDNN_VERBOSE`, in the same way as the
existing `filter=` option:

```
ONEDNN_VERBOSE=<none|error|warn|check|profile|dispatch|trace|all|debuginfo=<level>>,filter=<regex>,severity=<off|critical|error|warning|info|debug|trace>
```

`severity=` is optional. When it is not set, verbose mode prints only the
messages for the named flags, as it does today. When it is set, it enables
every flag at that level and at every more severe level. For example,
`severity=info` enables `profile_create`, `warn`, `check` and `error`.

`severity=` is cumulative with the named flags: the enabled messages are the
union of the flags enabled by `severity=` and the named flags.

- A named flag at a more verbose level than `severity=` adds its messages.
  For example, `dispatch,severity=info` prints the `info` level and above,
  plus `dispatch` messages.
- A named flag at the same or a more severe level is already included and
  has no extra effect. For example, `warn,severity=info` is the same as
  `severity=info`.

The following rules also apply:

- `filter=<regex>` applies to all output, whether it is enabled by
  `severity=` or by a named flag.
- `none` (or `0`) clears everything given before it in the list, including
  `severity=`, as it does for named flags today.
- `severity=off` enables nothing by itself, so `dispatch,severity=off` prints
  only `dispatch` and the default `error` messages.
- `error` stays enabled by default unless `none` is given.
- If `severity=` is given more than once, the levels are combined like named
  flags, so the most verbose recognized level applies. Unrecognized levels
  are ignored.

Each named flag is assigned a severity level. The experimental logging
feature is not part of the public API, so its current mapping is changed to
match this table:

| `ONEDNN_VERBOSE value`    | Description                                          | Severity   |
|:--------------------------|:-----------------------------------------------------|:-----------|
| `none`                    | no messages printed                                  | `off`      |
| **`error`**               | **error messages (default)**                         | `critical` |
| `check`                   | primitive creation and execution check information   | `error`    |
| `warn`                    | warning messages                                     | `warning`  |
| `profile_create`          | primitive creation timings                           | `info`     |
| `profile_exec`            | primitive execution timings                          | `debug`    |
| `profile`                 | primitive creation and execution timings             | `debug`    |
| `profile_externals`       | timings for external libraries                       | `debug`    |
| `dispatch`                | primitive dispatching information                    | `debug`    |
| `trace`                   | primitive creation and execution trace markers       | `trace`    |
| `all`                     | all flags above except `none`                        | `trace`    |

`debuginfo=<level>` is not part of this mapping. The main audience for
`severity=` is users debugging or profiling their applications, while
`debuginfo` is developer output whose levels do not correspond to a single
severity. `severity=` alone never enables `debuginfo` output (see
[Debug information](#debug-information-debuginfo)).

The profiling flags are split by cost:

- `profile_create` is at `info`. It only times primitive creation, prints
  once per creation and does not synchronize the stream. It also reports
  which primitives and implementations are created and whether they hit the
  cache, which is useful in routine runs.
- `profile_exec` and `profile_externals` are at `debug`. They add a stream
  wait around every execution when the asynchronous verbose profiler is not
  available, and print a line per call. Per-call execution timings are
  diagnostic output, used when investigating performance.

This keeps `info` low-overhead, in line with how `info` is used in common
logging frameworks.

The legacy values `0`, `1` and `2` do not map to a single severity level,
because `1` and `2` combine `error`, `warn` and profiling. They keep their
current meaning.

```
ONEDNN_VERBOSE=severity=warning ./app   # same as ONEDNN_VERBOSE=error,check,warn
ONEDNN_VERBOSE=severity=info ./app      # adds profile_create
ONEDNN_VERBOSE=severity=debug ./app     # adds profile_exec, profile_externals and dispatch
ONEDNN_VERBOSE=severity=trace ./app     # all user-facing flags, without debuginfo

ONEDNN_VERBOSE=dispatch,severity=info ./app          # info and above, plus dispatch
ONEDNN_VERBOSE=profile_exec,severity=warning ./app   # warning and above, plus profile_exec
ONEDNN_VERBOSE=severity=info,filter=matmul ./app     # info and above, matmul only
```

Pros:
- No name clash: `error` and `severity=error` are different values, and so
  are `trace` and `severity=trace`.
- A single variable controls verbose mode.
- Uses the existing `key=value` syntax of `filter=` and `debuginfo=`.
- Existing `ONEDNN_VERBOSE` values keep their meaning.
- The standard level names are used without changes.
- Named flags can still add specific messages on top of a level, and
  `filter=` works with both.
- Internally, `severity=` and the named flags combine into the same flag
  bitmask, so the checks in the library hot paths do not change.
- The experimental logger threshold can be set directly from `severity=`.

Cons:
- `ONEDNN_VERBOSE=severity=info` is longer than a plain level name.
- Named flags that are already covered by `severity=` have no effect, and
  users may not notice that they are redundant.

## Implementation

This section describes how Proposal 3 addresses each item from
[Considerations and Objectives](#considerations-and-objectives).

### Relation to the `trace` verbose flag

[#6530] is intended to land first, and this RFC builds on it. [#6530] adds the
`create_trace` and `exec_trace` flags using the existing infrastructure:

- It adds the trace flags to the experimental logger map and raises the
  string-based logger threshold to spdlog `trace` when they are set.
- It updates the verbose converter to recognize `create:trace` and
  `exec:trace` records and exclude them from timing samples.

This RFC then replaces the logger map and the string-based threshold with the
per-kind severity mapping and the bitmask-based threshold described below,
and assigns the trace flags to the `trace` severity level.

### Severity level parsing

`severity=<level>` is parsed in `get_verbose()` in the same loop that already
handles the named flags, `debuginfo=` and `filter=`. The level is converted
once, at initialization, into a flag bitmask and combined with the named
flags:

```cpp
auto update_kind = [&](const std::string &s, int &k) {
    // ... existing named and numeric flags
    if (s.rfind("severity=", 0) == 0) {
        const auto severity = severity_t::from_str(s.substr(9));
        if (severity != severity_t::undef)
            k |= severity_t::to_verbose_flags(severity);
    }
};
```

If no recognized level is given, the verbose header reports that the
severity level is not recognized and is not applied, in the same way as an
ill-formed `filter=`.

### Level-to-flag mapping

The levels are ordered from least to most verbose: `off`, `critical`,
`error`, `warning`, `info`, `debug`, `trace`. Each level is defined as the
previous level plus its own flags:

| Severity   | Flags enabled                                                  |
|:-----------|:---------------------------------------------------------------|
| `off`      | `none`                                                         |
| `critical` | `error`                                                        |
| `error`    | `critical` + `check`                                           |
| `warning`  | `error` + `warn`                                               |
| `info`     | `warning` + `profile_create`                                   |
| `debug`    | `info` + `profile_exec`, `profile_externals`, `dispatch`       |
| `trace`    | `debug` + `create_trace`, `exec_trace`                         |

These are stored as constants next to the existing `level1` and `level2`
values in `verbose_t`. Each level lists its flags explicitly, so a new flag is
not enabled by any severity level until it is assigned one.

### Name conflict resolution

Severity levels are only accepted after `severity=`, so they never share a
token with a named flag:

- `error` keeps its current meaning, and `severity=error` is a separate value.
- The `trace` flag from [#6530] stays a named flag at the `trace` level, so
  the parser does not require it to be renamed. `severity=trace` enables it
  together with all other flags. The difference is documented explicitly.

### Flag combination rules

The severity flags are OR-ed into the same bitmask as the named flags, so the
result is their union and named flags can only add messages:

- `filter=` is already stored separately from the message flags and checked
  in `get_verbose()`, so it applies to output from both.
- The severity flags never include the `debuginfo` bits, so the
  `debuginfo` level is only set by `debuginfo=<level>` or `all`.
- The legacy values `0`, `1` and `2` set the same flags as today and are
  combined in the same way.

### Experimental logger update

The mapping from message kind to spdlog level in `verbose_printf_impl()` is
changed to match the Proposal 3 table. The map lookup with `.at(kind)` is
replaced by a per-kind severity function with a default case, so a kind
without an explicit mapping is logged at `info` instead of throwing:

| Message kind                                                        | spdlog level |
|:--------------------------------------------------------------------|:-------------|
| `error`                                                             | `critical`   |
| `create_check`, `exec_check`                                        | `err`        |
| `warn`                                                              | `warn`       |
| `create_profile`                                                    | `info`       |
| `exec_profile`, `profile_externals`, `create_dispatch`, `debuginfo` | `debug`      |
| `create_trace`, `exec_trace`                                        | `trace`      |
| any other kind                                                      | `info`       |

The logger threshold is no longer found by searching the `ONEDNN_VERBOSE`
string. It is set to the most verbose level that has any flag enabled in the
final bitmask. Every message enabled by the bitmask then passes the
threshold, which fixes creation-time `check` messages being dropped from the
logfile. The same threshold is applied when the flags are changed with
`dnnl_set_verbose()`, so both entry points set the same threshold for the
same flags.

Header lines and other messages without a specific kind currently use
`create_check` as their default kind, which maps to `error` with the new
mapping. They are changed to use `verbose_t::none`, which maps to `info`, and
keep the same condition for printing the header.

### Output format

The verbose output version is bumped to `v2`, and the severity level of each
message is added as a separate field after the version:

```
onednn_verbose,v2,info,primitive,create:cache_miss,cpu,matmul,<descriptor>,4.23096
onednn_verbose,v2,debug,primitive,create:dispatch,brgemm_matmul,datatype configuration not supported on this isa,src/cpu/x64/matmul/brgemm_matmul_utils.cpp:2273
onednn_verbose,v2,debug,primitive,exec,cpu,matmul,<descriptor>,15.239
```

The field follows the per-kind mapping from
[Experimental logger update](#experimental-logger-update), so the console
output and the logfile use the same level for each message. The rest of the
line has the same format as `v1`.

The following alternatives were considered:

- Keep the `v1` format and use the severity level only to select messages.
  Existing parsers keep working, but the level of a message is not visible in
  the console output.
- Prefix the operation field with the level. The number of fields stays the
  same, but one field holds two kinds of information.
  ```
  onednn_verbose,v2,primitive,debug:create:dispatch,brgemm_matmul,...
  onednn_verbose,v2,primitive,debug:exec,cpu,matmul,<descriptor>,15.239
  ```

### Verbose converter update

`scripts/verbose_converter` registers a `v2` parser that skips the severity
field after the version and otherwise reuses the `v1` parser. The `v0` and
`v1` parsers are kept. The `create:trace` and `exec:trace` records printed
with `severity=trace` are handled by the converter changes from [#6530]. The
converter test script (`tests/benchdnn_test.py`) skips the severity field in
the same way.

### Feature behavior preservation

`severity=` produces the same internal flags as the named flags, so all
existing checks keep working without changes:

- `VINFO`, `VCHECK`, `VWARN`, `VERROR` and the dispatch messages still check
  their own flags.
- Profiling timers are enabled whenever the profiling flags are set.
  `severity=info` enables creation profiling only, and `severity=debug` also
  enables execution profiling. `dnnl_verbose_profiling_enabled()` returns
  true for both, as it does for `profile_create,profile_exec` today.
- `debuginfo` output is unchanged and still requires `debuginfo=<level>`.
- No runtime API is added. `severity=` is selected through `ONEDNN_VERBOSE`
  only, like `filter=`, `debuginfo=` and the other named flags.
  `dnnl_set_verbose()` keeps its current behavior and replaces all flags,
  including those set by `severity=`.

### Debug information (`debuginfo`)

`debuginfo=<level>` is developer-facing output, limited to
`ONEDNN_DEV_MODE=ON` builds. Its levels are assigned ad hoc (0 to 7 and 16 in
core code, 100 to 200 in Intel GPU code, also set by `xe=<level>`), so it
cannot be mapped to a single severity level. This RFC keeps it separate:

- `severity=` never enables `debuginfo` output, including `severity=trace`.
- `debuginfo=<level>`, `xe=<level>` and `all` keep their current behavior.
- `debuginfo` messages are printed and logged with the `debug` severity level.

Standardizing the `debuginfo` levels on the severity scale, as prototyped in
[#2692], is left as follow-up work.

### Documentation and test updates

- `doc/performance/verbose.md`: add a Severity Levels section with the
  severity level of each verbose flag, the combination rules and examples.
- `doc/advanced_topics/experimental.md`: describe the new logger level
  mapping and how the threshold is chosen.
- Examples: update verbose output samples to `v2`.

## Limitations/Concerns

- **Two meanings of `error`.** The named flag `error` corresponds to
  `severity=critical`, while `severity=error` also enables `check`. This has
  to be documented clearly to avoid confusion.
- **Execution profiling cost at `debug`.** `severity=debug` and above enable
  `profile_exec`, which waits on the stream around every execution when the
  asynchronous verbose profiler is not available. This serializes execution
  on asynchronous runtimes and adds per-call output.
- **Coarse levels.** Levels are cumulative, so they cannot select a single
  kind of message. For example, `severity=warning` also enables `check`, and
  `dispatch` is only enabled by `severity=debug` and above. Users who need specific
  messages still have to use named flags.
- **Debug output is separate.** `severity=` does not enable `debuginfo`
  output, and `debuginfo` levels are not yet aligned with the severity scale
  (see [Debug information](#debug-information-debuginfo)).
- **Redundant flags are silent.** Named flags already covered by `severity=`
  have no effect, and no message tells the user.
- **Longer syntax.** `ONEDNN_VERBOSE=severity=info` is longer than a plain
  level name.
- **No runtime API.** `severity=` and the other named flags can only be
  selected through `ONEDNN_VERBOSE`. A runtime API covering all verbose
  flags, for example one that accepts the same syntax as `ONEDNN_VERBOSE`,
  can be proposed separately if there is a need for it.
- **Output format change.** `v2` adds a field after the version, so external
  tools that parse verbose lines by field position need to be updated. The
  verbose converter in this repository handles both `v1` and `v2`.
- **No severity mapping for legacy values.** `0`, `1` and `2` keep their
  current meaning and do not correspond to a single severity level.


## Examples and PoC

### Common tasks

The following table maps common user tasks to the previous settings and to
the severity levels:

| Task                                                                  | Previous setting   | With severity levels                     |
|:----------------------------------------------------------------------|:-------------------|:-----------------------------------------|
| See only errors (default)                                             | `error`            | `severity=critical`                      |
| Find out why a primitive could not be created                         | `check`            | `severity=error`                         |
| See errors, failed checks and warnings                                | `error,check,warn` | `severity=warning`                       |
| See which implementations are created and whether they hit the cache  | `profile_create`   | `severity=info`                          |
| Profile primitive execution times                                     | `profile`          | `severity=debug`                         |
| Understand why an implementation was skipped                          | `dispatch`         | `severity=debug`, or `dispatch` alone    |
| Identify a crashing or hanging primitive                              | `trace`            | `severity=trace`, or `trace` alone       |
| Collect all output for a bug report                                   | `all`              | `severity=trace` (excludes `debuginfo`)  |

- Severity levels are cumulative, so a level can print more than one kind of
  message. For example, `severity=debug` also prints dispatch messages and adds
  execution profiling overhead. When only one kind of message is needed, a
  named flag such as `dispatch` or `trace` gives less output.
- No severity level disables verbose output. Use `none`: `severity=off` only
  means that no level is selected, and the default `error` messages are still
  printed.

### PoC output

A prototype implementation for the proposed scheme has been implemented in: [[link](https://github.com/uxlfoundation/oneDNN/pull/6776)].

Usage examples obtained from the PoC are listed below:

### Printing at `info` severity level
```
.>ONEDNN_VERBOSE=severity=info ./examples/primitives-matmul-cpp 
onednn_verbose,v2,info,info,oneDNN v3.16.0 (commit c331d31fc45f348edae9a7760972fc1c66c27bd0)
onednn_verbose,v2,info,info,cpu,runtime:OpenMP,nthr:224
onednn_verbose,v2,info,info,cpu,isa:Intel AVX10.1 and Intel AMX with bfloat16 and 8-bit integer support
onednn_verbose,v2,info,info,gpu,runtime:none
onednn_verbose,v2,info,info,graph,backend,0:dnnl_backend
onednn_verbose,v2,info,primitive,info,template:operation,engine,primitive,implementation,prop_kind,memory_descriptors,attributes,auxiliary,problem_desc,exec_time
onednn_verbose,v2,info,graph,info,template:operation,engine,partition_id,partition_kind,op_names,data_formats,logical_tensors,fpmath_mode,implementation,backend,exec_time
onednn_verbose,v2,info,common,info,printing at severity level: info
onednn_verbose,v2,error,common,create:check,memory,bad dimension strides:0,src/common/memory_desc.cpp:186
onednn_verbose,v2,error,common,create:check,memory,bad dimension strides:0,src/common/memory_desc.cpp:186
onednn_verbose,v2,error,common,create:check,memory,bad dimension strides:0,src/common/memory_desc.cpp:186
onednn_verbose,v2,error,common,create:check,memory,bad dimension strides:0,src/common/memory_desc.cpp:186
onednn_verbose,v2,error,common,create:check,memory,bad dimension strides:0,src/common/memory_desc.cpp:186
onednn_verbose,v2,error,common,create:check,memory,bad dimension strides:0,src/common/memory_desc.cpp:186
onednn_verbose,v2,error,common,create:check,memory,bad dimension strides:0,src/common/memory_desc.cpp:186
onednn_verbose,v2,info,primitive,create:cache_miss,cpu,matmul,brg_matmul:avx512_core,undef,src:f32::blocked:abc::f0 wei:f32::blocked:abc::f0 bia:f32::blocked:abc::f0_mask4 dst:f32::blocked:abc::f0,attr-post-ops:eltwise_relu,,3x128x256:3x256x512,4.23096
Example passed on CPU.
```

### Combining verbose flags with severity levels
```
.>ONEDNN_VERBOSE=dispatch,severity=info ./examples/primitives-matmul-cpp 
onednn_verbose,v2,info,info,oneDNN v3.16.0 (commit c331d31fc45f348edae9a7760972fc1c66c27bd0)
onednn_verbose,v2,info,info,cpu,runtime:OpenMP,nthr:224
onednn_verbose,v2,info,info,cpu,isa:Intel AVX10.1 and Intel AMX with bfloat16 and 8-bit integer support
onednn_verbose,v2,info,info,gpu,runtime:none
onednn_verbose,v2,info,info,graph,backend,0:dnnl_backend
onednn_verbose,v2,info,primitive,info,template:operation,engine,primitive,implementation,prop_kind,memory_descriptors,attributes,auxiliary,problem_desc,exec_time
onednn_verbose,v2,info,graph,info,template:operation,engine,partition_id,partition_kind,op_names,data_formats,logical_tensors,fpmath_mode,implementation,backend,exec_time
onednn_verbose,v2,info,common,info,printing at severity level: info
onednn_verbose,v2,debug,primitive,create:dispatch,brgemm_matmul,datatype configuration not supported on this isa,src/cpu/x64/matmul/brgemm_matmul_utils.cpp:2273
onednn_verbose,v2,debug,primitive,create:dispatch,brgemm_matmul,datatype configuration not supported on this isa,src/cpu/x64/matmul/brgemm_matmul_utils.cpp:2273
onednn_verbose,v2,debug,primitive,create:dispatch,brgemm_matmul,datatype configuration not supported on this isa,src/cpu/x64/matmul/brgemm_matmul_utils.cpp:2273
onednn_verbose,v2,debug,primitive,create:dispatch,brgemm_matmul,datatype configuration not supported on this isa,src/cpu/x64/matmul/brgemm_matmul_utils.cpp:2273
onednn_verbose,v2,error,common,create:check,memory,bad dimension strides:0,src/common/memory_desc.cpp:186
onednn_verbose,v2,error,common,create:check,memory,bad dimension strides:0,src/common/memory_desc.cpp:186
onednn_verbose,v2,error,common,create:check,memory,bad dimension strides:0,src/common/memory_desc.cpp:186
onednn_verbose,v2,error,common,create:check,memory,bad dimension strides:0,src/common/memory_desc.cpp:186
onednn_verbose,v2,error,common,create:check,memory,bad dimension strides:0,src/common/memory_desc.cpp:186
onednn_verbose,v2,error,common,create:check,memory,bad dimension strides:0,src/common/memory_desc.cpp:186
onednn_verbose,v2,error,common,create:check,memory,bad dimension strides:0,src/common/memory_desc.cpp:186
onednn_verbose,v2,info,primitive,create:cache_miss,cpu,matmul,brg_matmul:avx512_core,undef,src:f32::blocked:abc::f0 wei:f32::blocked:abc::f0 bia:f32::blocked:abc::f0_mask4 dst:f32::blocked:abc::f0,attr-post-ops:eltwise_relu,,3x128x256:3x256x512,6.21802
Example passed on CPU.
```

### Unrecognized severity option
```
.>ONEDNN_VERBOSE=profile_exec,severity=verbose ./examples/primitives-matmul-cpp 
onednn_verbose,v2,info,info,oneDNN v3.16.0 (commit c331d31fc45f348edae9a7760972fc1c66c27bd0)
onednn_verbose,v2,info,info,cpu,runtime:OpenMP,nthr:224
onednn_verbose,v2,info,info,cpu,isa:Intel AVX10.1 and Intel AMX with bfloat16 and 8-bit integer support
onednn_verbose,v2,info,info,gpu,runtime:none
onednn_verbose,v2,info,info,graph,backend,0:dnnl_backend
onednn_verbose,v2,info,primitive,info,template:operation,engine,primitive,implementation,prop_kind,memory_descriptors,attributes,auxiliary,problem_desc,exec_time
onednn_verbose,v2,info,graph,info,template:operation,engine,partition_id,partition_kind,op_names,data_formats,logical_tensors,fpmath_mode,implementation,backend,exec_time
onednn_verbose,v2,info,common,error,severity level is not recognized and is not applied
onednn_verbose,v2,debug,primitive,exec,cpu,matmul,brg_matmul:avx512_core,undef,src:f32::blocked:abc::f0 wei:f32::blocked:abc::f0 bia:f32::blocked:abc::f0_mask4 dst:f32::blocked:abc::f0,attr-post-ops:eltwise_relu,,3x128x256:3x256x512,15.239
Example passed on CPU.
```

## References

1. [oneDNN verbose mode documentation](https://uxlfoundation.github.io/oneDNN/dev_guide_verbose.html)
2. [oneDNN experimental features: `ONEDNN_EXPERIMENTAL_LOGGING`](https://uxlfoundation.github.io/oneDNN/dev_guide_experimental.html)
3. [spdlog](https://github.com/gabime/spdlog)
4. [#6530]: RFC proposing the `trace` verbose flag
5. [#6776]: PoC for the `severity=` option
6. [RFC: Proposal for a logging mechanism in oneDNN](../20240311-verbose-logging-support/README.md)
7. [RFC: DNNL_VERBOSE functionality extension](../20201202-dnnl-verbose-extension/README.md)

(EOD)
