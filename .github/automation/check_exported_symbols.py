#!/usr/bin/env python3
# ******************************************************************************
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
# ******************************************************************************

# Checks that the shared library exports only:
# * C functions declared with `DNNL_API` in the public headers;
# * C symbols with the `dnnl_impl_` prefix;
# * C++ symbols from the `dnnl::impl` namespace;
# * internal symbols called by external projects from `EXTERNAL_USER_NAMES`;
# * third-party symbols matching `THIRD_PARTY_MASKS`.

import argparse
import fnmatch
import glob
import os
import re
import subprocess
import sys

# Third-party code linked into the library which doesn't control its own
# symbol visibility. Each mask names its origin so that a new leak still fails.
THIRD_PARTY_MASKS = [
    # third_party/ittnotify/ittnotify/ittptmark64.S declares Intel PT markers
    # as plain globals.
    "__itt_pt_*",
]

# Internal symbols called by external projects. Each entry names its user and
# is removed once the user migrates to a `dnnl_impl_` symbol.
EXTERNAL_USER_NAMES = [
    # OpenVINO GPU plugin, see `src/common/sdpa_test_iface.hpp`.
    "sdpa_primitive_desc_create",
]

# Special symbols (RTTI, vtables, ...) are demangled as "<kind> for <name>".
SPECIAL_SYMBOL_RE = re.compile(r"^(?:[\w-]+ )+for ")
# Template function names are demangled with a leading return type.
IMPL_NAMESPACE_RE = re.compile(r"(?:^|[\s*&])dnnl::impl::")
PUBLIC_DECL_RE = re.compile(r"DNNL_API\s+\**\s*(\w+)\s*\(")


def public_api(include_dir):
    names = set()
    for header in glob.glob(os.path.join(include_dir, "oneapi/dnnl/*.h")):
        with open(header) as f:
            names.update(PUBLIC_DECL_RE.findall(f.read()))
    return names


def exported_symbols(library):
    out = subprocess.run(
        ["nm", "-D", "--defined-only", library],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    # Each line is "<address> <type> <name>". Weak (`W`, `V`) and unique (`u`)
    # symbols are template instantiations with vague linkage which libstdc++
    # forces to default visibility, so the library has no control over them.
    return sorted(
        {
            fields[2]
            for fields in (line.split() for line in out.splitlines())
            if len(fields) == 3 and fields[1] in "BDGRST"
        }
    )


def demangle(symbols):
    out = subprocess.run(
        ["c++filt"],
        input="\n".join(symbols),
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return out.splitlines()


def is_allowed(symbol, demangled, api):
    if symbol.startswith("_Z"):
        name = SPECIAL_SYMBOL_RE.sub("", demangled)
        if name.split("(", 1)[0] in EXTERNAL_USER_NAMES:
            return True
        # `dnnl_impl_` entry points taking C++ types have C++ linkage.
        return name.startswith("dnnl_impl_") or bool(
            IMPL_NAMESPACE_RE.search(name)
        )
    if any(fnmatch.fnmatchcase(symbol, m) for m in THIRD_PARTY_MASKS):
        return True
    return symbol.startswith("dnnl_impl_") or symbol in api


def main():
    parser = argparse.ArgumentParser(
        description="Check symbols exported by the shared library."
    )
    parser.add_argument("library", help="path to the shared library")
    parser.add_argument(
        "--include-dir",
        default=os.path.join(os.path.dirname(__file__), "../../include"),
        help="directory with the public headers",
    )
    args = parser.parse_args()

    api = public_api(args.include_dir)
    symbols = exported_symbols(args.library)
    violators = [
        demangled
        for symbol, demangled in zip(symbols, demangle(symbols))
        if not is_allowed(symbol, demangled, api)
    ]

    for v in violators:
        print(f"unexpected export: {v}")
    print(
        f"{len(symbols)} exported symbols checked, "
        f"{len(violators)} unexpected.",
        file=sys.stderr,
    )
    return 1 if violators else 0


if __name__ == "__main__":
    sys.exit(main())
