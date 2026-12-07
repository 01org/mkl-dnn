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

#ifndef GEMMSTONE_GENERATOR_MICROKERNEL_ZEINFO_HPP
#define GEMMSTONE_GENERATOR_MICROKERNEL_ZEINFO_HPP

#include <cstddef>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gemmstone/config.hpp"

GEMMSTONE_NAMESPACE_START
namespace microkernel {

// .ze_info values are written by IGC, so conversions trust them: a value read
// as the wrong type gives whatever the stream extracts.
template <typename T>
void decode(const std::string &raw, T &out) {
    std::istringstream stream(raw);
    stream >> std::boolalpha >> out;
}

// Values are written as given; strings verbatim, so quote them if YAML needs.
template <typename T>
std::string encode(const T &value) {
    std::ostringstream stream;
    stream << std::boolalpha << value;
    return stream.str();
}

// zebin .ze_info metadata, as IGC writes it: block mappings and sequences
// nested by indentation, with plain, quoted, or flow-sequence scalars on one
// line. Fields are addressed by paths of dot-separated keys, with list items
// by index: "kernels.0.execution_env.barrier_count".
//
// Edits keep every untouched line byte for byte, and text() keeps the total
// size change a multiple of 8 so ELF sections after .ze_info stay aligned.
class ZeInfo {
public:
    // A looked-up field: absent, or present with a parsed value.
    template <typename T>
    class Value {
    public:
        explicit operator bool() const { return present; }

        // Checked: throws if the field is absent.
        const T &operator*() const {
            check();
            return v;
        }

    private:
        friend class ZeInfo;

        void check() const {
            if (!present) throw std::runtime_error(".ze_info has no " + path);
        }

        T v {};
        bool present = false;
        std::string path;
    };

    // Fields below a path prefix.
    class View {
    public:
        // Absent fields give an empty Value.
        template <typename T>
        Value<T> get(const std::string &path) const {
            return zi->lookup<T>(full(path));
        }

        // Adds or replaces a field. Throws if its parent is missing.
        template <typename T>
        void set(const std::string &path, const T &value) {
            zi->assign(full(path), encode(value));
        }

        // Number of items in a list; 0 if it is missing.
        size_t count(const std::string &listPath) const {
            return zi->count(full(listPath));
        }

        View focus(const std::string &path) const {
            return View(zi, full(path));
        }
        View focus(const std::string &listPath, size_t item) const {
            return focus(listPath + '.' + std::to_string(item));
        }

    private:
        friend class ZeInfo;

        View(ZeInfo *zeInfo, std::string path)
            : zi(zeInfo), prefix(std::move(path)) {}

        std::string full(const std::string &path) const {
            return prefix.empty() ? path : prefix + '.' + path;
        }

        ZeInfo *zi;
        std::string prefix;
    };

    // Reads `text` as IGC lays it out; see zeinfo.cpp.
    void parse(const char *text, size_t length);

    View root() { return View(this, ""); }

    // The kernel named `name`. Throws if there is none.
    View kernel(const std::string &name);

    bool modified() const { return dirty; }
    std::string text() const;

private:
    template <typename T>
    Value<T> lookup(const std::string &path) const {
        Value<T> value;
        value.path = path;
        value.present = read(path, value.v);
        return value;
    }

    template <typename T>
    bool read(const std::string &path, T &out) const {
        auto *raw = find(path);
        if (raw) decode(*raw, out);
        return raw != nullptr;
    }

    const std::string *find(const std::string &path) const;
    size_t count(const std::string &listPath) const;
    void assign(const std::string &path, const std::string &raw);
    void reindex();

    struct Line {
        std::string text; // without the line break
        std::string path; // empty for comments, blank lines, and markers
        std::string raw; // empty for containers
        size_t valueStart = 0;
        bool dirty = false;
    };

    std::string original;
    std::vector<Line> lines;
    std::unordered_map<std::string, size_t> index; // path -> line
    std::unordered_map<std::string, size_t> lists; // list path -> item count
    std::unordered_map<std::string, int> containers; // path -> child indent
    bool dirty = false;
};

}
GEMMSTONE_NAMESPACE_END

#endif
