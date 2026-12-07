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

#include <cstdint>

#include "generator/microkernel/zeinfo.hpp"

GEMMSTONE_NAMESPACE_START
namespace microkernel {

// parse() relies on the layout llvm::yaml::Output gives IGC's .ze_info: each
// level is indented 2 columns past its parent's key, a list item's dash sits
// at its parent's child column with the item's first key after it, and every
// value, including "[]" and "{}" for empty containers, is on its key's line.
void ZeInfo::parse(const char *text, size_t length) {
    original.assign(text, length);
    lines.clear();
    index.clear();
    lists.clear();
    containers.clear();
    containers[""] = 0;
    dirty = false;

    for (size_t l = 0; l < original.size();) {
        auto eol = original.find('\n', l);
        if (eol == std::string::npos) eol = original.size();
        lines.emplace_back();
        lines.back().text = original.substr(l, eol - l);
        l = eol + 1;
    }

    // Keys and list items that can still gain children, innermost last.
    std::vector<std::pair<size_t, std::string>> open;
    for (auto &line : lines) {
        auto &t = line.text;
        if (t == "...") break;
        auto at = t.find_first_not_of(' ');
        if (at == std::string::npos || t == "---") continue;
        while (!open.empty() && open.back().first >= at)
            open.pop_back();
        auto parent = open.empty() ? std::string() : open.back().second;

        if (t.compare(at, 2, "- ") == 0) {
            containers.erase(parent); /* a list, not a mapping */
            auto item = parent + '.' + std::to_string(lists[parent]++);
            at += 2;
            /* Plain scalars cannot contain ':', and keys are plain. */
            if (t[at] == '\'' || t[at] == '"'
                    || t.find(':', at) == std::string::npos) {
                line.path = item;
                line.raw = t.substr(at);
                line.valueStart = at;
                continue;
            }
            open.emplace_back(at - 2, item);
            containers[item] = int(at);
            parent = item;
        }

        auto colon = t.find(':', at);
        if (colon == std::string::npos) continue;
        line.path = (parent.empty() ? "" : parent + '.')
                + t.substr(at, colon - at);
        line.valueStart = t.find_first_not_of(' ', colon + 1);
        if (line.valueStart == std::string::npos) { /* a mapping or list */
            line.valueStart = t.size();
            open.emplace_back(at, line.path);
            containers[line.path] = int(at) + 2;
        } else
            line.raw = t.substr(line.valueStart);
    }
    reindex();
}

void ZeInfo::reindex() {
    index.clear();
    for (size_t i = 0; i < lines.size(); i++)
        if (!lines[i].path.empty()) index[lines[i].path] = i;
}

ZeInfo::View ZeInfo::kernel(const std::string &name) {
    auto zeInfo = root();
    for (size_t i = 0; i < zeInfo.count("kernels"); i++) {
        auto kernel = zeInfo.focus("kernels", i);
        auto kernelName = kernel.get<std::string>("name");
        if (kernelName && *kernelName == name) return kernel;
    }
    throw std::runtime_error(".ze_info has no kernel " + name);
}

const std::string *ZeInfo::find(const std::string &path) const {
    auto it = index.find(path);
    return (it == index.end()) ? nullptr : &lines[it->second].raw;
}

size_t ZeInfo::count(const std::string &listPath) const {
    auto it = lists.find(listPath);
    return (it == lists.end()) ? 0 : it->second;
}

void ZeInfo::assign(const std::string &path, const std::string &raw) {
    auto it = index.find(path);
    if (it != index.end()) {
        auto &line = lines[it->second];
        if (containers.count(path) || lists.count(path))
            throw std::runtime_error(".ze_info " + path + " is not a value");
        if (line.raw == raw) return;
        line.text = line.text.substr(0, line.valueStart) + raw;
        line.raw = raw;
        line.dirty = dirty = true;
        return;
    }

    auto dot = path.rfind('.');
    auto parent = (dot == std::string::npos) ? "" : path.substr(0, dot);
    auto key = path.substr(dot + 1);
    auto container = containers.find(parent);
    if (container == containers.end() || key.empty())
        throw std::runtime_error(".ze_info has no "
                + (parent.empty() ? std::string("document") : parent)
                + " to add " + key + " to");

    // After the parent's last descendant, or the parent itself.
    auto prefix = parent.empty() ? "" : parent + '.';
    size_t at = 0;
    for (size_t i = 0; i < lines.size(); i++) {
        auto &p = lines[i].path;
        if (p.empty()) {
            if (parent.empty() && lines[i].text == "---") at = i + 1;
            continue;
        }
        if (p == parent || p.compare(0, prefix.size(), prefix) == 0)
            at = i + 1;
    }

    Line line;
    line.text = std::string(size_t(container->second), ' ') + key + ": ";
    line.valueStart = line.text.size();
    line.text += raw;
    line.path = path;
    line.raw = raw;
    line.dirty = dirty = true;
    lines.insert(lines.begin() + ptrdiff_t(at), line);
    reindex();
}

std::string ZeInfo::text() const {
    if (!dirty) return original;

    bool finalBreak = !original.empty() && original.back() == '\n';
    size_t size = 0, last = 0;
    for (size_t i = 0; i < lines.size(); i++) {
        size += lines[i].text.size() + 1;
        if (lines[i].dirty) last = i;
    }
    if (!finalBreak) size--;

    // Widen the last edited line so later sections keep their alignment.
    auto delta = int64_t(size) - int64_t(original.size());
    auto pad = size_t((8 - delta % 8) % 8);

    std::string out;
    out.reserve(size + pad);
    for (size_t i = 0; i < lines.size(); i++) {
        auto &line = lines[i];
        if (i == last) {
            out.append(line.text, 0, line.valueStart);
            out.append(pad, ' ');
            out.append(line.text, line.valueStart, std::string::npos);
        } else
            out += line.text;
        if (i + 1 < lines.size() || finalBreak) out += '\n';
    }
    return out;
}

}
GEMMSTONE_NAMESPACE_END
