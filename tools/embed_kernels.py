#!/usr/bin/env python3
"""Writes Metal sources into a C++ file: embed_kernels.py OUTPUT SOURCE...

Their #include "..." files are put in place, each once, because Metal's run-time
compiler takes one string and has no include path.
"""
import re
import sys
from pathlib import Path


def expand(path: Path, seen: set[Path]) -> str:
    path = path.resolve()
    if path in seen:
        return ""
    seen.add(path)
    out = []
    for line in path.read_text().splitlines():
        match = re.match(r'\s*#include "(.+)"', line)
        if match:
            out.append(expand(path.parent / match[1], seen))
        elif line.strip() != "#pragma once":
            out.append(line)
    return "\n".join(out) + "\n"


output, *sources = map(Path, sys.argv[1:])
arrays, views = [], []
for index, source in enumerate(sources):
    data = expand(source, set()).encode()
    rows = (data[at : at + 32] for at in range(0, len(data), 32))
    body = "\n".join(",".join(map(str, row)) + "," for row in rows)
    arrays.append(f"// {source.name}\nconst unsigned char k{index}[] = {{\n{body}\n}};\n")
    views.append(f"std::string_view(reinterpret_cast<const char *>(k{index}), sizeof(k{index}))")
output.write_text(
    '#include "core/kernels.hpp"\n\nnamespace {\n'
    + "".join(arrays)
    + "} // namespace\n\n"
    + f"const std::array<std::string_view, {len(sources)}> tsplash::kKernelSources = {{\n    "
    + ",\n    ".join(views)
    + "};\n"
)
