#!/usr/bin/env python3
"""Writes a Metal source with its #include "..." files in place, each once.

Metal's run-time compiler takes one string and has no include path.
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


Path(sys.argv[2]).write_text(expand(Path(sys.argv[1]), set()))
