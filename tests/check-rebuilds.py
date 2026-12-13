#!/usr/bin/env python3
# file: tests/check-rebuilds.py
#
# The MIT License (MIT)
#
# Copyright (c) 2026 Curtis Taylor Peterson
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Edit a module after a build and check that the next build notices.

Nimony's own rules miss some of these edits. patches/stale-builds.patch adds
the rest.
"""
from pathlib import Path
import subprocess
import tempfile
import time

MAIN = "import std/syncio\nimport std/formatfloat\nimport middle\n"

# What changes in the module `far`, the module `middle` that imports it, and a
# program that imports only `middle`. The program prints 1, then 2.5.
CASES = {
    "generic": (
        "proc value*[T](x: T): float = 1.0",
        "proc value*[T](x: T): float = 2.5",
        "proc get*[T](x: T): float = value(x)",
        "echo get(0)",
    ),
    "type": (
        "type Box* = object\n  x*: int\nproc box*(): Box = Box(x: 1)",
        "type Box* = object\n  x*: float\nproc box*(): Box = Box(x: 2.5)",
        "proc get*(): Box = box()",
        "let x = get().x\necho float(x)",
    ),
    "inline": (
        "proc value*(): float {.inline.} = 1.0",
        "proc value*(): float {.inline.} = 2.5",
        "proc get*(): float {.inline.} = value()",
        "echo get()",
    ),
    "template": (
        "template value*(): float = 1.0",
        "template value*(): float = 2.5",
        "template get*(): float = value()",
        "echo get()",
    ),
    "constant": (
        "proc value*(): float = 1.0",
        "proc value*(): float = 2.5",
        "proc get*(): float = value()",
        "const X = get()\necho X",
    ),
}


# These programs are outside the tree, whose nimony.args names this driver.
driver = Path(__file__).resolve().parents[1] / "src/qremix/compiler/remixcc"


def build(directory):
    compiled = subprocess.run(
        ["nimony", "c", f"--cc:{driver}", "--nimcache:cache", "-o:main",
         "main.nim"],
        cwd=directory, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True,
    )
    if compiled.returncode:
        raise SystemExit(compiled.stdout)
    return float(subprocess.check_output([str(directory / "main")]))


failures = []
for name, (before, after, middle, program) in CASES.items():
    with tempfile.TemporaryDirectory(prefix="qremix-rebuild-") as path:
        directory = Path(path)
        (directory / "far.nim").write_text(before + "\n")
        (directory / "middle.nim").write_text("import far\n" + middle + "\n")
        (directory / "main.nim").write_text(MAIN + program + "\n")
        first = build(directory)
        # Some file systems store times to no better than a clock tick.
        time.sleep(0.05)
        (directory / "far.nim").write_text(after + "\n")
        if (first, build(directory)) != (1, 2.5):
            failures.append(name)

if failures:
    raise SystemExit("stale builds: " + ", ".join(failures))
print(f"{len(CASES)} edits rebuilt their programs")
