#!/usr/bin/env python3
# file: benchmarks/spills.py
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

"""Count the registers that the kernels of QrEmiX spill to memory.

    spills.py work build --compilers clang gcc
    spills.py work build --compilers hip --arch gfx90a
    spills.py work report

build compiles the benchmarks and the tests for production, each compiler in
a directory of its own under work, and report says for every kernel that the
outliner made which statement it came from and what its compiler spilled:

- clang: the register allocator's remarks, the spills and reloads of each
  function that -Rpass-missed=regalloc reports;
- gcc, which has no such remarks: the instructions of each function that
  store to the stack or load from it, which include those of local arrays;
- hip: the registers, spills and scratch memory that the device compiler
  writes into each kernel's metadata, the numbers that
  -Rpass-analysis=kernel-resource-usage prints. Nothing runs on the GPU.

On the CPU a kernel runs as a loop over a range of sites, which inlines the
kernel or calls it. A kernel's numbers are those of the loop with the most,
together with those of the functions in its file that it calls.
"""

import argparse
import collections
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from run import PROGRAMS  # noqa: E402

COMPILERS = ["clang", "gcc", "hip"]
# What the counts of each compiler are, and the one that orders its table
COLUMNS = {
    "clang": ["spills", "reloads", "folded", "stores", "loads"],
    "gcc": ["stores", "loads"],
    "hip": ["vgpr spills", "sgpr spills", "scratch", "vgprs", "sgprs"],
}
# How many of them say that a kernel spills: on the GPU, scratch memory is
# for spills and for local arrays.
SPILLS = {"clang": 1, "gcc": 1, "hip": 3}
# Where the kernels come from without being statements of their own: the
# runtime, the compiler and the loops of fused expressions
PLUMBING = ("src/qremix/backend/", "src/qremix/compiler/",
            "src/qremix/field/fieldexpressions.nim")


def programs(names):
    """The main files of the benchmarks and the tests, or of those named."""
    found = [os.path.join(ROOT, "benchmarks", "qremix", name + ".nim")
             for name in PROGRAMS]
    found += sorted(glob.glob(os.path.join(ROOT, "tests", "*", "t*.nim")))
    if names:
        found = [path for path in found
                 if os.path.splitext(os.path.basename(path))[0] in names]
    return found


def build(args):
    """Build every program with each compiler, and note which failed."""
    for compiler in args.compilers:
        place = os.path.join(args.work, compiler)
        os.makedirs(os.path.join(place, "bin"), exist_ok=True)
        os.makedirs(os.path.join(place, "logs"), exist_ok=True)
        env = dict(os.environ, CC="gcc" if compiler == "gcc" else "clang")
        record = os.path.join(place, "built.json")
        built = {}
        if os.path.exists(record):
            with open(record) as f:
                built = json.load(f)
        for path in programs(args.programs):
            name = os.path.splitext(os.path.basename(path))[0]
            line = [os.path.join(ROOT, "remix"), "build", path,
                    "--cpu-arch", args.cpu_arch, "-d", "remixUnchecked",
                    "-X=--boundchecks:off",
                    "-o", os.path.join(place, "bin", name)]
            if compiler == "hip":
                line += ["-b", "hip"] + (["-a", args.arch] if args.arch else [])
            if compiler == "clang":
                line += ["-X=--passC:-fsave-optimization-record",
                         "-X=--passC:-foptimization-record-passes=regalloc"]
            with open(os.path.join(place, "logs", name + ".log"), "w") as log:
                status = subprocess.run(line, cwd=place, env=env, stdout=log,
                                        stderr=subprocess.STDOUT).returncode
            built[os.path.relpath(path, ROOT)] = status == 0
            print("%-5s %-24s %s" % (compiler, name,
                                     "built" if status == 0 else "FAILED"),
                  flush=True)
            with open(record, "w") as f:
                json.dump(built, f, indent=1)


# NIF, the text form of Nimony's trees: what reading the ancestors of a
# kernel needs. A tag carries its place in the source after an @, or a ~ for a
# negative column, as base-62 numbers relative to its parent's, unless it
# names a file.

NIF = re.compile(
    r'\((?P<tag>[A-Za-z0-9_.]*)'
    r'(?:@(?P<at>~?[0-9A-Za-z]*(?:,~?[0-9A-Za-z]*(?:,[^\s()\[\]{}~#\'":@]*)?)?)'
    r'|(?P<neg>~[0-9A-Za-z]*(?:,~?[0-9A-Za-z]*(?:,[^\s()\[\]{}~#\'":@]*)?)?))?'
    r'|(?P<close>\))|(?P<str>"[^"]*")|\'[^\']*\'|#[^#]*#')


# The tags of statements and calls, whose places are those of the code; those
# of types are where the types were declared.
STATEMENTS = {"asgn", "call", "cmd", "stmts", "scope", "ite", "if", "elif",
              "for", "while", "discard", "ret", "expr", "let", "var"}


def base62(text):
    """A number in NIF's base 62, with ~ for a negative one."""
    value = 0
    for c in text.lstrip("~"):
        value = value * 62 + (ord(c) - 48 if c <= "9" else
                              ord(c) - 55 if c <= "Z" else ord(c) - 61)
    return -value if text.startswith("~") else value


def unescape(text):
    return re.sub(r"\\([0-9A-F]{2})", lambda m: chr(int(m[1], 16)), text)


def kernel_sources(path):
    """Where each kernel of a module after the outliner comes from, as
    {name: (ancestors, body)}: the places of the blocks around its procedure,
    outermost first, and those in its body, in order, each once."""
    with open(path, errors="replace") as f:
        text = f.read()
    if '"remix_' not in text:
        return {}
    found = {}
    stack = [("", None, 0)]
    kernel = None
    for m in NIF.finditer(text):
        if m["close"]:
            stack.pop()
            if kernel and len(stack) == kernel[0]:
                kernel = None
        elif m["str"]:
            name = m["str"][1:-1]
            if stack[-1][0] == "exportc" and name.startswith("remix_"):
                # Its procedure is the innermost, whose own places are those
                # of whatever the outliner made it from.
                routines = [i for i, s in enumerate(stack)
                            if s[0] in ("proc", "func")]
                if not routines:
                    continue
                depth = routines[-1]
                body = []
                found[name] = ([s for s in stack[1:depth] if s[1]], body)
                kernel = (depth, body, set())
        elif m["tag"] is not None:
            parent = stack[-1]
            place = m["at"] if m["at"] is not None else m["neg"]
            if place is None:
                stack.append((m["tag"],) + parent[1:])
                continue
            parts = place.split(",", 2)
            line = base62(parts[1]) if len(parts) > 1 else 0
            if len(parts) > 2 and parts[2]:
                # A template's expansion carries the routines that it came
                # from before the last NUL, and the real file after it.
                name = unescape(parts[2]).rsplit("\0", 1)[-1]
                stack.append((m["tag"], name, line))
            else:
                stack.append((m["tag"], parent[1], parent[2] + line))
            if kernel and m["tag"] in STATEMENTS and stack[-1][1] and \
                    stack[-1][1:] not in kernel[2]:
                kernel[2].add(stack[-1][1:])
                kernel[1].append(stack[-1][1:])
    return found


class Sources:
    """Source files, and the statement that each kernel comes from."""

    def __init__(self, place):
        self.place = place
        self.lines = {}

    def path(self, name):
        """A file of the tree relative to its root, else absolute."""
        full = os.path.normpath(os.path.join(self.place, name))
        inside = os.path.relpath(full, ROOT)
        return full if inside.startswith("..") else inside

    def text(self, path, line):
        if path not in self.lines:
            full = path if os.path.isabs(path) else os.path.join(ROOT, path)
            try:
                with open(full, errors="replace") as f:
                    self.lines[path] = f.read().splitlines()
            except OSError:
                self.lines[path] = []
        lines = self.lines[path]
        return " ".join(lines[line - 1].split()) if 0 < line <= len(lines) \
            else ""

    def statement(self, sources):
        """Where a kernel comes from: the deepest block around it in a
        program, else in the library but not its plumbing, and in that block
        the first statement of the kernel's body, if one is there. Places in
        the body before the block are those of types that it uses. And
        which sites it runs over, if its loop or the line after a branch to
        the loop says."""
        ancestors, body = sources or ([], [])
        # A scope from another file than the block that holds it, or from
        # before it, is one that the outliner made, with the place of a type.
        ancestors = [(self.path(a[1]), a[2]) for i, a in enumerate(ancestors)
                     if i > 0 and (a[0] != "scope" or
                                   a[1] == ancestors[i - 1][1] and
                                   a[2] >= ancestors[i - 1][2])]
        body = [(self.path(f), line) for f, line in body]

        def program(f):
            return not f.startswith("src/") and not os.path.isabs(f)

        def library(f):
            return f.startswith("src/qremix/") and not f.startswith(PLUMBING)
        chosen = None
        for kind in (program, library):
            blocks = [p for p in ancestors if kind(p[0])]
            if blocks:
                block = blocks[-1]
                later = [p for p in body
                         if p[0] == block[0] and p[1] >= block[1]]
                chosen = later[0] if later else block
                break
        if chosen is None:
            # A kernel written as one, rather than outlined from a loop
            mine = [p for p in body if not os.path.isabs(p[0])]
            chosen = mine[0] if mine else ("?", 0)
        sites = ""
        for f, line in body + ancestors[::-1]:
            for text in (self.text(f, line), self.text(f, line + 1)):
                if "sites(Packed)" in text or "sites(Dense)" in text:
                    sites = "packed" if "Packed" in text else "dense"
                    break
            if sites or (f, line) == chosen:
                break
        return chosen, sites


# The C that Nimony writes: which function runs each kernel's loop

LAUNCH = re.compile(r'\b(launch\w*)\(([^;]*?)\(\(NC8\*\)"(remix_\w+)"\)'
                    r'([^;]*)\);')


def loops(text):
    """{function: kernel} for the functions that launches run."""
    result = {}
    for m in LAUNCH.finditer(text):
        before = text[max(0, m.start() - 50000):m.start()]
        for var in set(re.findall(r"\b[A-Za-z_]\w*\b", m[2] + m[4])):
            found = re.findall(r"\b%s = \(\(\w+\)(\w+)\);" % re.escape(var),
                               before)
            if found:
                result[found[-1]] = m[3]
    return result


# Machine code: stack traffic and calls, per function

INSTRUCTION = re.compile(r"^\s*[0-9a-f]+:\t(\S+)\s*(.*)$")
RELOCATION = re.compile(r"^\s*[0-9a-f]+: R_\w+\s+([A-Za-z_][\w.]*)")
PREFIXES = {"lock", "rep", "repz", "repnz", "repe", "repne", "notrack",
            "bnd", "data16", "cs", "ds"}
READS = ("cmp", "test", "ucomis", "comis", "vucomis", "vcomis", "bt")


def operands(text):
    """The operands of an instruction in AT&T syntax."""
    text = text.split("#")[0].split("<")[0].strip()
    parts, depth, word = [], 0, ""
    for c in text:
        if c == "," and depth == 0:
            parts.append(word)
            word = ""
            continue
        depth += c == "("
        depth -= c == ")"
        word += c
    if word:
        parts.append(word)
    return parts


def base(name):
    """A function without the suffixes of gcc's clones and cold parts."""
    return name.split(".")[0]


def machine(path):
    """{function: [stack stores, stack loads, callees]} of an object."""
    # Keep relocations on their own lines. In wide mode objdump appends the
    # callee to the call instruction, hiding out-of-line kernels from us.
    out = subprocess.run(["objdump", "-d", "-r", "--no-show-raw-insn",
                          path], capture_output=True, text=True).stdout
    result = {}
    current = None
    pending = False
    frame = set()
    for line in out.splitlines():
        m = re.match(r"^[0-9a-f]+ <([^>]+)>:$", line)
        if m:
            current = result.setdefault(base(m[1]), [0, 0, set()])
            pending = False
            continue
        if current is None:
            continue
        m = RELOCATION.match(line)
        if m:
            if pending:
                current[2].add(base(m[1]))
            pending = False
            continue
        m = INSTRUCTION.match(line)
        if not m:
            continue
        words = (m[1] + " " + m[2]).split(None, 1)
        while words and words[0] in PREFIXES and len(words) > 1:
            words = words[1].split(None, 1)
        mnemonic = words[0]
        rest = words[1] if len(words) > 1 else ""
        pending = mnemonic.startswith(("call", "jmp"))
        if pending:
            target = re.search(r"<([A-Za-z_][\w.]*?)(?:\+0x[0-9a-f]+)?>", rest)
            if target and "+" not in target[0]:
                current[2].add(base(target[1]))
            continue
        if mnemonic == "mov" and rest.startswith("%rsp,%rbp"):
            frame.add(id(current))
        if mnemonic.startswith(("lea", "push", "pop", "nop", "prefetch")):
            continue
        parts = operands(rest)
        for i, part in enumerate(parts):
            if "(%rsp" in part or ("(%rbp" in part and id(current) in frame):
                if i == len(parts) - 1 and len(parts) > 1 and \
                        not mnemonic.startswith(READS):
                    current[0] += 1
                else:
                    current[1] += 1
    return result


def remarks(path):
    """{function: [spills, reloads, folded reloads]} from clang's remarks."""
    result = {}
    with open(path, errors="replace") as f:
        text = f.read()
    for doc in text.split("\n--- "):
        if not re.search(r"^Name:\s+SpillReloadCopies$", doc, re.M):
            continue
        name = re.search(r"^Function:\s+'?([^'\s]+)", doc, re.M)
        if not name:
            continue

        def number(key):
            m = re.search(r"\b%s:\s+'?(\d+)" % key, doc)
            return int(m[1]) if m else 0
        counts = result.setdefault(base(name[1]), [0, 0, 0])
        counts[0] += number("NumSpills") + number("NumFoldedSpills")
        counts[1] += number("NumReloads")
        counts[2] += number("NumFoldedReloads")
    return result


def cache_of(place):
    """The cache that remix built into, the newest if options changed."""
    caches = glob.glob(os.path.join(place, "nimcache", "*"))
    return max(caches, key=os.path.getmtime) if caches else None


def program_of(cache, module):
    """The program whose main module a directory of C belongs to."""
    try:
        with open(os.path.join(cache, module + ".s.nif"),
                  errors="replace") as f:
            head = f.read(4096)
    except OSError:
        return module
    m = re.search(r"\(stmts@~?\w*,~?\w*,([^\s()]+)", head)
    return os.path.splitext(os.path.basename(unescape(m[1])))[0] if m \
        else module


def cpu_counts(directory, compiler):
    """{kernel: (counts, functions)} for the C of one program."""
    functions = {}
    runs = collections.defaultdict(set)
    for source in glob.glob(os.path.join(directory, "*.c")):
        with open(source, errors="replace") as f:
            text = f.read()
        if '"remix_' not in text and " remix_" not in text:
            continue
        for function, kernel in loops(text).items():
            runs[kernel].add(function)
        stem = os.path.splitext(source)[0]
        if not os.path.exists(stem + ".o"):
            continue
        code = machine(stem + ".o")
        notes = remarks(stem + ".opt.yaml") \
            if compiler == "clang" and os.path.exists(stem + ".opt.yaml") \
            else {}
        for name, (stores, loads, callees) in code.items():
            spills = notes.get(name, [0, 0, 0])
            functions[name] = (spills + [stores, loads], callees)

    width = len(COLUMNS[compiler])
    result = {}
    kernels = {name for name in functions
               if re.match(r"remix_(device|host)_", name)}
    for kernel in kernels | set(runs):
        best = None
        for start in sorted(runs.get(kernel) or [kernel]):
            seen, todo = set(), [start]
            while todo:
                name = todo.pop()
                if name in seen or name not in functions:
                    continue
                seen.add(name)
                todo += functions[name][1]
            counts = [0] * 5
            for name in seen:
                counts = [a + b for a, b in zip(counts, functions[name][0])]
            if compiler == "gcc":
                counts = counts[3:]
            if best is None or counts > best[0]:
                best = (counts[:width], sorted(seen))
        if best:
            result[kernel] = best
    return result


def rocm_tool(name):
    root = os.environ.get("ROCM_PATH")
    if not root:
        try:
            root = subprocess.run(["hipconfig", "--rocmpath"],
                                  capture_output=True, text=True).stdout.strip()
        except OSError:
            root = ""
    for path in [os.path.join(root or "/opt/rocm", "lib", "llvm", "bin", name),
                 os.path.join(root or "/opt/rocm", "llvm", "bin", name)]:
        if os.path.exists(path):
            return path
    return shutil.which(name) or name


def code_objects(image, scratch):
    """The AMD GPU code objects in a device image, bundled or not."""
    with open(image, "rb") as f:
        magic = f.read(32)
    if magic.startswith(b"\x7fELF"):
        return [image]
    bundler = rocm_tool("clang-offload-bundler")
    listed = subprocess.run([bundler, "--list", "--type=o", "--input=" + image],
                            capture_output=True, text=True).stdout.split()
    result = []
    for i, target in enumerate(t for t in listed if "amdgcn" in t):
        out = os.path.join(scratch, "%d.co" % i)
        subprocess.run([bundler, "--unbundle", "--type=o", "--input=" + image,
                        "--targets=" + target, "--output=" + out],
                       check=True, capture_output=True)
        result.append(out)
    return result


def gpu_counts(directory):
    """{kernel: (counts, [])} from the metadata of a program's device image."""
    result = {}
    images = [path for path in glob.glob(os.path.join(directory, "remix",
                                                      "kernels-*"))
              if not path.endswith(".o")]
    with tempfile.TemporaryDirectory() as scratch:
        for image in images:
            for co in code_objects(image, scratch):
                notes = subprocess.run([rocm_tool("llvm-readelf"), "--notes",
                                        co], capture_output=True,
                                       text=True).stdout
                for kernel in metadata(notes):
                    name = kernel.get("name", "")
                    name = name[2:] if name.startswith("K_") else name
                    counts = [int(kernel.get(key, 0)) for key in
                              ("vgpr_spill_count", "sgpr_spill_count",
                               "private_segment_fixed_size", "vgpr_count",
                               "sgpr_count")]
                    result[name] = (counts, [])
    return result


def metadata(notes):
    """The keys of each kernel in the AMDGPU metadata that readelf prints."""
    kernels = []
    lines = notes.splitlines()
    for i, line in enumerate(lines):
        if line.strip() != "amdhsa.kernels:":
            continue
        indent = None
        for line in lines[i + 1:]:
            stripped = line.lstrip()
            depth = len(line) - len(stripped)
            if indent is None:
                indent = depth
            if depth < indent or not stripped:
                break
            if depth == indent and stripped.startswith("- "):
                kernels.append({})
                stripped = stripped[2:]
                depth += 2
            if depth == indent + 2 and kernels:
                m = re.match(r"\.(\w+):\s+(\S+)", stripped)
                if m:
                    kernels[-1][m[1]] = m[2]
    return kernels


def collect(work, compiler):
    """Every kernel that a compiler's programs have, with its statement."""
    place = os.path.join(work, compiler)
    cache = cache_of(place)
    if cache is None:
        return None
    sources = Sources(place)
    ancestors = {}
    for path in glob.glob(os.path.join(cache, "*.s.nif")):
        ancestors.update(kernel_sources(path))
    kernels = {}
    for directory in sorted(glob.glob(os.path.join(cache, "c", "*"))):
        module = os.path.basename(directory)
        program = program_of(cache, module)
        found = gpu_counts(directory) if compiler == "hip" \
            else cpu_counts(directory, compiler)
        for name, (counts, functions) in found.items():
            entry = kernels.get(name)
            if entry is None:
                (path, line), sites = sources.statement(
                    ancestors.get(name, []))
                entry = kernels[name] = {
                    "kernel": name, "statement": "%s:%d" % (path, line),
                    "code": sources.text(path, line), "sites": sites,
                    "counts": counts, "functions": functions,
                    "programs": [],
                }
            elif counts > entry["counts"]:
                entry["counts"] = counts
                entry["functions"] = functions
            entry["programs"].append(program)
    return kernels


def table(compiler, kernels, every):
    """The kernels that spill, with those of the same statement and numbers
    as one row, the most first."""
    groups = collections.OrderedDict()
    for k in kernels.values():
        key = (k["statement"], k["sites"], tuple(k["counts"]))
        groups.setdefault(key, []).append(k)
    rows = sorted(groups.values(), key=lambda g: (g[0]["counts"],
                                                  len(g)), reverse=True)
    lines = ["## " + compiler, "",
             "| kernel | statement | sites | code | " +
             " | ".join(COLUMNS[compiler]) + " | copies |",
             "|---|---|---|---|" + "---:|" * (len(COLUMNS[compiler]) + 1)]
    for g in rows:
        k = g[0]
        if not every and not any(k["counts"][:SPILLS[compiler]]):
            continue
        code = k["code"].replace("|", "\\|")
        code = code if len(code) <= 60 else code[:57] + "..."
        lines.append("| %s | %s | %s | `%s` | %s | %d |" % (
            k["kernel"], k["statement"], k["sites"], code,
            " | ".join(str(c) for c in k["counts"]), len(g)))
    return lines


def summary(compiler, kernels):
    """How many kernels spill, and where the spills are."""
    total = len(kernels)
    spilling = [k for k in kernels.values() if k["counts"][0] > 0]
    amount = sum(k["counts"][0] for k in spilling)
    lines = ["%s: %d kernels, %d spill, %d %s in all" % (
        compiler, total, len(spilling), amount, COLUMNS[compiler][0])]
    if compiler == "hip":
        lines.append("  %d use scratch memory" % sum(
            1 for k in kernels.values() if k["counts"][2] > 0))
    for sites in ("packed", "dense", ""):
        some = [k for k in spilling if k["sites"] == sites]
        lines.append("  %-28s %4d kernels %8d %s" % (
            "loops over %s sites" % (sites or "other"), len(some),
            sum(k["counts"][0] for k in some), COLUMNS[compiler][0]))
    places = collections.Counter()
    counts = collections.Counter()
    for k in spilling:
        f = k["statement"].rsplit(":", 1)[0]
        area = "/".join(f.split("/")[:3]) if f.startswith("src/") \
            else "/".join(f.split("/")[:2])
        places[area] += k["counts"][0]
        counts[area] += 1
    for area, n in places.most_common():
        lines.append("  %-28s %4d kernels %8d %s (%.0f%%)" % (
            area, counts[area], n, COLUMNS[compiler][0],
            100.0 * n / max(amount, 1)))
    return lines


def report(args):
    output = []
    totals = []
    for compiler in args.compilers:
        kernels = collect(args.work, compiler)
        if kernels is None:
            continue
        with open(os.path.join(args.work, "spills-%s.json" % compiler),
                  "w") as f:
            json.dump(sorted(kernels.values(), key=lambda k: k["kernel"]), f,
                      indent=1)
        output += table(compiler, kernels, args.every) + [""]
        totals += summary(compiler, kernels) + [""]
        record = os.path.join(args.work, compiler, "built.json")
        if os.path.exists(record):
            with open(record) as f:
                failed = [p for p, ok in json.load(f).items() if not ok]
            if failed:
                totals += ["%s: failed to build %s" % (compiler,
                                                       " ".join(failed)), ""]
    text = "\n".join(output + ["## Summary", "", "```"] + totals + ["```"])
    with open(os.path.join(args.work, "spills.md"), "w") as f:
        f.write(text + "\n")
    print(text)


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("work", help="where the builds and the results go")
    p.add_argument("action", choices=["build", "report"])
    p.add_argument("--compilers", nargs="+", choices=COMPILERS,
                   default=COMPILERS)
    p.add_argument("--programs", nargs="+", metavar="NAME",
                   help="only these benchmarks or tests, such as links tdense")
    p.add_argument("--arch", help="the GPU for hip, such as gfx90a")
    p.add_argument("--cpu-arch", default="native",
                   help="the CPU, such as native (the default) or x86-64-v3")
    p.add_argument("--every", action="store_true",
                   help="list the kernels that do not spill as well")
    args = p.parse_args()
    args.work = os.path.abspath(args.work)
    if args.action == "build":
        build(args)
    else:
        report(args)


if __name__ == "__main__":
    main()
