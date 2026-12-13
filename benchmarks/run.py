#!/usr/bin/env python3
# file: benchmarks/run.py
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

"""Build and run the benchmarks of QrEmiX, Grid and QEX, and compare them.

    run.py machines/local/desktop.ini build
    run.py machines/local/desktop.ini run --lattice 8.8.8.8 --threads 8
    run.py machines/local/desktop.ini report results.jsonl

A machine's file has the commands that build and run the programs there. See
README.md.
"""

import argparse
import configparser
import datetime
import json
import math
import os
import re
import signal
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
# QrEmiX's compiler driver, which nimony.args names
os.environ["PATH"] = os.pathsep.join(
    [os.path.join(ROOT, "src", "qremix", "compiler"), os.environ["PATH"]])
CODES = ["qremix", "grid", "qex"]
NAMES = {"qremix": "QrEmiX", "grid": "Grid", "qex": "QEX"}
PROGRAMS = ["links", "scalar", "staggered", "wilson", "algebra", "noise",
            "files"]

# Two libraries may round differently, and a solver's last iteration can be one
# more or less. These are relative, and the trajectories are small differences
# of large numbers.
CLOSE = 1e-9
CLOSE_FOR = {"trajectory": 1e-6, "scalar trajectory": 1e-6,
             "topological charge": 1e-6, "staggered solve": 1e-6}


def fail(text):
    sys.exit("run.py: " + text)


class Machine:
    """The commands of a machine's file, which can refer to these names:

    {root} of this repository, {work} directory, {program}, {binary},
    {lattice}, {grid} of ranks, {ranks}, {threads}, {directory} of gauge
    fields, {arguments} of the program, {last} thread counted from 0, and any
    name in [machine] or the library's section.
    """

    def __init__(self, path):
        self.file = configparser.RawConfigParser()
        self.file.optionxform = str
        if not self.file.read(path):
            fail("cannot read " + path)
        machine = dict(self.file.items("machine"))
        self.name = machine.get("name", os.path.basename(path)[:-4])
        self.values = {k: os.path.expandvars(os.path.expanduser(v))
                       for k, v in machine.items()}
        self.values["root"] = ROOT
        self.values["work"] = os.path.abspath(
            self.fill(self.values.get("work", "{root}/build/benchmarks")))
        self.values.setdefault("directory", self.values["work"] + "/links")
        self.values["directory"] = self.fill(self.values["directory"])

    def fill(self, text, **more):
        """Replace {name}. Other braces belong to the shell."""
        values = dict(self.values, **more)
        for _ in range(4):
            new = re.sub(r"\{(\w+)\}",
                         lambda m: str(values.get(m.group(1), m.group(0))),
                         text)
            if new == text:
                break
            text = new
        return text

    def has(self, code, backend):
        return self.file.has_section(code + "." + backend)

    def get(self, code, backend, name, otherwise=""):
        section = code + "." + backend
        if self.file.has_option(section, name):
            return self.file.get(section, name)
        if self.file.has_option("machine", name):
            return self.file.get("machine", name)
        return otherwise

    def programs(self, code, backend):
        listed = self.get(code, backend, "programs", " ".join(PROGRAMS))
        return listed.split()

    def command(self, code, backend, kind, program, **more):
        source = self.get(code, backend, "source", "{program}")
        own = dict(self.file.items(code + "." + backend))
        own.pop("binary", None)
        more = dict(own, **more)
        more.update(program=program, code=code, backend=backend)
        more["last"] = more.get("threads", 1) - 1
        more["source"] = self.fill(source, **more)
        more["binary"] = self.fill(
            self.get(code, backend, "binary"), **more)
        text = self.get(code, backend, kind)
        if not text:
            fail("no '%s' in [%s.%s]" % (kind, code, backend))
        return self.fill(text.replace("\n", " "), **more)


def shell(command, seconds, log=None, quiet=False):
    """Run a command. Return its output, or None if it fails."""
    process = subprocess.Popen(
        command, shell=True, cwd=ROOT, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        universal_newlines=True, executable="/bin/bash",
        start_new_session=True)
    try:
        output = process.communicate(timeout=seconds)[0]
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        output = process.communicate()[0] + "\n(stopped after %d s)" % seconds
    if log:
        with open(log, "w") as f:
            f.write("$ " + command + "\n" + output)
    if process.returncode != 0:
        if not quiet:
            print("failed (%s): %s" % (process.returncode, command))
            print("\n".join("    " + x for x in output.split("\n")[-12:]))
        return None
    return output


def chosen(machine, options):
    """The codes and programs to use"""
    for code in options.codes:
        if not machine.has(code, options.backend):
            if options.codes != CODES:
                fail("%s does not have [%s.%s]" % (
                    machine.name, code, options.backend))
            continue
        for program in machine.programs(code, options.backend):
            if program in options.programs:
                yield code, program


def build(machine, options):
    os.makedirs(machine.values["work"] + "/logs", exist_ok=True)
    failed = []
    programs = [(code, options.backend, program)
                for code, program in chosen(machine, options)]
    if "qremix" in options.codes and machine.has("qremix", "cpu"):
        programs.insert(0, ("qremix", "cpu", "configuration"))
    for code, backend, program in programs:
        command = machine.command(code, backend, "build", program)
        if options.show:
            print(command)
            continue
        print("building %s %s for %s" % (NAMES[code], program, backend))
        sys.stdout.flush()
        log = "%s/logs/build-%s-%s-%s.txt" % (
            machine.values["work"], code, backend, program)
        if shell(command, options.limit, log) is None:
            failed.append("%s %s" % (NAMES[code], program))
    if failed:
        fail("could not build " + ", ".join(failed))


def arguments(machine, options, code, lattice, grid):
    text = " ".join([lattice, grid, machine.values["directory"]])
    extra = machine.get(code, options.backend, "options")
    if volume(grid) > 1:
        extra += " " + machine.get(code, options.backend, "options_ranks")
    return text + " " + machine.fill(extra, threads=options.threads)


def volume(text):
    result = 1
    for x in text.split("."):
        result *= int(x)
    return result


def launch(machine, options, code, program, lattice, grid, log):
    kind = "run" if volume(grid) == 1 else "run_ranks"
    command = machine.command(
        code, options.backend, kind, program, lattice=lattice, grid=grid,
        ranks=volume(grid), threads=options.threads,
        arguments=arguments(machine, options, code, lattice, grid))
    if options.show:
        print(command)
        return None
    output = shell(command, options.limit, log)
    if output is None:
        return None
    times, values = {}, {}
    for line in output.split("\n"):
        m = re.match(r"(time|value) (.*) (\S+)\s*$", line)
        if not m:
            continue
        try:
            number = float(m.group(3))
        except ValueError:
            continue
        if m.group(1) == "time":
            times.setdefault(m.group(2), []).append(number)
        else:
            values[m.group(2)] = number
    if not times:
        print("no timings: " + command)
        return None
    return {"times": times, "values": values}


def field(machine, options, lattice):
    """Make the gauge field that all the codes read."""
    directory = machine.values["directory"]
    os.makedirs(directory, exist_ok=True)
    names = [directory + "/links" + lattice + x for x in (".lime", ".nersc")]
    if options.show or all(os.path.exists(x) for x in names):
        return
    print("making the gauge field for " + lattice)
    command = machine.command(
        "qremix", "cpu", "run", "configuration", lattice=lattice,
        grid="1.1.1.1", ranks=1, threads=options.threads,
        arguments="%s 1.1.1.1 %s" % (lattice, directory))
    if shell(command, options.limit) is None:
        fail("could not make the gauge field")


def words(command):
    """What a command prints, if it works"""
    try:
        return subprocess.check_output(
            command, shell=True, cwd=ROOT, stderr=subprocess.DEVNULL,
            universal_newlines=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def about(machine, options):
    # Results may be shared, so they say nothing else about the machine.
    return {
        "machine": machine.name,
        "date": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "backend": options.backend,
        "commit": words("git rev-parse --short HEAD"),
        "changed": bool(words("git status --porcelain src benchmarks")),
        "versions": {code: machine.get(code, options.backend, "version")
                     for code in CODES if machine.has(code, options.backend)},
    }


def run(machine, options):
    os.makedirs(machine.values["work"] + "/logs", exist_ok=True)
    results = options.results or "%s/results-%s-%s.jsonl" % (
        machine.values["work"], options.backend,
        datetime.datetime.now().strftime("%Y%m%d-%H%M"))
    work = list(chosen(machine, options))
    gpus = int(machine.values.get("gpus", 1))
    if options.backend == "gpu" and gpus == 1 and any(
            volume(g) > 1 for g in options.ranks):
        print("several ranks on one GPU compete for it: "
              "their timings mean little")
    with open(os.devnull if options.show else results, "a") as out:
        info = about(machine, options)
        failures = 0
        for lattice in options.lattice:
            field(machine, options, lattice)
            for grid in options.ranks:
                for again in range(options.repeat):
                    # The codes take turns, so that a slow spell of the
                    # machine does not hit one of them alone.
                    for program in options.programs:
                        for code, name in work:
                            most = machine.get(
                                code, options.backend, "most_ranks")
                            if name != program or (
                                    most and volume(grid) > int(most)):
                                continue
                            log = "%s/logs/%s-%s-%s-%s.txt" % (
                                machine.values["work"], code,
                                options.backend, program, lattice)
                            got = launch(machine, options, code, program,
                                         lattice, grid, log)
                            if got is None:
                                failures += not options.show
                                continue
                            record = dict(
                                info, code=code, program=program,
                                lattice=lattice, ranks=grid,
                                threads=options.threads, **got)
                            out.write(json.dumps(record) + "\n")
                            out.flush()
                            print("ran %s %s on %s, %s ranks" % (
                                NAMES[code], program, lattice, grid))
                            sys.stdout.flush()
    if options.show:
        return
    print("\nresults in " + results)
    text, wrong = summary([results])
    print(text)
    if failures:
        print("%d runs failed" % failures)
    if failures or wrong:
        sys.exit(1)


def load(paths):
    records = []
    for path in paths:
        with open(path) as f:
            records += [json.loads(x) for x in f if x.strip()]
    return records


def median(numbers):
    x = sorted(numbers)
    return (x[(len(x) - 1)//2] + x[len(x)//2])/2


def number(seconds):
    us = 1e6*seconds
    if us >= 99.95:
        return "%.0f" % us
    return ("%.1f" if us >= 9.995 else "%.2f") % us


def mean(ratios):
    return math.exp(sum(math.log(x) for x in ratios)/len(ratios))


def setting(record):
    return (record["machine"], record["backend"], record["lattice"],
            record["ranks"], record["threads"])


def summary(paths):
    """Tables of the best times, and whether some value is wrong"""
    groups = {}
    for record in load(paths):
        groups.setdefault(setting(record), []).append(record)
    text, wrong = [], False
    for key in groups:
        machine, backend, lattice, ranks, threads = key
        records = groups[key]
        times, values, order = {}, {}, []
        for r in records:
            for case in r["times"]:
                if case not in order:
                    order.append(case)
                times.setdefault((r["code"], case), []).extend(
                    r["times"][case])
            for name in r["values"]:
                values.setdefault(name, {})[r["code"]] = r["values"][name]
        order.sort(key=lambda c: min(
            [PROGRAMS.index(r["program"]) for r in records
             if c in r["times"]]))
        codes = [c for c in CODES if any(r["code"] == c for r in records)]
        others = [c for c in codes if c != "qremix"]

        text.append("## %s, %s: lattice %s, ranks %s, %s threads" % (
            machine, backend.upper(), lattice, ranks, threads))
        text.append("")
        text.append("Microseconds, the best of all batches. The last columns "
                    "say how many times as long the others take as QrEmiX.")
        text.append("")
        head = ["case"] + [NAMES[c] for c in codes]
        if "qremix" in codes:
            head += [NAMES[c] + " / QrEmiX" for c in others]
        text.append("| " + " | ".join(head) + " |")
        text.append("|" + " --- |" + " ---: |"*(len(head) - 1))
        ratios = {c: [] for c in others}
        noisy = []
        for case in order:
            best = {c: min(times[c, case]) for c in codes
                    if (c, case) in times}
            for c in best:
                if median(times[c, case]) > 1.2*best[c]:
                    noisy.append("%s of %s" % (case, NAMES[c]))
            row = [case] + [number(best[c]) if c in best else ""
                            for c in codes]
            if "qremix" in codes:
                for c in others:
                    if c in best and "qremix" in best:
                        ratio = best[c]/best["qremix"]
                        ratios[c].append(ratio)
                        shown = "%.2f" % ratio
                        row.append("**%s**" % shown if ratio < 0.95
                                   else shown)
                    else:
                        row.append("")
            text.append("| " + " | ".join(row) + " |")
        text.append("")
        for c in others:
            if ratios[c]:
                faster = sum(x > 1.05 for x in ratios[c])
                slower = sum(x < 0.95 for x in ratios[c])
                text.append(
                    "Against %s: faster in %d cases, slower in %d (bold), "
                    "about equal in %d. The geometric mean of the ratios is "
                    "%.2f." % (NAMES[c], faster, slower,
                               len(ratios[c]) - faster - slower,
                               mean(ratios[c])))
                text.append("")
        if noisy:
            text.append("The median is over 20%% above the best for: %s."
                        % ", ".join(noisy))
            text.append("")

        bad = []
        for name in sorted(values):
            got = values[name]
            near = CLOSE_FOR.get(name, CLOSE)
            first = got[codes[0]] if codes[0] in got else list(
                got.values())[0]
            if "iterations" in name:
                apart = [c for c in got if abs(got[c] - first) > 1]
            else:
                # Not a comparison that a nan passes
                apart = [c for c in got
                         if not abs(got[c] - first) <= near*abs(first)]
            if apart:
                bad.append("%s: %s" % (name, ", ".join(
                    "%s %.15g" % (NAMES[c], got[c]) for c in got)))
        if bad:
            wrong = True
            text.append("**The codes computed different numbers:**")
            text.append("")
            text += ["- " + x for x in bad]
        elif any(len(x) > 1 for x in values.values()):
            text.append("All the codes computed the same %d numbers." % len(
                [x for x in values.values() if len(x) > 1]))
        text.append("")
    return "\n".join(text), wrong


def against(before, after):
    """How QrEmiX changed between two sets of results"""
    def best(path):
        found = {}
        for r in load([path]):
            if r["code"] == "qremix":
                for case in r["times"]:
                    key = setting(r)[1:] + (case,)
                    found[key] = min(r["times"][case] +
                                     [found.get(key, math.inf)])
        return found
    old, new = best(before), best(after)
    lines = ["| backend | lattice | ranks | threads | case | before | after "
             "| speedup |",
             "| --- | --- | --- | --- | --- | ---: | ---: | ---: |"]
    for key in new:
        if key in old:
            lines.append("| %s | %s | %s | %.2f |" % (
                " | ".join(map(str, key)), number(old[key]),
                number(new[key]), old[key]/new[key]))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n")[0])
    parser.add_argument("machine", help="a file in machines/")
    parser.add_argument("action", choices=["build", "run", "report",
                                           "compare"])
    parser.add_argument("files", nargs="*", help="results to report")
    parser.add_argument("--backend", choices=["cpu", "gpu"], default="cpu")
    parser.add_argument("--codes", nargs="+", choices=CODES, default=CODES)
    parser.add_argument("--programs", nargs="+", choices=PROGRAMS,
                        default=PROGRAMS)
    parser.add_argument("--lattice", nargs="+", default=["8.8.8.8"])
    parser.add_argument("--ranks", nargs="+", default=["1.1.1.1"],
                        help="grids of ranks")
    parser.add_argument("--threads", type=int, default=1,
                        help="threads of each rank")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--limit", type=int, default=1800,
                        help="seconds for one command")
    parser.add_argument("--results", help="file to add results to")
    parser.add_argument("--show", action="store_true",
                        help="print the commands and run none")
    options = parser.parse_args()
    for text in options.lattice + options.ranks:
        if not re.match(r"\d+(\.\d+){3}$", text):
            parser.error("'%s' is not like 8.8.8.16" % text)

    if options.action == "report":
        text, wrong = summary(options.files)
        print(text)
        sys.exit(1 if wrong else 0)
    if options.action == "compare":
        if len(options.files) != 2:
            parser.error("compare needs two files")
        print(against(*options.files))
        return
    machine = Machine(options.machine)
    if options.action == "build":
        build(machine, options)
    else:
        run(machine, options)


if __name__ == "__main__":
    main()
