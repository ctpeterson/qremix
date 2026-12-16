# file: qremix.nimble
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

version = "0.0.0"
author = "Curtis Taylor Peterson"
description = "Distributed Cartesian lattice fields for Nimony"
license = "MIT"
srcDir = "src"

# Nim builds Nimony and the link driver.
requires "nim >= 2.2.12"

import std/algorithm
import std/os
import std/strutils

const
  nimonyUrl = "https://github.com/nim-lang/nimony.git"
  nimonyCommit = "8510a6a58126017dbf261cf6d3d005e8ef0798fb"

let
  backend = getEnv("BACKEND", "cpu")
  ranks = getEnv("RANKS", "2")
  launcher = getEnv("MPIEXEC", "mpiexec")
  cacheHome = getEnv("XDG_CACHE_HOME", getHomeDir() / ".cache")
  toolchainDir = cacheHome / "qremix" / "nimony"
  testRoot = getEnv("REMIX_TEST_DIR", "build")

proc compile(source, exe: string; variant = "default"; options = "") =
  # Programs built with the same options and C compiler share their compiled
  # modules.
  let
    compiler = getEnv("CC", "clang").extractFilename.replace(' ', '_')
    cache = testRoot / "nimcache" / compiler / backend / variant
    jobs = if getEnv("REMIX_TEST_CASE") == "": "" else: "--parallelBuild:2"

  mkDir cache
  exec "nimony c --nimcache:$1 -d:remixBackend=$2 $3 -o:$4 $5 $6" %
    [quoteShell(cache), backend, options, quoteShell(exe), jobs, quoteShell(source)]

proc mpi(exe: string; setup = "") =
  exec "env $1 REMIX_EXPECT_RANKS=$3 $2 -n $3 $4" %
    [setup, launcher, ranks, exe]

proc cCompiler(): tuple[command, family: string] =
  ## The C compiler that CC names, or else clang, and its family as Nim names it
  result.command = getEnv("CC", "clang")
  result.family =
    if "clang" in gorgeEx(result.command & " --version").output: "clang"
    else: "gcc"

proc toolchainId(): string =
  ## What the toolchain is built from. The `remix` script compares it as well.
  var patches = listFiles(thisDir() / "patches")
  result = nimonyCommit & "\n"
  patches.sort()
  for patch in patches: result.add readFile(patch)

task toolchain, "Build the pinned Nimony compiler with the fixes in patches/":
  let stamp = toolchainDir / "qremix-toolchain"

  if not dirExists(toolchainDir):
    exec "git clone --quiet $1 $2" %
      [getEnv("NIMONY_URL", nimonyUrl), quoteShell(toolchainDir)]
  withDir toolchainDir:
    rmFile stamp
    if gorgeEx("git cat-file -e " & nimonyCommit & "^{commit}").exitCode != 0:
      exec "git fetch --quiet origin"
    # Restoring the pinned sources first makes the task repeatable.
    exec "git checkout --quiet --force " & nimonyCommit
    exec "git submodule --quiet update --init"

    # In the order of their names, as toolchainId reads them
    var patches = listFiles(thisDir() / "patches")
    patches.sort()
    for patch in patches: exec "git apply " & quoteShell(patch)

    # Nim builds Nimony's tools, and Nimony builds the rest, with the C
    # compiler that CC names, clang unless it names another.
    let (cc, family) = cCompiler()
    writeFile "nim.cfg", "cc = $1\n$1.exe = \"$2\"\n$1.linkerexe = \"$2\"\n" %
      [family, cc]
    writeFile "nimony.args", "--cc:" & cc & "\n"
    exec "nim c --hints:off -r src/hastur/hastur build all"
  writeFile(stamp, toolchainId())
  echo "Nimony is ready. To call it directly:"
  echo "  export PATH=", toolchainDir / "bin", ":",
       thisDir() / "src/qremix/compiler", ":$PATH"

# After the toolchain task, which this calls.
proc useNimony() =
  ## Run a task with the Nimony in NIMONY_ROOT, or else with the pinned one,
  ## which is built when it is missing or its pin or patches have changed.
  let
    root = getEnv("NIMONY_ROOT", toolchainDir)
    stamp = toolchainDir / "qremix-toolchain"

  if root == toolchainDir and
      (not fileExists(stamp) or readFile(stamp) != toolchainId()):
    toolchainTask()
  if not fileExists(root / "bin" / "nimony"): quit "No Nimony in " & root
  # Nimony compiles C with the remixcc that nimony.args names.
  putEnv("PATH", root / "bin" & ":" & thisDir() / "src/qremix/compiler" & ":" &
                 getEnv("PATH"))

task test, "Run the API tests (BACKEND=cpu|hip|cuda, RANKS=2)":
  # CI checks the sources once before starting the workers. Each worker
  # uses this same task to compile and run one program or variant at a time.
  let selected = getEnv("REMIX_TEST_CASE")
  if selected == "": exec "python3 tests/check-source.py"
  useNimony()
  putEnv("OMP_NUM_THREADS", getEnv("OMP_NUM_THREADS", "2"))
  putEnv("HWLOC_COMPONENTS", getEnv("HWLOC_COMPONENTS", "-pci"))

  let bin = testRoot / "tests" / backend
  var
    matched = false
    failures: seq[string] = @[]
    programs: seq[string] = @[]

  template check(group, label: string; body: untyped) =
    if selected == "" or selected == group:
      matched = true
      echo "Testing ", label, " (", backend, ")"
      try: body
      except OSError: failures.add label

  mkDir bin
  for area in listDirs("tests"):
    for source in listFiles(area):
      let name = source.extractFilename
      if name.startsWith("t") and name.endsWith(".nim"): programs.add source
  # Joined drivers are generated under the worker's own build directory.
  if selected.parentDir == testRoot / "join" and selected.endsWith(".nim") and
      fileExists(selected):
    programs.add selected
  programs.sort()

  for source in programs:
    let name = source.extractFilename.changeFileExt("")
    check source, source:
      let exe = bin / name

      compile(source, exe)
      exec exe
      if name notin ["trandom", "ttensors"]: mpi exe
      if name in ["tneighbours", "tstencil"]:
        for route in ["shared", "mpi"]:
          mpi exe, "REMIX_LOCAL_TRANSPORT=" & route
      if backend != "cpu":
        # Nothing stays on the device between execution contexts.
        exec "env REMIX_DEVICE_MEMORY=0 " & exe
        if name notin ["trandom", "ttensors"]:
          mpi exe, "REMIX_DEVICE_MEMORY=0"
        if name == "tmemory": exec "env REMIX_DEVICE_MEMORY=64K " & exe
        # The first rank exchanges from the host, others from the device.
        if name in ["tmemory", "tneighbours", "tstencil"]:
          let start =
            "test \"${OMPI_COMM_WORLD_RANK:-$PMI_RANK}\" = 0 && " &
            "export REMIX_DEVICE_MEMORY=0; exec " & exe
          exec launcher & " -n " & ranks & " sh -c " & quoteShell(start)

  check "tests/io/tfieldio.nim", "file formats":
    exec "env MPIEXEC=$1 python3 tests/io/check-files.py $2 --ranks $3" %
      [launcher, bin / "tfieldio", ranks]

  # The same expressions through the ordinary eager operators.
  check "eager", "texpressions, eager":
    compile("tests/field/texpressions.nim", bin / "eager", "eager",
            "-d:remixNoFusion")
    exec bin / "eager"

  # The same choices through the eager operators, which open their targets
  # to be overwritten.
  check "eager", "tchoices, eager":
    compile("tests/field/tchoices.nim", bin / "choices", "choices",
            "-d:remixNoFusion -d:remixCheckDiscard")
    exec bin / "choices"

  for width in ["1", "8"]:
    let lanes = "-d:RemixLanes=" & width

    check "lanes" & width, "packing policy, " & width & " lanes":
      compile(
        "tests/field/fixtures/packingpolicy.nim", bin / "packing" & width,
        "nc5-lanes" & width, lanes & " -d:nc=5"
      )
      mpi bin / "packing" & width
    for source in [
      "tests/backend/tdense.nim",
      "tests/comms/tstencil.nim",
      "tests/field/tblocks.nim",
      "tests/field/tchoices.nim"
    ]:
      let name = source.extractFilename.changeFileExt("")
      check "lanes" & width, name & ", " & width & " lanes":
        compile(source, bin / name & width, "lanes" & width, lanes)
        mpi bin / name & width

  # The compiler must not reuse what an edit has made out of date.
  check "rebuilds", "rebuilds": exec "python3 tests/check-rebuilds.py"

  check "diagnostics", "diagnostics":
    exec "python3 tests/backend/check-execution.py --backend " & backend

  if not matched: quit "Unknown test case: " & selected
  if failures.len > 0: quit "Failed: " & failures.join("; ")
  echo "All tests passed (", backend, ")"

task transport, "Check the routes of the halo exchange":
  useNimony()
  exec "python3 tests/comms/test_transport.py --backend " & backend

task grid, "Compare results with a reference build of Grid":
  useNimony()
  for part in ["solve", "algebra", "geometry", "projected"]:
    exec "python3 tests/grid/compare.py --case $1 --backend $2 --ranks $3" %
      [part, backend, ranks]

task crush, "Run TestU01 on scalar and site-interleaved generators":
  useNimony()
  exec "python3 tests/rng/testu01/run.py"
