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

proc compile(source, exe: string; variant = "default"; options = "") =
  # Programs built with the same options share their compiled modules.
  let cache = "build/nimcache" / backend / variant

  mkDir cache
  exec "nimony c --nimcache:$1 -d:remixBackend=$2 $3 -o:$4 $5" %
    [cache, backend, options, exe, source]

proc mpi(exe: string; setup = "") =
  exec "env $1 REMIX_EXPECT_RANKS=$3 $2 -n $3 $4" % [setup, launcher, ranks, exe]

proc toolchainId(): string =
  ## What the toolchain is built from. The `remix` script compares it as well.
  result = nimonyCommit & "\n"
  var patches = listFiles(thisDir() / "patches")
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
    for patch in listFiles(thisDir() / "patches"):
      exec "git apply " & quoteShell(patch)
    exec "nim c --hints:off -r src/hastur/hastur build all"
  writeFile(stamp, toolchainId())
  echo "Nimony is ready. To call it directly:"
  echo "  export PATH=", toolchainDir / "bin", ":$PATH"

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
  putEnv("PATH", root / "bin" & ":" & getEnv("PATH"))

task test, "Run the API tests (BACKEND=cpu|hip|cuda|sycl, RANKS=2)":
  useNimony()
  putEnv("OMP_NUM_THREADS", getEnv("OMP_NUM_THREADS", "2"))
  putEnv("HWLOC_COMPONENTS", getEnv("HWLOC_COMPONENTS", "-pci"))

  let
    dir = "tests/nimony"
    bin = "build/tests" / backend
  var failures: seq[string] = @[]

  template check(label: string; body: untyped) =
    echo "Testing ", label, " (", backend, ")"
    try: body
    except OSError: failures.add label

  mkDir bin
  var programs: seq[string] = @[]
  for path in listFiles(dir):
    let name = path.extractFilename
    if name.startsWith("t") and name.endsWith(".nim"):
      programs.add name.changeFileExt("")
  programs.sort()

  for name in programs:
    check name:
      let exe = bin / name

      compile(dir / name & ".nim", exe)
      exec exe
      if name notin ["trandom", "ttensors"]: mpi exe
      if name == "tneighbours":
        for route in ["shared", "mpi"]:
          mpi exe, "REMIX_LOCAL_TRANSPORT=" & route

  # The same expressions through the ordinary eager operators.
  check "texpressions, eager":
    compile(dir / "texpressions.nim", bin / "eager", "eager", "-d:remixNoFusion")
    exec bin / "eager"

  for width in ["1", "8"]:
    let lanes = "-d:RemixLanes=" & width

    check "packing policy, " & width & " lanes":
      compile(
        dir / "fixtures/packingpolicy.nim", bin / "packing" & width,
        "nc5-lanes" & width, lanes & " -d:nc=5"
      )
      mpi bin / "packing" & width
    check "tdense, " & width & " lanes":
      compile(
        dir / "tdense.nim", bin / "dense" & width, "lanes" & width, lanes
      )
      mpi bin / "dense" & width

  check "diagnostics":
    exec "python3 $1/check-execution.py --backend $2" % [dir, backend]

  if failures.len > 0: quit "Failed: " & failures.join("; ")
  echo "All tests passed (", backend, ")"

task transport, "Check the routes of the halo exchange":
  useNimony()
  exec "python3 tests/nimony/test_transport.py --backend " & backend

task grid, "Compare results with a reference build of Grid":
  useNimony()
  for part in ["solve", "algebra", "geometry", "projected"]:
    exec "python3 tests/grid/compare.py --case $1 --backend $2 --ranks $3" %
      [part, backend, ranks]
