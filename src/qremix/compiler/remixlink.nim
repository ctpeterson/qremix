#[
file: src/qremix/compiler/remixlink.nim

The MIT License (MIT)

Copyright (c) 2026 Curtis Taylor Peterson

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
]#

## Link driver for QrEmiX programs. `backend/target.nim` names it in a `bundle`
## pragma, so Nimony builds it with Nim and runs it as the last build step:
##
##   remixlink <manifest> <executable>
##
## It compiles the program's device kernels with the compiler of the GPU, puts
## the result into an object, and passes everything to Nimony's own linker.

import deviceclosure
import nifbuilder
import nifcore
import nifcoreparse

import std/hashes
import std/os
import std/osproc
import std/strutils

const nimonyBin {.strdefine.} = ""

# What the kernels of reductions and their ways to join two results are called
const
  Reducing = "remix_device_reduce_"
  Joining = "remix_device_join_"

type
  LinkFile = object
    ## An object, with flags of its own
    path: string
    flags: seq[string]
  Program = object
    ## What the link manifest says. `backend` (cpu, hip or cuda) and `arch`
    ## come from its --remixBackend and --remixArch flags.
    apptype, linker, output: string
    objects: seq[LinkFile]
    flags: seq[string]
    backend, arch: string

proc fail(message: string) {.noreturn.} = quit "remixlink: " & message

proc run(command: string; args: varargs[string]) =
  # A command may carry flags of its own, as in HIPCC="hipcc --verbose".
  let line = command & " " & quoteShellCommand(args)

  if execShellCmd(line) != 0: fail "command failed: " & line

proc strings(c: var Cursor; pool: Pool): seq[string] =
  ## The string literals under the current tag.
  result = @[]
  c.into:
    while c.hasMore:
      if c.kind == StrLit: result.add strVal(c, pool)
      skip c

proc readFile(p: var Program; c: var Cursor; tags: TagPool; pool: Pool) =
  var
    file = LinkFile()
    kind = ""

  c.into:
    while c.hasMore:
      if c.kind == StrLit:
        file.path = strVal(c, pool)
        skip c
      elif c.kind == TagLit and tags.tagName(c.cursorTagId) == "kind":
        kind = strings(c, pool).join("")
      elif c.kind == TagLit and tags.tagName(c.cursorTagId) == "flags":
        file.flags = strings(c, pool)
      else: skip c
  if kind == "obj": p.objects.add file

proc readManifest(path: string): Program =
  result = Program(backend: "cpu")
  var
    buffer = parseFromFile(path)
    c = beginRead(buffer)

  c.into:
    while c.hasMore:
      if c.kind != TagLit:
        skip c
        continue
      case buffer.tags.tagName(c.cursorTagId)
      of "apptype": result.apptype = strings(c, buffer.pool).join("")
      of "linker": result.linker = strings(c, buffer.pool).join("")
      of "output": result.output = strings(c, buffer.pool).join("")
      of "file": result.readFile(c, buffer.tags, buffer.pool)
      of "flags":
        for flag in strings(c, buffer.pool):
          if flag.startsWith("--remixBackend:"):
            result.backend = flag.split(':', 1)[1]
          elif flag.startsWith("--remixArch:"):
            result.arch = flag.split(':', 1)[1]
          else: result.flags.add flag
      else: skip c

proc link(p: Program; manifest: string) =
  ## Let Nimony's linker finish a program that has only ordinary objects.
  var b = nifbuilder.open(manifest)

  b.addHeader()
  b.withTree "link":
    b.withTree "apptype": b.addStrLit p.apptype
    if p.linker.len > 0:
      b.withTree "linker": b.addStrLit p.linker
    b.withTree "output": b.addStrLit p.output
    for file in p.objects:
      b.withTree "file":
        b.addStrLit file.path
        b.withTree "kind": b.addStrLit "obj"
        if file.flags.len > 0:
          b.withTree "flags":
            for flag in file.flags: b.addStrLit flag
    if p.flags.len > 0:
      b.withTree "flags":
        for flag in p.flags: b.addStrLit flag
  b.close()
  run quoteShell(nimonyBin / "niflink"), manifest, p.output

proc reduction(site, join: string): string =
  ## C++ that runs a kernel for sites next to each other in a group of threads,
  ## and joins what they return in pairs.
  result = """

extern "C" __global__ void K_$1(
    Captures<decltype(&program::$1)>::type captures, int64_t count,
    int64_t groups, Captures<decltype(&program::$1)>::result* results,
    Captures<decltype(&program::$1)>::result start) {
  using Result = Captures<decltype(&program::$1)>::result;
  constexpr int places = placesFor(sizeof(Result));
  __shared__ Result shared[places];
  const int64_t blocks = (count + 255)/256, group = blockIdx.x;
  const int64_t first = group*blocks/groups*256;
  const int64_t last = (group + 1)*blocks/groups*256;
  const int64_t past = last < count ? last : count;
  const int thread = threadIdx.x;

  Result mine = start;
  for (int64_t i = first + thread; i < past; i += 256) {
    REMIX_BODY program::$1(&captures, i, &mine);
  }

  for (int half = 128; half > 0; half /= 2) {
    for (int part = 0; part < half; part += places) {
      const int from = thread - half - part, to = thread - part;
      const int some = half < places ? half : places;
      if (from >= 0 && from < some) shared[from] = mine;
      __syncthreads();
      if (to >= 0 && to < some) {
        REMIX_BODY program::$2(&mine, &shared[to]);
      }
      __syncthreads();
    }
  }
  if (thread == 0) results[group] = mine;
}
""" % [site, join]

proc entryPoints(kernels: seq[string]): string =
  ## C++ that runs each kernel once for every thread of the device.
  result = """
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#ifdef __CUDACC__
#define __builtin_trap __trap
#else
#include <hip/hip_runtime.h>
#endif

// A kernel's body is a function that its entry point calls. HIP's clang
// leaves a large body out of line, and a device function of more than
// 128 KiB of code can lose its return address to the long branches that it
// needs; folded into the entry point, the body has none to lose.
#ifdef __HIP__
#define REMIX_BODY [[clang::always_inline]]
#else
#define REMIX_BODY
#endif

#undef _GNU_SOURCE
namespace program {
#ifdef __clang__
#pragma clang force_cuda_host_device begin
#endif
#include "device.cpp"
#ifdef __clang__
#pragma clang force_cuda_host_device end
#endif
}

// How much memory threads share, which devices have little of
constexpr int placesFor(size_t bytes) {
  int count = 128;
  while (count > 1 && count*bytes > 32768) count /= 2;
  return count;
}

template<class Kernel> struct Captures;
template<class T> struct Captures<void(*)(T*, int64_t)> { using type = T; };
template<class T, class R> struct Captures<void(*)(T*, int64_t, R*)> {
  using type = T;
  using result = R;
};
"""

  for name in kernels:
    if name.startsWith(Joining): continue
    if name.startsWith(Reducing):
      result.add reduction(name, Joining & name.substr(Reducing.len))
      continue
    result.add """

extern "C" __global__ void K_$1(
    Captures<decltype(&program::$1)>::type captures, int64_t count) {
  const int64_t index = int64_t(blockIdx.x)*blockDim.x + threadIdx.x;
  if (index < count) { REMIX_BODY program::$1(&captures, index); }
}
""" % name

proc compiler(p: Program): string =
  ## The device compiler that HIPCC or CUDACXX names, or else LLVM's: hipcc,
  ## ROCm's driver of its clang, or clang++
  case p.backend
  of "hip": getEnv("HIPCC", "hipcc")
  of "cuda": getEnv("CUDACXX", "clang++")
  else: fail "unknown backend " & p.backend

proc gpuRoot(p: Program): string =
  ## Where ROCm or CUDA is
  if p.backend == "hip":
    let found = execCmdEx("hipconfig --rocmpath 2>/dev/null")
    getEnv("ROCM_PATH",
           if found.exitCode == 0: found.output.strip else: "/opt/rocm")
  else:
    let nvcc = findExe("nvcc")
    getEnv("CUDA_HOME",
           if nvcc.len > 0: nvcc.parentDir.parentDir else: "/usr/local/cuda")

proc compilerFlags(p: Program): seq[string] =
  ## How to make a device image: hipcc and nvcc have flags of their own, and
  ## any other compiler is taken to be a clang.
  let
    name = p.compiler.splitWhitespace[0].extractFilename
    arch = if p.arch.len > 0: p.arch else: "native"
    root = p.gpuRoot
  result = @["-O3", "-std=c++17"]
  if name.startsWith("nvcc"):
    # The C++ compiler that nvcc runs for the host is the one CXX names.
    result.add ["-ccbin", getEnv("CXX", "clang++"), "-fatbin",
                "--expt-relaxed-constexpr", "--diag-suppress=177", "-x", "cu"]
    if p.arch.len > 0: result.add "-arch=" & p.arch
  else:
    result.add "--offload-arch=" & arch
    if name.startsWith("hipcc"): result.add "--genco"
    else:
      result.add "--cuda-device-only"
      let flag = if p.backend == "hip": "--rocm-path=" else: "--cuda-path="
      if dirExists(root): result.add flag & root
    result.add ["-x", if p.backend == "hip": "hip" else: "cuda"]

proc libraryPaths(p: Program): seq[string] =
  ## Find the GPU's libraries: its driver, and those that modules link with
  ## {.passL.}, such as the BLAS of the GPU's vendor.
  let path = p.gpuRoot / (if p.backend == "hip": "lib" else: "lib64")

  if dirExists(path): @["-L" & path, "-Wl,-rpath," & path] else: @[]

proc driverFlags(p: Program): seq[string] =
  ## Link the driver of the GPU.
  p.libraryPaths &
    (if p.backend == "hip": @["-lamdhip64"] else: @["-lcudart", "-lcuda"])

proc addKernels(p: var Program; kernels: seq[string]; work: string) =
  ## Compile the kernels in device.cpp. Programs change more often than their
  ## kernels do.
  let
    source = work / "kernels.cpp"
    text = entryPoints(kernels)
    args = p.compilerFlags & @[source]
    inputs = [p.compiler, args.join("\0"), text, readFile(work / "device.cpp")]
    key = toHex(hash(inputs.join("\0")))
    image = work / "kernels-" & key
    assembly = work / "kernels.s"
    obj = image & ".o"

  if not fileExists(obj):
    for old in walkFiles(work / "kernels-*"): removeFile old
    writeFile source, text
    run p.compiler, args & @["-o", image]
    writeFile assembly, """
  .section .rodata
  .balign 4096
  .globl remix_kernels
remix_kernels:
  .incbin "$1"
  .section .note.GNU-stack,"",@progbits
""" % image
    run p.linker, "-c", assembly, "-o", obj
  p.objects.add LinkFile(path: obj)
  p.flags.add p.driverFlags

proc main() =
  if paramCount() != 2: fail "usage: remixlink <manifest> <executable>"
  let
    manifest = absolutePath(paramStr(1))
    work = manifest.parentDir / "remix"
  var p = readManifest(paramStr(1))

  p.output = paramStr(2)
  createDir(work)

  # Nimony also links the programs that evaluate constants. They run on the
  # host while the application is still being compiled and have no runtime.
  if ".eval" & DirSep notin manifest:
    let
      main = manifest.replace(".linkmanifest.nif", ".c.nif")
      device = work / "device.c.nif"
    var objects: seq[string] = @[]

    for file in p.objects: objects.add file.path
    let kernels = writeDeviceClosure(main, device, objects,
      cuda = p.backend == "cuda", accelerator = p.backend != "cpu",
      library = expandFilename(nimonyBin.parentDir / "lib") & DirSep)

    # The compiler driver of QrEmiX links MPI's libraries as well.
    p.linker = currentSourcePath().parentDir / "remixcc"
    p.flags.add ["-lm", "-ldl"]
    if p.backend != "cpu":
      run quoteShell(nimonyBin / "lengc"), "cpp", "--compileOnly",
        "--nimcache:" & work, device
      p.addKernels(kernels, work)
  elif p.backend != "cpu":
    # They still link the libraries that the program's modules ask for.
    p.flags.add p.libraryPaths

  link(p, work / "link.nif")

main()
