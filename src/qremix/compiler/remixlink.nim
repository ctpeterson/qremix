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
## It extracts the device kernels, compiles them with the native runtime for
## the chosen target, and passes everything to Nimony's own linker.

import deviceclosure
import nifbuilder
import nifcore
import nifcoreparse

import std/hashes
import std/os
import std/osproc
import std/strutils
import std/times

const nimonyBin {.strdefine.} = ""

type
  LinkFile = object
    path: string
    flags: seq[string]
  Program = object
    apptype, linker, output: string
    objects: seq[LinkFile]
    sources: seq[string] ## native sources and headers of the runtime
    flags: seq[string]
    backend, arch: string
    checkDiscard: bool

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
  if kind == "obj":
    if file.path.splitFile.ext in [".cpp", ".hpp", ".h", ".inc"]:
      p.sources.add file.path
    else: p.objects.add file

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
          elif flag == "--remixCheckDiscard": result.checkDiscard = true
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

proc mpiFlags(kind: string): seq[string] =
  ## Flags an MPI wrapper adds when it compiles or links C++.
  # Warnings go to the standard error stream. They are not flags.
  let
    wrapper = getEnv("MPICXX", "mpicxx")
    options = {poEvalCommand, poUsePath}
    openmpi = execCmdEx(wrapper & " --showme:" & kind & " 2>/dev/null", options)

  if openmpi.exitCode == 0: return parseCmdLine(openmpi.output.strip)

  let mpich = execCmdEx(wrapper & " -show 2>/dev/null", options)
  if mpich.exitCode != 0: fail "cannot run " & wrapper
  parseCmdLine(mpich.output.strip)[1..^1]

proc dispatcher(kernels: seq[string]; backend: string): string =
  ## C++ that starts the kernel named at run time.
  var o: seq[string] = @[]

  for name in kernels:
    o.add "using Cap_$1=Capture<decltype(&$1)>::type;" % name
    o.add "static_assert(std::is_trivially_copyable<Cap_$1>::value," % name
    o.add "  \"kernel capture must be POD\");"
    if backend in ["hip", "cuda"]:
      o.add "__global__ void K_$1(Cap_$1 cap, int64_t n) {" % name
      o.add " int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;"
      o.add " if(i<n) $1(&cap,i); }" % name
  o.add "static void dispatch(Context& c, const char* name, void* env,"
  o.add "                     size_t bytes, int64_t n) {"
  for name in kernels:
    o.add "if(std::strcmp(name,\"$1\")==0) {" % name
    o.add "if(bytes!=sizeof(Cap_$1))" % name
    o.add "  fail(\"kernel capture ABI mismatch\");"
    o.add "Cap_$1 cap; std::memcpy(&cap,env,bytes);" % name
    if backend == "sycl":
      o.add "c.event=runtime().queue.parallel_for(sycl::range<1>(n),"
      o.add "  [=](sycl::id<1> j){ auto local=cap; $1(&local,int64_t(j[0]));" %
        name
      o.add "  });"
    else:
      o.add "K_$1<<<(n+255)/256,256,0,runtime().stream>>>(cap,n);" % name
      o.add "check($1GetLastError());" % backend
      o.add "check($1EventRecord(c.event,runtime().stream));" % backend
    o.add "return; }"
  o.add "fail(\"unknown accelerator kernel\"); }"
  o.join("\n") & "\n"

proc compiler(p: Program): string =
  case p.backend
  of "cpu": getEnv("MPICXX", "mpicxx")
  of "hip": getEnv("HIPCC", "hipcc")
  of "sycl": getEnv("ACPP", "acpp")
  of "cuda":
    let nvcc = findExe("nvcc")
    getEnv("CUDACXX", if nvcc.len > 0: nvcc else: "/usr/local/cuda/bin/nvcc")
  else: fail "unknown backend " & p.backend

proc targetFlags(p: Program): seq[string] =
  case p.backend
  of "hip":
    @["-fopenmp", "-Wno-macro-redefined",
      "--offload-arch=" & (if p.arch.len > 0: p.arch else: "native")]
  of "sycl":
    @["-fopenmp", "-Wno-macro-redefined",
      "--acpp-targets=" & (if p.arch.len > 0: p.arch else: "generic")]
  of "cuda":
    @["-Xcompiler=-fopenmp", "--expt-relaxed-constexpr",
      "--diag-suppress=177"] &
      (if p.arch.len > 0: @["-arch=" & p.arch] else: @[])
  else: @["-fopenmp"]

proc newest(paths: seq[string]): Time =
  result = getLastModificationTime(paths[0])
  for path in paths: result = max(result, getLastModificationTime(path))

proc compileNative(
  p: var Program;
  name, command: string;
  flags: seq[string];
  shared: string;
  work: string
) =
  ## Compile one native source. The object of a source which does not depend on
  ## the program is kept in `shared` for the next program.
  var source = ""

  for path in p.sources:
    if path.extractFilename == name: source = path
  if source.len == 0: fail "the manifest lacks " & name

  let
    args = flags & @["-c", source]
    key = toHex(hash(command & "\0" & args.join("\0")))
    reuse = shared.len > 0
    obj = (if reuse: shared else: work) / name.changeFileExt(key & ".o")

  if not reuse or not fileExists(obj) or
      getLastModificationTime(obj) <= newest(p.sources):
    run command, args & @["-o", obj]
  p.objects.add LinkFile(path: obj)

proc main() =
  if paramCount() != 2: fail "usage: remixlink <manifest> <executable>"
  var p = readManifest(paramStr(1))
  let
    manifest = absolutePath(paramStr(1))
    work = manifest.parentDir / "remix"

  p.output = paramStr(2)
  createDir(work)

  # Nimony also links the programs that evaluate constants. They run on the
  # host while the application is still being compiled and have no runtime.
  if ".eval" & DirSep notin manifest:
    var objects: seq[string] = @[]
    for file in p.objects: objects.add file.path

    let
      main = manifest.replace(".linkmanifest.nif", ".c.nif")
      device = work / "device.c.nif"
      kernels = writeDeviceClosure(main, device, objects, p.backend == "cuda")
      onHost = p.backend == "cpu"
      shared = manifest.parentDir.parentDir / "remix"
      mpicxx = getEnv("MPICXX", "mpicxx")
      flags = @["-O3", "-std=c++17"]

    createDir(shared)
    if not onHost:
      run quoteShell(nimonyBin / "lengc"), "cpp", "--compileOnly",
        "--nimcache:" & work, device

    # Host kernels are ordinary procedures of the program.
    let generated = if onHost: shared else: work
    let launchers = dispatcher(if onHost: @[] else: kernels, p.backend)
    let path = generated / "launchers.inc"
    if not fileExists(path) or readFile(path) != launchers:
      writeFile(path, launchers)

    var native = flags & targetFlags(p) & mpiFlags("compile") &
      @["-DEX_" & p.backend.toUpperAscii, "-I" & generated]
    for source in p.sources:
      if source.extractFilename == "runtime.cpp":
        native.add "-I" & source.parentDir
    if p.checkDiscard: native.add "-DREMIX_CHECK_DISCARD"
    if p.backend == "cuda": native.add ["-x", "cu"]

    p.compileNative("comms_runtime.cpp", mpicxx, flags, shared, work)
    p.compileNative(
      "runtime.cpp", p.compiler, native, (if onHost: shared else: ""), work
    )
    p.linker = p.compiler
    p.flags = targetFlags(p) & p.flags & mpiFlags("link")
  link(p, work / "link.nif")

main()
