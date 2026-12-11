#[
file: src/qremix/compiler/deviceclosure.nim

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

## Device closure, using the pinned compiler's existing Leng
## loader, symbol identities and serializer. No source parsing or copying.
## The link driver is a Nim program and imports this module.

import nifcoreparse
import nifcdecl
import nifmodules

import std/os
import std/sets
import std/tables
import std/strutils
import std/algorithm

type
  Closure = object
    m: MainModule
    visiting, done: HashSet[SymId]
    declarations: seq[Cursor]
    bounds: Table[string, SymId] ## The library's checks of indices

const BoundRoutines = ["nimIcheckB", "nimIcheckAB", "nimUcheckB", "nimUcheckAB"]

proc systemBounds(c: Closure; sym: SymId; d: Definition): string =
  ## The name of Nimony's own check of an index, which prints a message
  let name = c.m.pool.symBasename(sym)

  if name in BoundRoutines and d.extern != StrId(0) and
      c.m.pool.strings[d.extern] == name and
      c.m.pool.symModule(sym).startsWith("sys"): name
  else: ""

proc visit(c: var Closure; sym: SymId)

proc fail(c: Closure; sym: SymId; reason: string) {.noreturn.} =
  quit "device closure: " & c.m.pool.symString(sym) & ": " & reason

proc scan(c: var Closure; node: Cursor) =
  var n = node

  case n.kind
  of Symbol:
    if not c.m.pool.symIsLocal(n.symId) and c.m.canLoadForeign(n.symId):
      c.visit(n.symId)
  of TagLit:
    if n.stmtKind == CallS:
      var callee = n

      inc callee
      if callee.kind != Symbol or c.m.pool.symIsLocal(callee.symId):
        quit "device closure: indirect calls are unsupported"

      let d = c.m.getDeclOrNil(callee.symId)
      if d == nil or d.kind != ProcY:
        quit "device closure: call target is not a resolved procedure"
    n.into:
      while n.hasMore:
        c.scan(n)
        skip n
  else: discard

proc visit(c: var Closure; sym: SymId) =
  if sym in c.done: return
  if sym in c.visiting: c.fail(sym, "recursive dependency is unsupported")

  let found = c.m.getDeclOrNil(sym)
  if found == nil: c.fail(sym, "missing definition")
  # Copy metadata: subsequent loads can grow the loader's symbol table.
  let d = found[]

  if d.isImport:
    # Nimony implements POD bit casts with system.c_memcpy. GPU toolchains
    # intrinsify memcpy with the same signature in the kernel translation unit.
    let
      copy = c.m.pool.symBasename(sym) == "c_memcpy" and
        c.m.pool.strings[d.extern] == "memcpy" and
        c.m.pool.symModule(sym).startsWith("sys")
      native = c.m.pool.strings[d.extern]
      name = c.m.pool.symBasename(sym)
      math = c.m.pool.symModule(sym).startsWith("dev") and
        (native, name) in [
          ("sqrt", "deviceSqrt"), ("log", "deviceLog"), ("cos", "deviceCos"),
          ("log1p", "deviceLog1p"), ("sin", "deviceSin"),
          ("erfc", "deviceErfc"), ("exp", "deviceExp"),
          ("nextafter", "deviceNextAfter"), ("expm1", "deviceExpm1"),
          ("acos", "deviceAcos"), ("tanh", "deviceTanh"),
          ("atan", "deviceAtan"), ("atan2", "deviceAtan2"),
          ("trunc", "deviceTrunc"), ("copysign", "deviceCopySign"),
          ("ilogb", "deviceIlogb"), ("ldexp", "deviceScalbn")
        ]
      fma = c.m.pool.symModule(sym).startsWith("ten") and
        ((native == "fmaf" and name == "nativeFma32") or
         (native == "fma" and name == "nativeFma64"))
      stop = native == "__builtin_trap" and name == "trap" and
        c.m.pool.symModule(sym).startsWith("bou")
      # Only kernels for the processor call these.
      lanes = native.startsWith("qremix_") and name.endsWith("Lanes")

    if not (copy or math or fma or stop or lanes):
      c.fail(sym, "external procedure needs a device implementation")
  let check = c.systemBounds(sym, d)
  if check.len > 0:
    if check notin c.bounds: c.fail(sym, "missing check of indices")
    let ours = c.m.getDeclOrNil(c.bounds[check])[]
    c.scan(ours.pos)
    c.done.incl sym
    c.declarations.add d.pos
    return
  case d.kind
  of ProcY, TypeY, ConstY: discard
  of VarY: return # local with a retained module suffix
  else: c.fail(sym, "host/global storage is unsupported")
  c.visiting.incl sym
  c.scan(d.pos)
  c.visiting.excl sym
  c.done.incl sym
  c.declarations.add d.pos

proc cudaPragmas(dest: var TokenBuf; pragmas: Cursor; tags: TagPool) =
  dest.openTag(tags.registerTag("pragmas"))
  if pragmas.kind != DotToken:
    var original = pragmas

    original.into:
      while original.hasMore:
        dest.addSubtree original
        skip original
  dest.openTag(tags.registerTag("attr"))
  dest.addStrLit "device"
  dest.closeTag()
  dest.closeTag()

proc cudaConstant(dest: var TokenBuf; d: Cursor; tags: TagPool) =
  var walk = d
  let v = takeVarDecl(walk)

  dest.openTag(tags.registerTag("const"))
  dest.addSubtree v.name
  cudaPragmas(dest, v.pragmas, tags)
  dest.addSubtree v.typ
  dest.addSubtree v.value
  dest.closeTag()

proc cudaDecl(dest: var TokenBuf; d: Cursor; tags: TagPool) =
  # Qualify every definition reached from an entry point. Apply the CUDA
  # attribute to typed Leng procedures, before the stock C++ generator.
  var walk = d
  let p = takeProcDecl(walk)

  dest.openTag(tags.registerTag("proc"))
  dest.addSubtree p.name
  dest.addSubtree p.params
  dest.addSubtree p.returnType
  cudaPragmas(dest, p.pragmas, tags)
  dest.addSubtree p.body
  dest.closeTag()

proc boundDecl(
  dest: var TokenBuf;
  system, ours: ProcDecl;
  tags: TagPool;
  cuda: bool
) =
  ## Nimony's check of an index with the body of the library's
  dest.openTag(tags.registerTag("proc"))
  dest.addSubtree system.name
  dest.addSubtree ours.params
  dest.addSubtree ours.returnType
  if cuda:
    dest.openTag(tags.registerTag("pragmas"))
    dest.openTag(tags.registerTag("attr"))
    dest.addStrLit "device"
    dest.closeTag()
    dest.closeTag()
  else: dest.addDotToken()
  dest.addSubtree ours.body
  dest.closeTag()

proc writeDeviceClosure*(
  input, output: string;
  objects: seq[string];
  cuda: bool
): seq[string] =
  ## Write the procedures reachable from this program's kernels to `output`
  ## and return the exported name of each kernel. `input` is the main module.
  var
    c = Closure(m: load(input))
    entries: seq[string]
    candidates: seq[tuple[name: string, sym: SymId]]
    hostRoots: seq[SymId]

  # The driver has completed all host modules. The stock loader resolves
  # references lazily; this scan identifies only explicitly exported roots.
  var files: seq[string]

  for path in objects:
    let ir = path.changeFileExt("c.nif")

    if fileExists(ir): files.add ir
  files.sort()
  for path in files:
    var
      module = load(path, c.m.pool, c.m.tags)
      n = beginRead(module.src)

    n.into:
      while n.hasMore:
        if n.stmtKind == ProcS:
          var p = n
          let
            decl = takeProcDecl(p)
            def = module.getDeclOrNil(decl.name.symId)[]

          if def.extern != StrId(0):
            let name = c.m.pool.strings[def.extern]

            if name.startsWith("remix_device_"):
              candidates.add (name, decl.name.symId)
            elif name.startsWith("remix_nim"):
              c.bounds[name.substr("remix_".len)] = decl.name.symId
            elif name.startsWith("remix_host_"):
              hostRoots.add decl.name.symId
        skip n
  # A Host kernel can race on the same global or indirect access as a device
  # kernel. Audit it as well; its body remains in the normal host executable.
  for sym in hostRoots: c.visit(sym)
  c.done.clear()
  c.declarations.setLen(0)
  candidates.sort(proc (a, b: tuple[name: string, sym: SymId]): int =
    cmp(a.name, b.name))
  for root in candidates:
    if root.name in entries: quit "device closure: duplicate kernel export"
    entries.add root.name
    c.visit(root.sym)
  var outbuf = createTokenBuf(1024, c.m.pool, c.m.tags)

  outbuf.openTag(c.m.tags.registerTag("stmts"))
  for d in c.declarations:
    if d.stmtKind == ProcS:
      var n = d
      let
        p = takeProcDecl(n)
        info = c.m.getDeclOrNil(p.name.symId)[]
        bounds = c.systemBounds(p.name.symId, info)

      if bounds.len > 0:
        var ours = c.m.getDeclOrNil(c.bounds[bounds])[].pos
        boundDecl(outbuf, p, takeProcDecl(ours), c.m.tags, cuda)
      elif info.isImport or not cuda: outbuf.addSubtree d
      else: cudaDecl(outbuf, d, c.m.tags)
    elif d.stmtKind == ConstS and cuda:
      cudaConstant(outbuf, d, c.m.tags)
    else: outbuf.addSubtree d
  outbuf.closeTag()
  writeFile(output, toModuleString(outbuf))
  result = entries
