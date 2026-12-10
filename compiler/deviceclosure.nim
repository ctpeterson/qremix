#[
file: compiler/deviceclosure.nim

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
## Usage: reachable input.c.nif output.c.nif [exported-root ...]

import nifcoreparse
import nifcdecl
import nifmodules

import std/os
import std/sets
import std/strutils
import std/algorithm

type
  Closure = object
    m: MainModule
    visiting, done: HashSet[SymId]
    declarations: seq[Cursor]

const BoundRoutines = ["nimIcheckB", "nimIcheckAB", "nimUcheckB", "nimUcheckAB"]

proc systemBounds(c: Closure; sym: SymId; d: Definition): string =
  let name = c.m.pool.symBasename(sym)

  if name in BoundRoutines and d.extern != StrId(0) and
      c.m.pool.strings[d.extern] == name and
      c.m.pool.symModule(sym).startsWith("sys"):
    return "remix_" & name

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
          ("remix_math_sqrt", "deviceSqrt"), ("remix_math_log", "deviceLog"),
          ("remix_math_cos", "deviceCos"), ("remix_math_log1p", "deviceLog1p"),
          ("remix_math_sin", "deviceSin"), ("remix_math_erfc", "deviceErfc"),
          ("remix_math_exp", "deviceExp"),
          ("remix_math_nextafter", "deviceNextAfter"),
          ("remix_math_expm1", "deviceExpm1"),
          ("remix_math_acos", "deviceAcos"),
          ("remix_math_tanh", "deviceTanh"),
          ("remix_math_atan", "deviceAtan"),
          ("remix_math_atan2", "deviceAtan2"),
          ("remix_math_trunc", "deviceTrunc"),
          ("remix_math_copysign", "deviceCopySign"),
          ("remix_math_ilogb", "deviceIlogb"),
          ("remix_math_scalbn", "deviceScalbn")
        ]
      fma = c.m.pool.symModule(sym).startsWith("ten") and
        ((native == "fmaf" and name == "nativeFma32") or
         (native == "fma" and name == "nativeFma64"))
      bounds = native == "remix_nimIcheckB" and
        c.m.pool.symBasename(sym) == "componentIndex"
      shadow = native == "remix_shadow_access" and
        c.m.pool.symBasename(sym) == "shadowAccess"

    if not (copy or math or fma or bounds or shadow):
      c.fail(sym, "external procedure needs a device implementation")
  if c.systemBounds(sym, d).len > 0:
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

proc boundDecl(dest: var TokenBuf; p: ProcDecl; tags: TagPool; name: string) =
  dest.openTag(tags.registerTag("proc"))
  dest.addSubtree p.name
  dest.addSubtree p.params
  dest.addSubtree p.returnType
  dest.openTag(tags.registerTag("pragmas"))
  dest.openTag(tags.registerTag("importc"))
  dest.addStrLit name
  dest.closeTag()
  dest.openTag(tags.registerTag("header"))
  dest.addStrLit "remix_device_bounds.hpp"
  dest.closeTag()
  dest.closeTag()
  dest.addDotToken()
  dest.closeTag()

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

proc main() =
  var
    c = Closure(m: load(paramStr(1)))
    roots = toHashSet(commandLineParams()[2..^1])
  let automatic = roots.len == 0
  var
    entries: seq[string]
    candidates: seq[tuple[name: string, sym: SymId]]
    hostRoots: seq[SymId]

  # The driver has completed all host modules. The stock loader resolves
  # references lazily; this scan identifies only explicitly exported roots.
  var
    files: seq[string]
    manifests: seq[string]

  for path in walkFiles(parentDir(paramStr(1)) / "*.linkmanifest.nif"):
    manifests.add path
  if manifests.len != 1:
    quit "device closure: expected one current link manifest"
  var
    manifest = parseFromFile(manifests[0])
    entry = beginRead(manifest)

  entry.into:
    while entry.hasMore:
      if entry.kind == TagLit and
          manifest.tags.tagName(entry.cursorTagId) == "file":
        var path = entry

        inc path
        if path.kind == StrLit:
          let objectPath = strVal(path)

          if objectPath.endsWith(".o"):
            let ir = objectPath.changeFileExt("c.nif")

            if fileExists(ir): files.add ir
      skip entry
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

            if name in roots or (automatic and name.startsWith("remix_device_")):
              candidates.add (name, decl.name.symId)
            elif automatic and name.startsWith("remix_host_"):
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
    roots.excl root.name
    c.visit(root.sym)
  if roots.len != 0: quit "device closure: missing kernel roots: " & $roots
  var outbuf = createTokenBuf(1024, c.m.pool, c.m.tags)

  outbuf.openTag(c.m.tags.registerTag("stmts"))
  for d in c.declarations:
    if d.stmtKind == ProcS:
      var n = d
      let
        p = takeProcDecl(n)
        info = c.m.getDeclOrNil(p.name.symId)[]
        bounds = c.systemBounds(p.name.symId, info)

      if bounds.len > 0: boundDecl(outbuf, p, c.m.tags, bounds)
      elif info.isImport or getEnv("REMIX_TARGET") != "cuda": outbuf.addSubtree d
      else: cudaDecl(outbuf, d, c.m.tags)
    elif d.stmtKind == ConstS and getEnv("REMIX_TARGET") == "cuda":
      cudaConstant(outbuf, d, c.m.tags)
    else: outbuf.addSubtree d
  outbuf.closeTag()
  writeFile(paramStr(2), toModuleString(outbuf))
  writeFile(paramStr(2) & ".roots", entries.join("\n"))

main()
