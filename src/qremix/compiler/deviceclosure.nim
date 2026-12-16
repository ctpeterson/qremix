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
## The link driver is a Nim program and imports this module. Every procedure
## that a kernel calls must be inlined, as with `accelerator_inline` of Grid
## (https://github.com/paboyle/Grid). See ATTRIBUTION.md.

import nifcoreparse
import nifcdecl
import nifmodules

import std/os
import std/sets
import std/tables
import std/strutils
import std/algorithm

const BoundRoutines = ["nimIcheckB", "nimIcheckAB", "nimUcheckB", "nimUcheckAB",
                       "nimCheckDiv"]

type
  Closure = object
    m: MainModule
    visiting, done: HashSet[SymId]
    declarations: seq[Cursor]
    bounds: Table[string, SymId] ## The library's checks of indices
    library: string ## Nimony's library, whose procedures are not checked
    roots: HashSet[SymId] ## Kernels, which their entry points inline
    unmarked: seq[string] ## Procedures without `acceleratorInline`
    places: Table[SymId, (string, int)] ## The file and line of each procedure
    checking: bool ## Whether kernels are for an accelerator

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

proc definition(m: var MainModule; sym: SymId): Definition =
  ## A copy of the definition of sym, which must exist
  let found = m.getDeclOrNil(sym)
  if found == nil:
    quit "device closure: " & m.pool.symString(sym) & ": missing definition"
  found[]

proc marked(pragmas: Cursor): bool =
  ## Whether the pragmas include `inline`, which `acceleratorInline` is to
  ## Nimony, or `alwaysInline`
  result = false
  if pragmas.kind == TagLit:
    var n = pragmas

    n.into:
      while n.hasMore:
        if n.pragmaKind in {InlineP, AlwaysInlineP}: result = true
        skip n

proc placeOf(p: ProcDecl): (string, int) =
  ## The file and line of the procedure's definition, if its code has them
  # An instance of a generic procedure has the line of its instantiation, and
  # its parameters the line of its definition, which is where the pragma goes.
  var at = p.name

  for part in [p.params, p.body, p.returnType]:
    if part.kind == TagLit and lineInfoFile(part).len > 0:
      at = part
      break
  (lineInfoFile(at), int(rawLineInfo(at).line))

proc check(c: var Closure; sym: SymId; d: Definition) =
  ## Note a procedure that a kernel for an accelerator calls without the
  ## pragma `acceleratorInline`. Nimony's library and hooks are exempt.
  var n = d.pos
  let
    p = takeProcDecl(n)
    name = c.m.pool.symBasename(sym)

  if not c.checking or d.isImport or sym in c.roots or p.pragmas.marked or
      name.startsWith("="): return
  # A procedure of another module comes from the loader without its place.
  var (file, line) = placeOf(p)
  if file.len == 0:
    (file, line) = c.places.getOrDefault(sym,
      ("module " & c.m.pool.symModule(sym), 0))
  # Nimony records its library by absolute path, perhaps through a link.
  let real = if file.isAbsolute and fileExists(file): expandFilename(file)
             else: file
  if c.library.len > 0 and real.startsWith(c.library): return
  let place = file & ":" & $line & ": " & name
  if place notin c.unmarked: c.unmarked.add place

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
  let
    d = found[]
    check = c.systemBounds(sym, d)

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

  # Nimony's check of an index runs the library's body, so scan that instead.
  if check.len > 0:
    if check notin c.bounds: c.fail(sym, "missing check of indices")
    let ours = c.m.definition(c.bounds[check])
    c.scan(ours.pos)
    c.done.incl sym
    c.declarations.add d.pos
    return

  case d.kind
  of ProcY: c.check(sym, d)
  of TypeY, ConstY: discard
  of VarY: return # local with a retained module suffix
  else: c.fail(sym, "host/global storage is unsupported")
  c.visiting.incl sym
  c.scan(d.pos)
  c.visiting.excl sym
  c.done.incl sym
  c.declarations.add d.pos

proc devicePragmas(
  dest: var TokenBuf;
  pragmas: Cursor;
  pool: Pool;
  tags: TagPool;
  cuda, inline: bool
) =
  ## The pragmas, with the device attribute for CUDA and `always_inline` for
  ## a procedure to inline, which loses `noinline`. Leng writes one attribute
  ## list, so a procedure's own attributes join these.
  var attributes: seq[string]

  if cuda: attributes.add "device"
  if inline: attributes.add "always_inline"
  if attributes.len == 0:
    dest.addSubtree pragmas
    return
  dest.openTag(tags.registerTag("pragmas"))
  if pragmas.kind != DotToken:
    var original = pragmas

    original.into:
      while original.hasMore:
        case original.pragmaKind
        of AttrP:
          var text = original

          inc text
          attributes.add pool.strings[text.strId]
        of NoinlineP:
          # It keeps a call on a processor. A kernel inlines the procedure
          # all the same, which `noinline` beside `always_inline` would stop.
          if not inline: dest.addSubtree original
        else: dest.addSubtree original
        skip original
  dest.openTag(tags.registerTag("attr"))
  dest.addStrLit attributes.join(", ")
  dest.closeTag()
  dest.closeTag()

proc cudaConstant(
  dest: var TokenBuf; d: Cursor; pool: Pool; tags: TagPool
) =
  var walk = d
  let v = takeVarDecl(walk)

  dest.openTag(tags.registerTag("const"))
  dest.addSubtree v.name
  devicePragmas(dest, v.pragmas, pool, tags, cuda = true, inline = false)
  dest.addSubtree v.typ
  dest.addSubtree v.value
  dest.closeTag()

proc deviceDecl(
  dest: var TokenBuf;
  d: Cursor;
  pool: Pool;
  tags: TagPool;
  cuda: bool
) =
  # Qualify every definition reached from an entry point. Apply the device
  # attributes to typed Leng procedures, before the stock C++ generator. A
  # kernel inlines every procedure it calls.
  var walk = d
  let p = takeProcDecl(walk)

  dest.openTag(tags.registerTag("proc"))
  dest.addSubtree p.name
  dest.addSubtree p.params
  dest.addSubtree p.returnType
  devicePragmas(dest, p.pragmas, pool, tags, cuda, inline = true)
  dest.addSubtree p.body
  dest.closeTag()

proc boundDecl(
  dest: var TokenBuf;
  system: ProcDecl,
  ours: ProcDecl;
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
  input: string,
  output: string;
  objects: seq[string];
  cuda: bool;
  accelerator = false;
  library = ""
): seq[string] =
  ## Write the procedures reachable from this program's kernels to `output`
  ## and return the exported name of each kernel, sorted. `input` is the main
  ## module. The `.c.nif` beside each of `objects` names the kernels, the host
  ## kernels and the library's checks of indices. Host kernels are audited but
  ## not written. With `cuda`, defined procedures and constants get the device
  ## attribute. Quits with a message on code that a device cannot run, such as
  ## recursion, an indirect call, global storage or a C procedure without a
  ## device version. With `accelerator`, the kernels run on one: every
  ## procedure that they call gets the `always_inline` attribute, and each
  ## outside of Nimony's `library` must have the pragma `acceleratorInline`.
  var
    c = Closure(m: load(input), library: library)
    entries: seq[string]
    candidates: seq[tuple[name: string, sym: SymId]]
    hostRoots: seq[SymId]
    files: seq[string]
    outbuf = createTokenBuf(1024, c.m.pool, c.m.tags)

  # The driver has completed all host modules. The stock loader resolves
  # references lazily; this scan identifies only explicitly exported roots.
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
            def = module.definition(decl.name.symId)
            place = placeOf(decl)

          if place[0].len > 0: c.places[decl.name.symId] = place

          if def.extern != StrId(0):
            let name = c.m.pool.strings[def.extern]

            if name.startsWith("remix_device_"):
              candidates.add (name, decl.name.symId)
            elif name.startsWith("remix_nim"):
              c.bounds[name.substr("remix_".len)] = decl.name.symId
            elif name.startsWith("remix_host_"): hostRoots.add decl.name.symId
        skip n

  # A Host kernel can race on the same global or indirect access as a device
  # kernel. Audit it as well; its body remains in the normal host executable.
  for sym in hostRoots: c.visit(sym)
  c.done.clear()
  c.declarations.setLen(0)

  # Kernels in the order of their names, which must differ
  candidates.sort(proc (a, b: tuple[name: string, sym: SymId]): int =
    cmp(a.name, b.name))
  for root in candidates: c.roots.incl root.sym
  c.checking = accelerator
  for root in candidates:
    if root.name in entries: quit "device closure: duplicate kernel export"
    entries.add root.name
    c.visit(root.sym)
  if c.unmarked.len > 0:
    c.unmarked.sort()
    quit "device closure: these procedures run on an accelerator and need " &
      "the pragma acceleratorInline:\n  " & c.unmarked.join("\n  ")

  # Each definition after those that it uses
  outbuf.openTag(c.m.tags.registerTag("stmts"))
  for d in c.declarations:
    if d.stmtKind == ProcS:
      var n = d
      let
        p = takeProcDecl(n)
        info = c.m.definition(p.name.symId)
        bounds = c.systemBounds(p.name.symId, info)

      if bounds.len > 0:
        var ours = c.m.definition(c.bounds[bounds]).pos
        boundDecl(outbuf, p, takeProcDecl(ours), c.m.tags, cuda)
      elif info.isImport or not (cuda or accelerator): outbuf.addSubtree d
      else: deviceDecl(outbuf, d, c.m.pool, c.m.tags, cuda)
    elif d.stmtKind == ConstS and cuda:
      cudaConstant(outbuf, d, c.m.pool, c.m.tags)
    else: outbuf.addSubtree d
  outbuf.closeTag()
  writeFile(output, toModuleString(outbuf))
  result = entries
