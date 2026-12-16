#[
file: src/qremix/compiler/acceleratorinline.nim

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

## The compiler of `acceleratorInline`: the procedure that it marks gets
## Nimony's `inline`, a hint on a processor. The device link step replaces
## each call of the procedure in a kernel for a GPU by its body. The pragma
## follows `accelerator_inline` of Grid
## (https://github.com/paboyle/Grid). See ATTRIBUTION.md.

import plugins

const Routines = ["proc", "func", "converter", "method"]

proc fixed(t: NifCursor): bool =
  if t.kind != TagLit: return false
  if t.tagText == "static": return true
  let head = firstChild(t)
  t.tagText == "at" and head.kind == Ident and
    head.identText in ["static", "typedesc"]

proc word(o: var NifBuilder; t: NifCursor) =
  if t.kind == DotToken or fixed(t):
    o.addSubtree t
  elif t.kind == TagLit and t.tagText == "mut":
    o.openTree("mut", t.info)
    o.word(firstChild(t))
    o.closeTree()
  else:
    o.openTree("call", t.info)
    o.addIdent "remixWordType"
    o.addSubtree t
    o.closeTree()

proc constant(n, params: NifCursor): bool =
  if n.kind == Ident:
    for p in children(params):
      let a = asLocal(p)
      if a.name.eqIdent(n.identText): return fixed(a.typ)
  elif n.exprKind in {InfixX, PrefixX}:
    var c = firstChild(n)
    skip c
    while c.hasMore:
      if not constant(c, params): return false
      skip c
    return true
  else: return n.kind in {IntLit, UIntLit, FloatLit}
  false

proc branches(n, params: NifCursor): bool =
  # Defer checking a packed condition until that overload is requested.
  # A static choice belongs to the procedure itself.
  if n.kind == TagLit:
    if n.tagText in ["elif", "case", "while"] and
        not constant(firstChild(n), params): return true
    for child in children(n):
      if branches(child, params): return true
  false

proc body(o: var NifBuilder; n, params: NifCursor; packed: bool) =
  if n.kind != TagLit:
    o.addSubtree n
    return
  var c = firstChild(n)
  o.openTree(n.tagId, n.info)
  if packed and n.stmtKind in {LetS, VarS}:
    # The declaration's name, export marker, pragmas and type.
    for i in 0..<3: o.takeTree c
    o.word(c)
    skip c
  elif packed and n.exprKind == CallX and c.eqIdent("default"):
    # Inferred locals such as "var total = default(Link)" have no explicit
    # type slot. Keep the initializer consistent with a typed declaration.
    o.takeTree c
    if c.hasMore:
      o.word(c)
      skip c
  elif packed and n.tagText in ["elif", "case", "while"]:
    o.openTree("call", c.info)
    o.addIdent "remixSiteBranch"
    o.body(c, params, packed)
    o.closeTree()
    skip c
  elif n.exprKind == AtX and c.kind == Ident:
    # A named stencil is a tuple. A flat index selects its core.
    for p in children(params):
      let a = asLocal(p)
      if a.name.eqIdent(c.identText) and a.typ.exprKind == AtX and
          firstChild(a.typ).eqIdent("StencilView"):
        o.openTree("dot", c.info)
        o.takeTree c
        o.addIdent "core"
        o.closeTree()
        break
  while c.hasMore:
    o.body(c, params, packed)
    skip c
  o.closeTree()

proc emit(o: var NifBuilder; n: NifCursor; packed, expand: bool) =
  let r = asRoutine(n)
  o.openTree(if expand: "template" else: n.tagText, n.info)
  o.addSubtree r.name
  o.addSubtree r.exported
  o.addSubtree r.pattern
  o.addSubtree r.typevars
  if packed:
    o.openTree("params", r.params.info)
    for p in children(r.params):
      let a = asLocal(p)
      o.openTree("param", p.info)
      o.addSubtree a.name
      o.addSubtree a.exported
      o.addSubtree a.pragmas
      o.word(a.typ)
      o.addSubtree a.val
      o.closeTree()
    o.closeTree()
    o.word(r.retType)
  else:
    o.addSubtree r.params
    o.addSubtree r.retType
  if expand and packed and branches(r.body, r.params):
    o.openTree("pragmas", n.info)
    o.addIdent "untyped"
    o.closeTree()
  elif expand: o.addDotToken()
  else:
    o.openTree("pragmas", n.info)
    if r.pragmas.kind == TagLit:
      for p in children(r.pragmas): o.addSubtree p
    o.addIdent "inline"
    o.closeTree()
  o.addSubtree r.effects
  if packed or expand: o.body(r.body, r.params, packed)
  else: o.addSubtree r.body
  o.closeTree()

proc main() =
  var
    n = callArgs(loadPluginInput())
    o = createTree()
  if n.kind == TagLit and n.tagText == "stmts": n = firstChild(n)
  if n.kind != TagLit or n.tagText notin Routines:
    saveTree errorTree("acceleratorInline goes on a procedure", n)
    return
  let r = asRoutine(n)
  if r.typevars.kind == TagLit or r.params.kind != TagLit:
    o.emit(n, false, false)
  else:
    var
      expand = false
      types: seq[NifCursor] = @[]
    for p in children(r.params):
      let a = asLocal(p)
      if a.typ.kind == Ident and a.typ.identText == "Site": expand = true
      if fixed(a.typ): continue
      if a.typ.kind == TagLit and a.typ.tagText == "mut":
        types.add firstChild(a.typ)
      else: types.add a.typ
    o.openTree("stmts", n.info)
    o.emit(n, false, expand)
    if types.len > 0:
      o.openTree("when", n.info)
      o.openTree("elif", n.info)
      o.openTree("infix")
      o.addIdent "and"
      o.addIdent "remixCpu"
      for i in 1..<types.len:
        o.openTree("infix")
        o.addIdent "or"
      for i in 0..<types.len:
        o.openTree("infix")
        o.addIdent "isnot"
        o.word(types[i])
        o.addSubtree types[i]
        o.closeTree()
        if i != 0: o.closeTree()
      o.closeTree()
      o.openTree("stmts")
      o.emit(n, true, expand or branches(r.body, r.params))
      for i in 0..<3: o.closeTree()
    o.closeTree()
  saveTree o

main()
