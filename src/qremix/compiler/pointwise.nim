#[
file: src/qremix/compiler/pointwise.nim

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

## Turn a tree of resolved pointwise field operators into ONE outlined loop.
## The lexical pass has already selected the statement and the execution
## target.
##
## This does at compile time the work of the expression templates in Grid
## (https://github.com/paboyle/Grid). See ATTRIBUTION.md.

import plugins

import std/strutils

const Binary = ["+", "-", "*", "/"]

type
  Tree = object
    operator: string
    left, right, leaf: int
  Expression = object
    nodes: seq[Tree]
    leaves: seq[NifCursor]
    ready: seq[bool] ## Whether to evaluate this leaf before the loop
    library, fieldsModule: string
    unsafe: bool

proc unwrapped(n: NifCursor): NifCursor =
  result = n
  while result.kind == TagLit and result.tagText == "expr":
    let first = firstChild(result)
    var tail = first
    skip tail
    if tail.hasMore: break
    result = first

proc fieldOperator(e: Expression; expression: NifCursor): string =
  let n = unwrapped(expression)
  if n.exprKind notin {CallX, InfixX}: return ""
  let op = firstChild(n)
  if op.kind != Symbol: return ""
  let
    name = op.symId.symBasename
    spelling = case name
      of "remixAdd": "+"
      of "remixSubtract": "-"
      of "remixMultiply": "*"
      of "remixDivide": "/"
      of "remixNegate": "negate"
      of "remixTrace": "trace"
      of "remixAdj": "adj"
      of "remixConj": "conj"
      else: return ""
    arity = if spelling in Binary: 2 else: 1
  var marker = op
  for i in 0..arity:
    skip marker
    if not marker.hasMore: return ""
  if marker.kind == Symbol and symText(marker.symId) == e.library:
    spelling
  else:
    ""

proc simple(n: NifCursor): bool =
  ## A name or a number, or arithmetic with them
  if n.kind in {Symbol, IntLit, UIntLit, FloatLit}: return true
  if n.exprKind in {SufX, ParX}: return simple(firstChild(n))
  if n.exprKind in {DotX, HderefX}:
    var c = firstChild(n)
    if not simple(c): return false
    skip c
    return not c.hasMore or c.kind in {Symbol, Ident}
  if n.exprKind in {AddX, SubX, MulX, DivX, NegX, ConvX, HconvX}:
    var c = firstChild(n)
    skip c # the type
    while c.hasMore:
      if not simple(c): return false
      skip c
    return true
  false

proc shift(n: NifCursor): bool =
  ## A shifted field, whose evaluation changes nothing else
  if n.exprKind notin {CallX, InfixX}: return false
  var c = firstChild(n)
  if c.kind != Symbol or c.symId.symBasename != "shiftDirection": return false
  skip c
  while c.hasMore:
    if not simple(unwrapped(c)): return false
    skip c
  true

proc collect(e: var Expression; expression: NifCursor): int =
  let
    n = unwrapped(expression)
    op = fieldOperator(e, n)
  var t = Tree(operator: op, right: -1)
  if op.len > 0:
    var c = firstChild(n)
    skip c
    t.left = collect(e, c)
    if op in Binary:
      skip c
      t.right = collect(e, c)
  else:
    let ready = shift(n)
    if not ready and not simple(n): e.unsafe = true
    t.leaf = e.leaves.len
    for i in 0..<e.leaves.len:
      if n.kind == Symbol and e.leaves[i].kind == Symbol and
          n.symId == e.leaves[i].symId:
        t.leaf = i
        break
    if t.leaf == e.leaves.len:
      e.leaves.add n
      e.ready.add ready
  result = e.nodes.len
  e.nodes.add t

proc call(o: var NifBuilder; name: string) =
  o.openTree("call")
  o.addIdent name

proc libraryCall(o: var NifBuilder; e: Expression; name: string) =
  o.openTree("call")
  o.addSymUse name & ".0." & e.fieldsModule

proc leaf(o: var NifBuilder; e: Expression; i: int) =
  if e.ready[i]: o.addIdent "remixShifted" & $i
  else: o.addSubtree e.leaves[i]

proc value(e: Expression; o: var NifBuilder; i: int) =
  let t = e.nodes[i]
  if t.operator.len == 0:
    o.libraryCall e, "remixSiteValue"
    o.addIdent "remixInput" & $t.leaf
    o.addIdent "remixSite"
  elif t.right < 0:
    o.openTree("call")
    o.addIdent(if t.operator == "negate": "-" else: t.operator)
    value(e, o, t.left)
  else:
    o.openTree("infix")
    o.addIdent t.operator
    value(e, o, t.left)
    value(e, o, t.right)
  o.closeTree()

proc shape(e: Expression; o: var NifBuilder; i: int) =
  if i + 1 < e.leaves.len:
    o.libraryCall e, "remixChooseField"
    o.leaf(e, i)
    shape(e, o, i + 1)
    o.closeTree()
  else: o.leaf(e, i)

proc emitTarget(o: var NifBuilder; init: bool; target: NifCursor) =
  if init: o.addIdent "remixDestination"
  else: o.addSubtree target

proc packedCondition(
  e: Expression;
  o: var NifBuilder;
  i: int;
  staticCheck: bool
) =
  if i + 1 < e.leaves.len:
    o.openTree("infix")
    o.addIdent "and"
  if staticCheck:
    # A number can multiply or divide all built-in packed tensors. Other scalar
    # leaves keep their ordinary scalar-site semantics.
    var factor = true
    for t in e.nodes:
      if t.operator.len != 0 and t.operator notin ["*", "/"]:
        for k in [t.left, t.right]:
          if k >= 0 and e.nodes[k].operator.len == 0 and e.nodes[k].leaf == i:
            factor = false
    o.libraryCall e, "remixPackedMath"
    o.leaf(e, i)
    o.addIdent(if factor: "true" else: "false")
  else:
    o.libraryCall e, "remixPackedOperand"
    o.leaf(e, i)
  o.closeTree()
  if i + 1 < e.leaves.len:
    packedCondition(e, o, i + 1, staticCheck)
    o.closeTree()

proc emit(
  o: var NifBuilder;
  e: Expression;
  init: bool;
  target: NifCursor,
  rhs: NifCursor;
  root: int
) =
  o.openTree("block", rhs.info)
  o.addDotToken()
  o.openTree("stmts")
  for i in 0..<e.leaves.len:
    if e.ready[i]:
      o.openTree("let")
      o.addIdent "remixShifted" & $i
      o.addEmptyNode3()
      o.addSubtree e.leaves[i]
      o.closeTree()
  if init:
    o.openTree("var")
    o.addIdent "remixDestination"
    o.addEmptyNode3()
    o.libraryCall e, "remixNewResult"
    shape(e, o, 0)
    o.call "typeof"
    o.addSubtree rhs
    o.closeTree()
    o.closeTree()
    o.closeTree()

  o.libraryCall e, "remixOperationScope"
  o.openTree("stmts")
  o.openTree("var")
  o.addIdent "remixWriter"
  o.addEmptyNode3()
  o.libraryCall e, "remixOpenResult"
  o.emitTarget(init, target)
  shape(e, o, 0)
  for i in 0..<e.leaves.len - 1:
    o.openTree("infix")
    o.addIdent "or"
    o.libraryCall e, "remixAliases"
    o.emitTarget(init, target)
    o.leaf(e, i)
    o.closeTree()
  o.libraryCall e, "remixAliases"
  o.emitTarget(init, target)
  o.leaf(e, e.leaves.len - 1)
  o.closeTree()
  for i in 0..<e.leaves.len - 1: o.closeTree()
  o.closeTree()
  o.closeTree()

  for i in 0..<e.leaves.len:
    o.openTree("var")
    o.addIdent "remixInput" & $i
    o.addEmptyNode3()
    o.libraryCall e, "remixOpenInput"
    o.leaf(e, i)
    o.emitTarget(init, target)
    o.addIdent "remixWriter"
    o.closeTree()
    o.closeTree()

  o.openTree("let")
  o.addIdent "remixLattice"
  o.addEmptyNode3()
  o.libraryCall e, "lattice"
  o.emitTarget(init, target)
  o.closeTree()
  o.closeTree()

  o.libraryCall e, "remixPointLoop"
  packedCondition(e, o, 0, true)
  o.openTree("infix")
  o.addIdent "and"
  o.libraryCall e, "remixPackedOperand"
  o.emitTarget(init, target)
  o.closeTree()
  packedCondition(e, o, 0, false)
  o.closeTree()
  o.addIdent "remixLattice"
  o.addIdent "remixSite"
  o.openTree("stmts")
  o.libraryCall e, "remixPutSite"
  o.addIdent "remixWriter"
  o.addIdent "remixSite"
  value(e, o, root)
  o.closeTree()
  o.closeTree()
  o.closeTree()
  o.closeTree()
  o.closeTree()
  if init: o.addIdent "remixDestination"
  o.closeTree()
  o.closeTree()

proc main() =
  let input = loadPluginInput()
  var c = callArgs(input)
  let
    library = symText(c.symId)
    init = pluginName(input) == "remixTypedInit"
  skip c
  let target = c
  if not init: skip c
  var
    e = Expression(library: library, fieldsModule: library.split('.')[^1])
    o = createTree()
  if fieldOperator(e, c).len == 0:
    if not init:
      o.openTree("stmts")
      o.libraryCall e, "remixStoreResult"
      o.addSubtree target
    o.addSubtree c
    if not init:
      o.closeTree()
      o.closeTree()
  else:
    let root = collect(e, c)
    if e.unsafe:
      # Preserve the ordinary left-to-right evaluation of effectful calls
      # (including completed Cshift results) and every earlier intermediate.
      if not init:
        o.openTree("stmts")
        o.libraryCall e, "assignFieldAt"
        o.addSubtree target
      o.addSubtree c
      if not init:
        o.libraryCall e, "operationLocation"
        o.closeTree()
        o.closeTree()
        o.closeTree()
    else: emit(o, e, init, target, c, root)
  saveTree o

main()
