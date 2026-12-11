#[
file: src/qremix/compiler/remixstatements.nim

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

## Select statement boundaries before type checking. The second pass recognises
## resolved library operators, so application-defined arithmetic retains its
## meaning.

import plugins

import std/strutils

proc operatorName(n: NifCursor): string =
  # A generic body has already bound its operators to sets of overloads.
  var op = n
  if op.exprKind in {OchoiceX, CchoiceX}: op = firstChild(op)
  case op.kind
  of Ident: op.identText
  of Symbol: op.symId.symBasename
  else: ""

proc candidate(n: NifCursor): bool =
  if n.exprKind notin {InfixX, PrefixX, CallX}: return false
  var op = firstChild(n)
  if op.exprKind == DotX:
    op = firstChild(op)
    skip op
  operatorName(op) in ["+", "-", "*", "/", "adj", "conj", "trace"]

proc simpleTarget(n: NifCursor): bool =
  if n.kind in {Ident, Symbol}: return true
  if n.exprKind != DotX: return false
  var a = firstChild(n)
  if not simpleTarget(a): return false
  skip a
  a.kind in {Ident, Symbol}

const Updates = ["+=", "-=", "*=", "/="]

proc element(n: NifCursor): bool =
  ## Part of a variable, such as v[n] or v[n][i, j]
  if n.exprKind != AtX: return false
  var root = n
  while root.exprKind == AtX: root = firstChild(root)
  simpleTarget(root)

proc elementUpdate(n: NifCursor): bool =
  if n.exprKind != InfixX: return false
  var c = firstChild(n)
  if operatorName(c) notin Updates: return false
  skip c
  element(c)

proc hasElementUpdate(n: NifCursor): bool =
  if elementUpdate(n): return true
  if n.kind == TagLit:
    var c = firstChild(n)
    while c.hasMore:
      if hasElementUpdate(c): return true
      skip c
  false

proc pure(n: NifCursor): bool =
  ## Whether an index can be evaluated twice
  case n.kind
  of Ident, Symbol, IntLit, UIntLit, CharLit: return true
  else: discard
  if n.exprKind notin {DotX, ParX, AtX, InfixX, PrefixX}: return false
  var c = firstChild(n)
  if n.exprKind in {InfixX, PrefixX}:
    if operatorName(c) notin ["+", "-", "*", "div", "mod", "and", "or", "xor",
                              "not", "shl", "shr"]:
      return false
    skip c
  while c.hasMore:
    if not pure(c): return false
    skip c
  true

proc holdIndices(
  o: var NifBuilder;
  n: NifCursor;
  held: var int
) =
  ## Evaluate an element's other indices first.
  if n.exprKind != AtX: return
  var c = firstChild(n)
  holdIndices(o, c, held)
  skip c
  while c.hasMore:
    if not pure(c):
      o.openTree("let", c.info)
      o.addIdent "remixIndex" & $held
      for i in 0..<3: o.addDotToken()
      o.addSubtree c
      o.closeTree()
      inc held
    skip c

proc addElement(o: var NifBuilder; n: NifCursor; held: var int) =
  if n.exprKind != AtX:
    o.addSubtree n
    return
  o.openTree(n.tagId, n.info)
  var c = firstChild(n)
  addElement(o, c, held)
  skip c
  while c.hasMore:
    if pure(c): o.addSubtree c
    else:
      o.addIdent "remixIndex" & $held
      inc held
    skip c
  o.closeTree()

proc updateElement(o: var NifBuilder; n: NifCursor) =
  ## The elements of views are read and written by procedures, and are not
  ## variables that an operator could change. For them a += b is a = a + b.
  var target = firstChild(n)
  let operator = operatorName(target)
  skip target
  var rhs = target
  skip rhs

  template emitTarget() =
    var held = 0
    addElement(o, target, held)
  template emitUpdate() =
    o.openTree("infix", n.info)
    o.addIdent operator
    emitTarget()
    o.addSubtree rhs
    o.closeTree()

  o.openTree("block", n.info)
  o.addDotToken()
  o.openTree("stmts", n.info)
  var held = 0
  holdIndices(o, target, held)
  o.openTree("when", n.info)
  o.openTree("elif", n.info)
  o.openTree("call", n.info)
  o.addIdent "compiles"
  emitUpdate()
  o.closeTree()
  o.openTree("stmts", n.info)
  emitUpdate()
  o.closeTree()
  o.closeTree()
  o.openTree("else", n.info)
  o.openTree("stmts", n.info)
  o.openTree("asgn", n.info)
  emitTarget()
  o.openTree("infix", n.info)
  o.addIdent operator[0..0]
  emitTarget()
  o.addSubtree rhs
  o.closeTree()
  o.closeTree()
  o.closeTree()
  o.closeTree()
  o.closeTree()
  o.closeTree()
  o.closeTree()

# In `reduce(max) for n in l.sites(Packed)` the loop is another argument. The
# parser takes it for that of what reduce(max) returns.

proc reducesWith(n: NifCursor): bool =
  if n.exprKind != CmdX: return false
  var c = firstChild(n)
  if c.exprKind != CallX or operatorName(firstChild(c)) != "reduce":
    return false
  skip c
  c.stmtKind == ForS

proc reduces(n: NifCursor): bool =
  ## Whether there is a reduction in an expression
  if n.exprKind == CmdX:
    var c = firstChild(n)
    if operatorName(c) == "reduce" or reducesWith(n): return true
  if n.kind == TagLit:
    var c = firstChild(n)
    while c.hasMore:
      if reduces(c): return true
      skip c
  false

proc addStatements(o: var NifBuilder; n: NifCursor) =
  ## Copy a tree, such as a kernel, in which only elements are updated.
  if elementUpdate(n): updateElement(o, n)
  elif reducesWith(n):
    var c = firstChild(n)
    o.openTree("call", n.info)
    var part = firstChild(c)
    while part.hasMore:
      o.addSubtree part
      skip part
    skip c
    addStatements(o, c)
    o.closeTree()
  elif hasElementUpdate(n) or reduces(n):
    o.openTree(n.tagId, n.info)
    var c = firstChild(n)
    while c.hasMore:
      addStatements(o, c)
      skip c
    o.closeTree()
  else: o.addSubtree n

proc transform(o: var NifBuilder; n: NifCursor; module: string) =
  var
    init = false
    target = NifCursor()
    rhs = NifCursor()
  if n.stmtKind == AsgnS:
    target = firstChild(n)
    rhs = target
    skip rhs
  elif n.stmtKind in {LetS, VarS}:
    let d = asLocal(n)
    init = true
    target = d.name
    rhs = d.val

  var hook = ""
  if (init or n.stmtKind == AsgnS) and simpleTarget(target) and
      not reduces(rhs):
    if candidate(rhs):
      hook = if init: "remixInitExpr" else: "remixAssignExpr"
    elif not init: hook = "remixStoreResult"

  if hook.len > 0:
    if init:
      o.openTree(n.tagId, n.info)
      var d = firstChild(n)
      for i in 0..<4: o.takeTree d
    o.openTree("call", n.info)
    o.addSymUse hook & ".0." & module
    if not init: o.addSubtree target
    o.addSubtree rhs
    o.closeTree()
    if init: o.closeTree()
  elif n.kind == TagLit and
      n.tagText in ["stmts", "if", "elif", "else", "while", "for",
                    "block", "case", "of", "when"]:
    o.openTree(n.tagId, n.info)
    var c = firstChild(n)
    while c.hasMore:
      transform(o, c, module)
      skip c
    o.closeTree()
  else:
    # Nested procedures and explicit kernels constitute separate execution
    # scopes.
    o.addStatements n

proc main() =
  var
    resultTree = createTree()
    args = callArgs(loadPluginInput())
  let module = symText(args.symId).split('.')[^1]
  skip args
  transform(resultTree, args, module)
  saveTree resultTree

main()
