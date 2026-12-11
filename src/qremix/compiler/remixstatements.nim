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
  operatorName(op) in ["+", "-", "*", "adj", "conj", "trace"]

proc simpleTarget(n: NifCursor): bool =
  if n.kind in {Ident, Symbol}: return true
  if n.exprKind != DotX: return false
  var a = firstChild(n)
  if not simpleTarget(a): return false
  skip a
  a.kind in {Ident, Symbol}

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
  if (init or n.stmtKind == AsgnS) and simpleTarget(target):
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
    o.addSubtree n

proc main() =
  var
    resultTree = createTree()
    args = callArgs(loadPluginInput())
  let module = symText(args.symId).split('.')[^1]
  skip args
  transform(resultTree, args, module)
  saveTree resultTree

main()
