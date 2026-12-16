#[
file: src/qremix/compiler/copies.nim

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

## Copy a whole field with `:=`, or write a reduction directly into it.

import plugins

proc isReduce(n: NifCursor): bool =
  case n.kind
  of Ident: result = n.identText == "reduce"
  of Symbol: result = n.symId.symBasename == "reduce"
  of TagLit:
    result = false
    for choice in children(n): result = result or isReduce(choice)
  else: result = false

proc blockSum(n: NifCursor; how, loop: var NifCursor): bool =
  ## Whether n is `reduce(how) for ...`, a sum by block. The parser gives
  ## (cmd (call reduce how) (for ...)), a template's argument
  ## (call reduce how (for ...)).
  result = false
  if n.kind != TagLit or n.tagText notin ["cmd", "call"]: return
  var c = firstChild(n)
  if c.kind == TagLit and c.tagText == "call":
    var fn = firstChild(c)
    if not isReduce(fn): return
    skip fn
    if not fn.hasMore: return
    how = fn
    skip fn
    if fn.hasMore: return
  elif isReduce(c):
    skip c
    if not c.hasMore: return
    how = c
  else: return
  skip c
  if c.stmtKind != ForS: return
  loop = c
  skip c
  result = not c.hasMore

proc copyInto(input: NifCursor) =
  ## `dst := src`: sums by block go to dst, fields are copied
  var
    dst = callArgs(input)
    src = dst
    how = NifCursor()
    loop = NifCursor()
    o = createTree()
  skip src
  o.openTree("stmts", src.info)
  if blockSum(src, how, loop):
    o.openTree("call", src.info)
    o.addIdent "remixReduceInto"
    o.addSubtree dst
    o.addSubtree how
    o.addSubtree loop
    o.closeTree()
  else:
    o.openTree("call", src.info)
    o.addIdent "remixCopyField"
    o.addSubtree dst
    o.addSubtree src
    o.closeTree()
  o.closeTree()
  saveTree o

copyInto(loadPluginInput())
