#[
file: src/qremix/compiler/foreign.nim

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

## Declare the procedures of a C library. Each gets the library's prefix in C.
## One without a result returns a status there, which the caller's `check`
## receives. A second procedure gives its status:
##
##   foreign "MPI_", "<mpi.h>":
##     proc Barrier(c: Comm)
##
## declares Barrier and BarrierStatus, both of which call MPI_Barrier. Without
## a prefix there is no library, and each procedure calls `missing`.

import plugins

proc nameOf(n: NifCursor): string =
  # Inside a template, names have become symbols.
  if n.kind == Ident: n.identText
  else: n.symId.symBasename

proc signature(o: var NifBuilder; r: Routine; name: string) =
  # Two procedures cannot share the symbols of their parameters.
  o.openTree("proc")
  o.addIdent name
  o.addEmptyNode3()
  o.openTree("params")
  if r.params.kind == TagLit:
    for p in children(r.params):
      let param = asLocal(p)
      o.openTree("param")
      o.addIdent nameOf(param.name)
      o.addEmptyNode2()
      o.addSubtree param.typ
      o.addDotToken()
      o.closeTree()
  o.closeTree()

proc pragma(o: var NifBuilder; name, value: string) =
  o.openTree(name)
  o.addStrLit value
  o.closeTree()

proc returns(o: var NifBuilder; r: Routine) =
  if r.retType.kind == DotToken: o.addIdent "cint"
  else: o.addSubtree r.retType

proc imported(o: var NifBuilder; r: Routine; name, cName, header: string) =
  o.signature(r, name)
  o.returns(r)
  o.openTree("pragmas")
  o.pragma("importc", cName)
  if header.len > 0: o.pragma("header", header)
  o.closeTree()
  o.addEmptyNode2()
  o.closeTree()

proc missing(o: var NifBuilder; r: Routine; name: string) =
  o.signature(r, name)
  o.returns(r)
  o.addEmptyNode2()
  o.openTree("stmts")
  o.openTree("call")
  o.addIdent "missing"
  for i in 0..<3: o.closeTree()

proc checked(o: var NifBuilder; r: Routine; name, status: string) =
  o.signature(r, name)
  o.addEmptyNode3()
  o.openTree("stmts")
  o.openTree("call")
  o.addIdent "check"
  o.openTree("call")
  o.addIdent status
  if r.params.kind == TagLit:
    for p in children(r.params): o.addIdent nameOf(asLocal(p).name)
  for i in 0..<4: o.closeTree()

proc declare(o: var NifBuilder; n: NifCursor; prefix, header: string) =
  let
    r = asRoutine(n)
    name = nameOf(r.name)
    checks = r.retType.kind == DotToken
    status = if checks: name & "Status" else: name

  if prefix.len > 0: o.imported(r, status, prefix & name, header)
  else: o.missing(r, status)
  if checks: o.checked(r, name, status)

proc main() =
  var
    a = callArgs(loadPluginInput())
    o = createTree()
  let prefix = a.stringValue
  skip a
  let header = a.stringValue
  skip a

  o.openTree("stmts")
  if a.stmtKind == StmtsS:
    for n in children(a): o.declare(n, prefix, header)
  else: o.declare(a, prefix, header)
  o.closeTree()
  saveTree o

main()
