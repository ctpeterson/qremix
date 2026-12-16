#[
file: src/qremix/compiler/copydecls.nim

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

## A field marked with copy gets storage of its own.

import plugins

proc marked(n: NifCursor): bool =
  # In an untyped generic the pragma has yet to resolve to a symbol.
  if n.kind == Ident: return n.identText == "copy"
  if n.kind == TagLit and n.tagText == "pragma":
    let name = firstChild(n)
    return name.kind == Symbol and name.symId.symBasename == "copy"
  false

proc transform(o: var NifBuilder; n: NifCursor) =
  if n.stmtKind in {LetS, VarS, GletS, GvarS}:
    let d = asLocal(n)
    if d.pragmas.kind == TagLit:
      for p in children(d.pragmas):
        if marked(p):
          if d.val.kind == DotToken:
            o.addTree errorTree("copy requires a field initializer", p.info)
            return
          o.openTree(n.tagText, n.info)
          o.addSubtree d.name
          o.addSubtree d.exported
          o.openTree("pragmas", p.info)
          for flag in children(d.pragmas):
            if not marked(flag): o.addSubtree flag
          o.closeTree()
          o.addSubtree d.typ
          o.openTree("call", p.info)
          o.addIdent "remixFieldCopy"
          o.addSubtree d.val
          o.closeTree()
          o.closeTree()
          return
  if n.kind == TagLit:
    var c = n
    o.copyInto(c):
      while c.hasMore:
        o.transform(c)
        skip c
  else: o.addSubtree n

proc main() =
  var output = createTree()
  output.transform(loadPluginInput())
  saveTree output

main()
