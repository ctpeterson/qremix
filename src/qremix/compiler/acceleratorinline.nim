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

proc main() =
  let input = loadPluginInput()
  var routine = callArgs(input)

  # A pragma on a routine passes the routine as the only statement of a list.
  if routine.kind == TagLit and routine.tagText == "stmts":
    routine = firstChild(routine)
  if routine.kind != TagLit or routine.tagText notin Routines:
    saveTree errorTree("acceleratorInline goes on a procedure; templates " &
      "and iterators are inlined already", routine)
    return
  var
    o = createTree()
    c = firstChild(routine)

  o.openTree(routine.tagText, routine.info)
  # The name, the export marker, the pattern, the generic parameters, the
  # parameters and the result
  for slot in 0..<6: o.takeTree c
  o.openTree("pragmas", c.info)
  if c.kind == TagLit:
    var p = firstChild(c)

    while p.hasMore: o.takeTree p
  o.addIdent "inline"
  o.closeTree()
  skip c
  while c.hasMore: o.takeTree c
  o.closeTree()
  saveTree o

main()
