#[
file: src/qremix/compiler/parallel.nim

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

## Select the loop index type before body checking. Typing, generic
## specialization and subsequent capture outlining stay with existing Nimony.
##
## One loop body serves CPUs and GPUs, as with accelerator_for in Grid
## (https://github.com/paboyle/Grid). As there, a packed loop gives the body
## whole SIMD words on a CPU and single lanes on a GPU. See ATTRIBUTION.md.

import plugins

import std/strutils

proc librarySites(n: NifCursor; suffix: string): bool =
  if n.kind == Ident: return n.identText == "sites"
  if n.kind == Symbol:
    return n.symId.symBasename == "sites" and
      symText(n.symId).endsWith("." & suffix)
  if n.exprKind in {OchoiceX, CchoiceX}:
    var c = firstChild(n)
    while c.hasMore:
      if librarySites(c, suffix): return true
      skip c
  false

proc emitLoop(
  o: var NifBuilder;
  n: NifCursor,
  lattice: NifCursor;
  kind: string,
  library: string,
  geometry: string
) =
  let f = asForStmt(n)
  o.openTree("for", n.info)
  o.openTree("call")
  o.openTree("cchoice")
  o.addSymUse "siteIndices.0." & library, n.info
  o.addSymUse "siteIndices.1." & library, n.info
  o.closeTree()
  o.openTree("call")
  o.addSymUse "domain.0." & geometry, n.info
  o.addSubtree lattice
  o.addSymUse kind & ".0." & geometry, n.info
  o.closeTree()
  o.closeTree()
  o.addSubtree f.vars
  o.addSubtree f.body
  o.closeTree()

proc main() =
  let input = loadPluginInput()
  var c = firstChild(input)
  skip c # template name
  let context = c
  skip c
  let domainKind = c
  skip c
  let n = c
  var o = createTree()
  if context.kind != Symbol or domainKind.kind != Symbol or
      n.stmtKind != ForS or asForStmt(n).iter.exprKind != CallX:
    o.addTree errorTree("parallel requires one library site loop", n.info)
  else:
    let
      suffix = symText(context.symId).split('.')[^1]
      geometry = symText(domainKind.symId).split('.')[^1]
      f = asForStmt(n)
    var
      fn = firstChild(f.iter)
      lattice = NifCursor()
      kind = NifCursor()
      valid = false

    if fn.exprKind == DotX:
      var dot = firstChild(fn)
      lattice = dot
      skip dot
      valid = librarySites(dot, suffix)
      skip fn
    elif librarySites(fn, suffix):
      skip fn
      if fn.hasMore:
        lattice = fn
        skip fn
        valid = true
    if valid and fn.hasMore:
      kind = fn
      skip fn

    if not valid or not kind.hasMore or fn.hasMore:
      o.addTree errorTree("parallel requires one library site loop", n.info)
    else:
      o.openTree("when", n.info)
      o.openTree("elif")
      o.openTree("infix")
      o.addIdent "=="
      o.addSubtree kind
      o.addSymUse "Dense.0." & geometry, n.info
      o.closeTree()
      o.openTree("stmts")
      o.emitLoop(n, lattice, "ScalarSite", suffix, geometry)
      o.closeTree()
      o.closeTree()

      o.openTree("elif")
      o.openTree("infix")
      o.addIdent "or"
      o.openTree("infix")
      o.addIdent "=="
      o.addIdent "executionLocation"
      o.addSymUse "Host.0." & suffix, n.info
      o.closeTree()
      o.addSymUse "cpuBuild.0." & suffix, n.info
      o.closeTree()
      o.openTree("stmts")
      o.emitLoop(n, lattice, "PackedWord", suffix, geometry)
      o.closeTree()
      o.closeTree()

      o.openTree("else")
      o.openTree("stmts")
      o.emitLoop(n, lattice, "PackedLane", suffix, geometry)
      o.closeTree()
      o.closeTree()
      o.closeTree()
  saveTree o

main()
