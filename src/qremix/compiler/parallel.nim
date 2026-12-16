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

type Loop = object
  statement, lattice: NifCursor
  library, geometry: string
  reduction: string ## The kind of reduction, if it is one
  coarse, target: NifCursor
    ## The lattice of a sum by block, and the field that gets it if it is not
    ## a new one
  blocks, into: bool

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

proc reductionName(n: NifCursor): string =
  var name = n
  if n.exprKind in {OchoiceX, CchoiceX}: name = firstChild(n)
  let text =
    if name.kind == Ident: name.identText
    elif name.kind == Symbol: name.symId.symBasename
    else: ""
  case text
  of "sum": "ReduceSum"
  of "min": "ReduceMin"
  of "max": "ReduceMax"
  else: ""

proc fail(o: var NifBuilder; n: NifCursor; problem: string) =
  o.addTree errorTree(problem, n.info)

proc returns(n: NifCursor): bool =
  ## Whether a kernel returns here
  if n.stmtKind == RetS: return true
  if n.kind != TagLit or
      n.stmtKind in {ProcS, FuncS, IteratorS, TemplateS, MacroS}:
    return false
  var c = firstChild(n)
  while c.hasMore:
    if returns(c): return true
    skip c
  false

proc openLibrary(o: var NifBuilder; l: Loop; name: string) =
  o.openTree("call", l.statement.info)
  o.addSymUse name & ".0." & l.library, l.statement.info

proc addLanes(o: var NifBuilder; l: Loop; kind: string) =
  if kind == "PackedWord":
    o.addSymUse "RemixLanes.0." & l.geometry, l.statement.info
  else: o.addIntLit 1

proc addDomain(o: var NifBuilder; l: Loop; kind: string) =
  o.openTree("call")
  o.addSymUse "domain.0." & l.geometry, l.statement.info
  o.addSubtree l.lattice
  o.addSymUse kind & ".0." & l.geometry, l.statement.info
  o.closeTree()

proc addContribution(o: var NifBuilder; l: Loop; n: NifCursor; kind: string) =
  if n.exprKind == TupX and l.blocks:
    o.fail(n, "a sum by block is of one value")
  elif n.exprKind == TupX:
    var c = firstChild(n)
    o.openTree("tup", n.info)
    while c.hasMore:
      var item = c
      if c.exprKind == KvX or c.otherKind == KvU:
        item = firstChild(c)
        skip item
      o.addContribution(l, item, kind)
      skip c
    o.closeTree()
  elif l.blocks:
    o.openLibrary(l, "remixBlockSample")
    o.addSubtree n
    o.closeTree()
  else:
    o.openLibrary(l, "contribution")
    o.addSubtree n
    o.addLanes(l, kind)
    o.closeTree()

proc addParts(o: var NifBuilder; l: Loop; returned: NifCursor) =
  ## The type of the result for that of what sites return
  if returned.exprKind == TupX:
    var
      c = firstChild(returned)
      i = 0
    o.openTree("tup", returned.info)
    while c.hasMore:
      o.openLibrary(l, "reducedPart")
      o.openTree("at")
      o.addIdent "remixShare"
      o.addIntLit i
      o.closeTree()
      o.closeTree()
      inc i
      skip c
    o.closeTree()
  else:
    o.openLibrary(l, "reducedPart")
    o.addIdent "remixShare"
    o.closeTree()

# A loop's result has the type that the last return in its body does. This
# takes the declarations before it, which tell the type, and nothing else.

proc lastBranch(n: NifCursor): NifCursor =
  result = NifCursor()
  var c = firstChild(n)
  while c.hasMore:
    if returns(c): result = c
    skip c

proc lastChild(n: NifCursor): NifCursor =
  result = NifCursor()
  var c = firstChild(n)
  while c.hasMore:
    result = c
    skip c

proc returned(n: NifCursor): NifCursor =
  ## What the last return has
  if n.stmtKind == RetS: return firstChild(n)
  if n.kind == TagLit:
    var
      c = firstChild(n)
      last = NifCursor()
      found = false
    while c.hasMore:
      if returns(c):
        last = c
        found = true
      skip c
    if found: return returned(last)
  NifCursor()

proc addValue(o: var NifBuilder; l: Loop; n: NifCursor; kind: string)

proc addValues(o: var NifBuilder; l: Loop; n: NifCursor; kind: string) =
  ## Statements that end with what they return
  var
    last = -1
    i = 0
    c = firstChild(n)
  while c.hasMore:
    if returns(c): last = i
    inc i
    skip c
  i = 0
  c = firstChild(n)
  while c.hasMore and i <= last:
    if i == last: o.addValue(l, c, kind)
    elif c.stmtKind in {LetS, VarS, ConstS, TypeS, TemplateS, CursorS,
                        UnpackdeclS}:
      o.addSubtree c
    inc i
    skip c

proc addValue(o: var NifBuilder; l: Loop; n: NifCursor; kind: string) =
  case n.stmtKind
  of RetS:
    let value = firstChild(n)
    if value.kind == DotToken:
      o.fail(n, "a site of a reduction has to return something")
    else: o.addContribution(l, value, kind)
  of StmtsS: o.addValues(l, n, kind)
  of WhenS:
    # Only one of the branches may be valid.
    var c = firstChild(n)
    o.openTree("when", n.info)
    while c.hasMore:
      var part = firstChild(c)
      o.openTree(c.tagId, c.info)
      while part.hasMore:
        if returns(part):
          o.openTree("stmts", part.info)
          o.addValue(l, part, kind)
          o.closeTree()
        else: o.addSubtree part
        skip part
      o.closeTree()
      skip c
    o.closeTree()
  of ForS, WhileS:
    o.fail(n, "the last return of a reduction cannot be in an inner loop")
  else:
    o.openTree("block", n.info)
    o.addDotToken()
    o.openTree("stmts", n.info)
    if n.stmtKind == BlockS: o.addValue(l, lastChild(n), kind)
    else:
      # The last branch of an if or a case
      var
        branch = lastBranch(n)
        body = branch
      if branch.stmtKind != StmtsS:
        var c = firstChild(branch)
        while c.hasMore:
          if returns(c): body = c
          skip c
      o.addValue(l, body, kind)
    o.closeTree()
    o.closeTree()

proc addBody(o: var NifBuilder; l: Loop; n: NifCursor; kind: string) =
  ## The loop's body, in which nothing returns
  if n.stmtKind == RetS:
    let value = firstChild(n)
    if value.kind == DotToken:
      o.fail(n, "a site of a reduction has to return something")
      return
    o.openLibrary(l, "contribute")
    o.addContribution(l, value, kind)
    o.addSymUse l.reduction & ".0." & l.library, n.info
    o.addLanes(l, kind)
    o.addIdent "remixShare"
    o.addIdent "remixSum"
    o.closeTree()
  elif returns(n):
    var c = firstChild(n)
    o.openTree(n.tagId, n.info)
    while c.hasMore:
      o.addBody(l, c, kind)
      skip c
    o.closeTree()
  else: o.addSubtree n

proc addSample(o: var NifBuilder; l: Loop; kind: string) =
  ## What some site returns, which is only for its type
  let
    n = l.statement
    f = asForStmt(n)
  o.openTree("block", n.info)
  o.addDotToken()
  o.openTree("stmts", n.info)
  o.openTree("let", n.info)
  o.addSubtree asLocal(firstChild(f.vars)).name
  o.addEmptyNode3()
  o.openLibrary(l, "domainSite")
  o.addDomain(l, kind)
  o.addIntLit 0
  o.closeTree()
  o.closeTree()
  o.addValue(l, f.body, kind)
  o.closeTree()
  o.closeTree()

proc openResult(o: var NifBuilder; l: Loop; name: string) =
  o.openTree("var", l.statement.info)
  o.addIdent name
  o.addEmptyNode3()
  o.openLibrary(l, "unset")
  o.openTree("call")
  o.addIdent "typeof"

proc closeResult(o: var NifBuilder) =
  for i in 0..<3: o.closeTree()

proc emitSites(o: var NifBuilder; l: Loop; kind: string) =
  let
    n = l.statement
    f = asForStmt(n)
  o.openTree("for", n.info)
  o.openTree("call")
  o.openTree("cchoice")
  o.addSymUse "siteIndices.0." & l.library, n.info
  o.addSymUse "siteIndices.1." & l.library, n.info
  o.closeTree()
  o.addDomain(l, kind)
  o.closeTree()
  o.addSubtree f.vars
  if l.reduction.len > 0: o.addBody(l, f.body, kind)
  else: o.addSubtree f.body
  o.closeTree()

# A sum by block is two loops. The first sums parts of blocks, on a lattice
# between the two, and the second the parts of each block:
#
#   for p in parts.sites(kind):
#     for n in fine.sites(p): <body, whose returns add to the part>
#   for x in coarse.sites(kind):
#     for p in parts.sites(x): <add the part>

proc local(o: var NifBuilder; kind, name: string) =
  o.openTree(kind)
  o.addIdent name
  o.addEmptyNode3()

proc loopVariable(o: var NifBuilder; name: string) =
  o.openTree("unpackflat")
  o.local("let", name)
  o.addDotToken()
  o.closeTree()
  o.closeTree()

proc call(o: var NifBuilder; name: string; args: openArray[string]) =
  o.openTree("call")
  o.addIdent name
  for arg in args: o.addIdent arg
  o.closeTree()

proc openSites(o: var NifBuilder; l: Loop; name, lattice, kind: string) =
  ## `for name in lattice.sites(kind)`, parallel
  let n = l.statement
  o.openTree("for", n.info)
  o.openTree("call")
  o.openTree("cchoice")
  o.addSymUse "siteIndices.0." & l.library, n.info
  o.addSymUse "siteIndices.1." & l.library, n.info
  o.closeTree()
  o.openTree("call")
  o.addSymUse "domain.0." & l.geometry, n.info
  o.addIdent lattice
  o.addSymUse kind & ".0." & l.geometry, n.info
  o.closeTree()
  o.closeTree()
  o.loopVariable(name)
  o.openTree("stmts", n.info)

proc addZero(o: var NifBuilder; l: Loop; kind: string) =
  ## var remixAcc, the sum of nothing
  o.local("var", "remixAcc")
  o.openLibrary(l, "remixBlockZero")
  o.addIdent "remixZero"
  o.addLanes(l, kind)
  o.addSymUse kind & ".0." & l.geometry, l.statement.info
  o.closeTree()
  o.closeTree()

proc addPart(o: var NifBuilder; l: Loop; n: NifCursor) =
  ## The body of the first loop, where a return adds to the part
  if n.stmtKind == RetS:
    let value = firstChild(n)
    if value.kind == DotToken:
      o.fail(n, "a site of a reduction has to return something")
      return
    o.openTree("stmts", n.info)
    o.openTree("asgn", n.info)
    o.addIdent "remixAcc"
    o.openTree("infix")
    o.addIdent "+"
    o.addIdent "remixAcc"
    o.openLibrary(l, "remixBlockPart")
    o.call("typeof", ["remixAcc"])
    o.addSubtree value
    o.closeTree()
    o.closeTree()
    o.closeTree()
    o.openTree("break", n.info)
    o.addIdent "remixNext"
    o.closeTree()
    o.closeTree()
  elif returns(n):
    var c = firstChild(n)
    o.openTree(n.tagId, n.info)
    while c.hasMore:
      o.addPart(l, c)
      skip c
    o.closeTree()
  else: o.addSubtree n

proc emitTarget(o: var NifBuilder; l: Loop) =
  if l.into: o.addSubtree l.target
  else: o.addIdent "remixResult"

proc emitBlocks(o: var NifBuilder; l: Loop; kind: string) =
  let
    n = l.statement
    f = asForStmt(n)
  o.openTree("block", n.info)
  o.addDotToken()
  o.openTree("stmts", n.info)
  o.local("let", "remixFine")
  o.addSubtree l.lattice
  o.closeTree()
  o.local("let", "remixCoarse")
  o.openLibrary(l, "remixCoarseOf")
  o.addSubtree l.coarse
  o.closeTree()
  o.closeTree()
  o.local("let", "remixParts")
  o.openLibrary(l, "remixPartsOf")
  o.addIdent "remixFine"
  o.addIdent "remixCoarse"
  o.closeTree()
  o.closeTree()
  o.openResult(l, "remixZero")
  o.addSample(l, kind)
  o.closeResult()
  o.local("var", "remixScratch")
  o.openTree("call")
  o.addIdent "newField"
  o.addIdent "remixParts"
  o.call("typeof", ["remixZero"])
  o.closeTree()
  o.closeTree()
  if not l.into:
    o.local("var", "remixResult")
    o.openTree("call")
    o.addIdent "newField"
    o.addIdent "remixCoarse"
    o.call("typeof", ["remixZero"])
    o.closeTree()
    o.closeTree()
  o.local("var", "remixStore")
  o.openLibrary(l, "remixBlockTarget")
  o.emitTarget(l)
  o.addIdent "remixCoarse"
  o.closeTree()
  o.closeTree()

  o.local("var", "remixPartView")
  o.call("view", ["remixScratch", "WriteDiscard"])
  o.closeTree()

  # The parts
  o.openTree("block", n.info)
  o.addDotToken()
  o.openTree("stmts", n.info)
  o.openSites(l, "remixPart", "remixParts", kind)
  o.addZero(l, kind)
  o.openTree("for", n.info)
  o.call("sites", ["remixFine", "remixPart"])
  o.addSubtree f.vars
  o.openTree("stmts", n.info)
  o.openTree("block", n.info)
  o.addIdent "remixNext"
  o.openTree("stmts", n.info)
  o.addPart(l, f.body)
  for i in 0..<4: o.closeTree()
  o.openTree("asgn")
  o.openTree("at")
  o.addIdent "remixPartView"
  o.addIdent "remixPart"
  o.closeTree()
  o.addIdent "remixAcc"
  o.closeTree()
  for i in 0..<4: o.closeTree()

  # The blocks
  o.openTree("block", n.info)
  o.addDotToken()
  o.openTree("stmts", n.info)
  o.local("let", "remixPartRead")
  o.openLibrary(l, "remixReadBack")
  o.addIdent "remixPartView"
  o.closeTree()
  o.closeTree()
  o.local("var", "remixOut")
  o.openTree("call")
  o.addIdent "view"
  o.emitTarget(l)
  o.addIdent "WriteDiscard"
  o.closeTree()
  o.closeTree()
  o.openSites(l, "remixSite", "remixCoarse", kind)
  o.addZero(l, kind)
  o.openTree("for", n.info)
  o.call("sites", ["remixParts", "remixSite"])
  o.loopVariable("remixPart")
  o.openTree("stmts", n.info)
  o.openTree("asgn")
  o.addIdent "remixAcc"
  o.openTree("infix")
  o.addIdent "+"
  o.addIdent "remixAcc"
  o.openTree("at")
  o.addIdent "remixPartRead"
  o.addIdent "remixPart"
  o.closeTree()
  o.closeTree()
  o.closeTree()
  o.closeTree()
  o.closeTree()
  o.openTree("asgn")
  o.openTree("at")
  o.addIdent "remixOut"
  o.addIdent "remixSite"
  o.closeTree()
  o.openLibrary(l, "remixBlockStored")
  o.addIdent "remixStore"
  o.addIdent "remixAcc"
  o.addLanes(l, kind)
  o.addSymUse kind & ".0." & l.geometry, n.info
  o.closeTree()
  o.closeTree()
  o.closeTree()
  o.closeTree()
  o.openLibrary(l, "remixClose")
  o.addIdent "executionContext"
  o.addIdent "remixOut"
  o.closeTree()
  o.closeTree()
  o.closeTree()

  if not l.into: o.addIdent "remixResult"
  o.closeTree()
  o.closeTree()

proc emitLoop(o: var NifBuilder; l: Loop; kind: string) =
  let
    n = l.statement
    body = asForStmt(n).body
  if l.reduction.len == 0:
    o.emitSites(l, kind)
    return
  if not returns(body):
    o.fail(n, "a reduction needs sites that return something")
    return

  if l.blocks and returned(body).exprKind == TupX:
    o.fail(n, "a sum by block is of one value")
    return

  o.openTree("when", n.info)
  o.openTree("elif", n.info)
  o.openTree("call", n.info)
  o.addIdent "compiles"
  o.addSample(l, kind)
  o.closeTree()
  o.openTree("stmts", n.info)
  if l.blocks:
    o.emitBlocks(l, kind)
    o.closeTree()
    o.closeTree()
    o.openTree("else", n.info)
    o.openTree("stmts", n.info)
    if l.into: o.openTree("discard", n.info)
    o.addSample(l, kind)
    if l.into: o.closeTree()
    o.closeTree()
    o.closeTree()
    o.closeTree()
    return
  o.openTree("block", n.info)
  o.addDotToken()
  o.openTree("stmts", n.info)
  o.openResult(l, "remixShare")
  o.addSample(l, kind)
  o.closeResult()
  o.openResult(l, "remixSum")
  # The type of a tuple would be taken for a tuple of types.
  o.openTree("block", n.info)
  o.addDotToken()
  o.openTree("stmts", n.info)
  o.addParts(l, returned(body))
  o.closeTree()
  o.closeTree()
  o.closeResult()
  o.emitSites(l, kind)
  o.addIdent "remixSum"
  o.closeTree()
  o.closeTree()
  o.closeTree()
  o.closeTree()
  o.openTree("else", n.info)
  o.openTree("stmts", n.info)
  # Show what is wrong with it.
  o.addSample(l, kind)
  o.closeTree()
  o.closeTree()
  o.closeTree()

proc main() =
  let input = loadPluginInput()
  var
    c = firstChild(input)
    how = NifCursor()
    o = createTree()
  let
    into = c.kind == Ident and c.identText == "lowerReductionInto"
    reducing = into or c.kind == Ident and c.identText == "lowerReduction"
  var target = NifCursor()
  skip c # template name
  let context = c
  skip c
  let domainKind = c
  skip c
  if into:
    target = c
    skip c
  if reducing:
    how = c
    skip c
  # `remixBlockSum(coarse): for ...` gives the loop in statements.
  var n = c
  if n.stmtKind == StmtsS:
    let first = firstChild(n)
    var rest = first
    skip rest
    if first.stmtKind == ForS and not rest.hasMore: n = first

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
      loop = Loop(statement: n, library: suffix, geometry: geometry)

    if reducing:
      loop.reduction = reductionName(how)
      if loop.reduction.len == 0:
        # A lattice: sums by block
        loop.reduction = "ReduceSum"
        loop.blocks = true
        loop.coarse = how
      loop.into = into
      loop.target = target

    # The lattice and the kind of sites, of l.sites(kind) or sites(l, kind)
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
    elif into and not loop.blocks:
      o.addTree errorTree(
        "a block sum requires a coarse lattice", n.info
      )
    else:
      loop.lattice = lattice
      # Scalar sites for Dense; for Packed, whole words on a CPU, lanes on a GPU
      o.openTree("when", n.info)
      o.openTree("elif")
      o.openTree("infix")
      o.addIdent "=="
      o.addSubtree kind
      o.addSymUse "Dense.0." & geometry, n.info
      o.closeTree()
      o.openTree("stmts")
      o.emitLoop(loop, "ScalarSite")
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
      o.emitLoop(loop, "PackedWord")
      o.closeTree()
      o.closeTree()

      o.openTree("else")
      o.openTree("stmts")
      o.emitLoop(loop, "PackedLane")
      o.closeTree()
      o.closeTree()
      o.closeTree()
  saveTree o

main()
