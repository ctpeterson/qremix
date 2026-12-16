#[
file: src/qremix/compiler/outline.nim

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

## Typed site-loop lowering. Ordinary templates carry the lexical context; this
## pass outlines a site body with explicit value captures. The stock compiler
## still owns typing, specialization, hooks and device closure.
##
## A body has sites of other lattices of the loop's family: `n -> coarse`,
## those of a block, `fine.sites(x)`, and those of a word, `x.unpack()`. The
## launch makes a map for each pair of lattices and a shape for each word,
## which the kernel captures, and checks that the lattices are of a family.
## A lattice that the body asks for coordinates and nothing else is captured
## as the coordinates of its sites, which it asks instead.
##
## The loops follow accelerator_for and thread_for in Grid
## (https://github.com/paboyle/Grid). See ATTRIBUTION.md.

import plugins

import std/sets
import std/strutils
import std/hashes

type Lowering = object
  ## What the pass knows of a context. `arrows`, `indices`, `iterators` and
  ## `contributions` hold the instances of the library's `->`, of its `[]`,
  ## `[]=`, `partAt`, `value`, `loaded`, of `siteIndices` and of `contribute`.
  ## `moves`, `siteIterators` and `unpacks` hold those of remixOnLattice,
  ## which `n -> lattice` is, and of the iterators `sites` and `unpack`.
  ## `variables` are variables and parameters, `views` those whose type is in
  ## `viewTypes`, the instances of FieldView. `packedProducts` are the
  ## packed matrix overloads and `queries` ask a lattice for coordinates.
  ## `library` is the suffix of the
  ## library's symbols, `moduleKey` distinguishes contexts in kernel names
  ## and `serial` counts the kernels so far.
  arrows: HashSet[SymId]
  variables, views, indices: HashSet[SymId]
  viewTypes, iterators, packedProducts, contributions: HashSet[SymId]
  queries: HashSet[SymId]
  moves, siteIterators, unpacks: HashSet[SymId]
  library, geometry, coordinates, moduleKey: string
  serial: int

# A view read through a stencil, as p and s in p[n -> s.forward[0]]. Its sites
# are on a lattice, the loop's if that is the default symbol, and are lanes of
# words if `lanes` is. They are the loop's (AtLoop), those of the loop moved to
# a coarser lattice (Moved), or those of an inner loop (Inner), whose halos the
# loop waits for.
type ShiftPair = tuple[field, stencil, lattice: SymId; lanes: bool; mode: int]

const
  AtLoop = 0
  Moved = 1
  Inner = 2

type
  Site = object
    ## A site of the body: the loop's, or one of an inner loop over a block
    ## or the sites of a word. Its lattice is the loop's if it is the default.
    sym, lattice: SymId
    lanes: bool

  Analysis = object
    ## The sites of a loop's body, the maps and the shapes of slots that it
    ## needs, the lattices that it asks for coordinates and nothing else, and
    ## the lattice of each view
    sites: seq[Site]
    maps: seq[tuple[source, target: SymId]]
    shapes, coordinates: seq[SymId]
    views: seq[tuple[view, lattice: SymId]]
    problem: string

type Reduction = object
  ## What a loop does with the values that its sites return, as the first of
  ## them says. Each has the type of the variable `share`.
  found: bool
  how, lanes: NifCursor
  share, sum: SymId

proc owned(f: Lowering; sym: SymId; name: string): bool =
  sym.symBasename == name and symText(sym).endsWith("." & f.library)

proc collect(f: var Lowering; n: NifCursor) =
  # The typed region contains the uses of generic instances, not their
  # definitions. A local symbol has no module suffix. Locals from enclosing
  # scopes are potential captures even if declared outside this region.
  var c = n
  c.linearScan:
    for child in children(c):
      if child.kind != Symbol: continue
      let
        sym = child.symId
        name = child.symText
      if name.count('.') == 1:
        f.variables.incl sym
        continue
      # Before specialization a query still names its defining module.
      if name.endsWith("." & f.geometry) or
          name.endsWith("." & f.coordinates):
        if sym.symBasename in ["coordinate", "globalCoords", "siteParity",
                               "globalLinear"]:
          f.queries.incl sym
      if ".I" notin name and not name.endsWith("." & f.library): continue
      case sym.symBasename
      of "siteIndices": f.iterators.incl sym
      of "[]", "[]=", "partAt", "value", "loaded": f.indices.incl sym
      of "FieldView", "ProjectedView": f.viewTypes.incl sym
      of "->": f.arrows.incl sym
      of "contribute": f.contributions.incl sym
      of "remixOnLattice": f.moves.incl sym
      of "sites": f.siteIterators.incl sym
      of "unpack": f.unpacks.incl sym
      of "remixPackedProduct": f.packedProducts.incl sym
      of "coordinate", "globalCoords", "siteParity", "globalLinear":
        f.queries.incl sym
      else: discard

  # Variables, once every type of view is known
  c = n
  c.linearScan:
    if c.stmtKind in {LetS, VarS, GletS, GvarS, ResultS, CursorS} or
        c.otherKind == ParamU:
      let d = asLocal(c)
      if d.name.kind == SymbolDef:
        f.variables.incl d.name.symId
        if d.typ.kind == Symbol and d.typ.symId in f.viewTypes:
          f.views.incl d.name.symId

proc selectorRoot(n: NifCursor): SymId =
  result = default(SymId)
  # s.east, s.family[i,j], and s[k] all have one explicit view receiver.
  if n.kind == Symbol: return n.symId
  if n.exprKind == DotX or
    (n.kind == TagLit and n.tagText in ["expr", "tupat"]):
    return selectorRoot(firstChild(n))
  if n.kind == TagLit and n.tagText in ["baseobj", "conv", "hconv"]:
    var value = firstChild(n)
    while value.hasMore:
      let root = selectorRoot(value)
      if root != default(SymId): result = root
      skip value
    return
  if n.exprKind in {CallX, HcallX, InfixX}:
    var c = firstChild(n)
    skip c
    if c.hasMore: return selectorRoot(c)

proc unwrapped(n: NifCursor): NifCursor =
  ## The value of an expression that a template left, as `n -> l` is
  result = n
  while result.kind == TagLit and result.tagText == "expr":
    var c = firstChild(result)
    var last = c
    while c.hasMore:
      last = c
      skip c
    result = last

proc sole(n: NifCursor): NifCursor =
  ## The value that a template left, if the expression has nothing else
  result = n
  while result.kind == TagLit and result.tagText == "expr":
    let value = firstChild(result)
    var after = value
    skip after
    if after.hasMore: return
    result = value

proc isCall(n: NifCursor): bool = n.exprKind in {CallX, HcallX, InfixX, CmdX}

proc queried(f: Lowering; n: NifCursor): SymId =
  ## The lattice variable that n asks for coordinates, or the default symbol
  result = default(SymId)
  if not isCall(n): return
  var c = firstChild(n)
  if c.kind != Symbol or c.symId notin f.queries: return
  skip c
  if c.kind == Symbol: result = c.symId

proc site(a: Analysis; sym: SymId): int =
  ## Which site of the body sym is, or -1
  for i, s in a.sites:
    if s.sym == sym: return i
  -1

proc mapIndex(a: Analysis; source, target: SymId): int =
  ## Which map goes from the sites of source to those of target, or -1
  for i, m in a.maps:
    if m.source == source and m.target == target: return i
  -1

proc mapOf(a: var Analysis; source, target: SymId): int =
  ## The map from the sites of source to those of target, added if new
  result = a.mapIndex(source, target)
  if result < 0:
    result = a.maps.len
    a.maps.add (source: source, target: target)

proc shapeOf(a: var Analysis; lattice: SymId): int =
  result = a.shapes.find(lattice)
  if result < 0:
    result = a.shapes.len
    a.shapes.add lattice

proc moved(
  f: Lowering;
  a: Analysis;
  n: NifCursor;
  origin: var int;
  lattice: var SymId
): bool =
  ## Whether n is `x -> l`: the site x of the body on the lattice l
  result = false
  let n = unwrapped(n)
  if not isCall(n): return
  var c = firstChild(n)
  if c.kind != Symbol or c.symId notin f.moves: return
  skip c
  if c.kind != Symbol or a.site(c.symId) < 0: return
  origin = a.site(c.symId)
  skip c
  if c.kind != Symbol: return
  lattice = c.symId
  result = true

proc movesSite(f: Lowering; n: NifCursor): bool =
  ## Whether n is a call of `->` with a lattice, valid or not
  let n = unwrapped(n)
  if not isCall(n): return false
  let c = firstChild(n)
  c.kind == Symbol and c.symId in f.moves

proc innerLoop(
  f: Lowering;
  a: Analysis;
  n: NifCursor;
  over: var int;
  lattice: var SymId;
  unpacking: var bool
): bool =
  ## Whether n is a loop over the sites of a block, `for m in l.sites(x)`, or
  ## of a word, `for y in x.unpack()`, where x is a site of the body
  result = false
  if n.stmtKind != ForS: return
  let s = asForStmt(n)
  if not isCall(s.iter): return
  var c = firstChild(s.iter)
  if c.kind != Symbol: return
  if c.symId in f.unpacks:
    skip c
    if c.kind != Symbol or a.site(c.symId) < 0: return
    over = a.site(c.symId)
    unpacking = true
    result = true
  elif c.symId in f.siteIterators:
    skip c
    let l = c
    skip c
    if c.kind != Symbol or a.site(c.symId) < 0: return
    over = a.site(c.symId)
    unpacking = false
    lattice = if l.kind == Symbol: l.symId else: default(SymId)
    result = true

proc gatherSites(f: Lowering; a: var Analysis; n: NifCursor) =
  ## The sites of inner loops, with the maps and shapes of slots that they
  ## need, in the order of the body, and the maps of `->`
  var
    over = -1
    lattice = default(SymId)
    unpacking = false
  if n.stmtKind == TemplateS: return
  if f.innerLoop(a, n, over, lattice, unpacking):
    let
      s = asForStmt(n)
      outer = a.sites[over]
      name = asLocal(firstChild(s.vars)).name.symId
    if unpacking:
      # The loop's own shape is in the domain that the kernel captures.
      if outer.lattice != default(SymId): discard a.shapeOf(outer.lattice)
      a.sites.add Site(sym: name, lattice: outer.lattice, lanes: true)
    elif lattice == default(SymId):
      if a.problem.len == 0:
        a.problem = "name the lattice of `sites` with a variable"
    else:
      discard a.mapOf(lattice, outer.lattice)
      a.sites.add Site(sym: name, lattice: lattice, lanes: outer.lanes)
  elif f.movesSite(n):
    if f.moved(a, n, over, lattice):
      discard a.mapOf(a.sites[over].lattice, lattice)
    elif a.problem.len == 0:
      a.problem = "`->` takes a site of the loop or of an inner loop, " &
        "and a lattice variable"
    return
  if n.kind == TagLit:
    var c = firstChild(n)
    while c.hasMore:
      f.gatherSites(a, c)
      skip c

proc shifted(
  f: Lowering;
  a: Analysis;
  n: NifCursor;
  pair: var ShiftPair;
  at, selector: var NifCursor
): bool =
  ## Whether `n` reads a view at a shifted site, as in p[n -> s.east]. Then
  ## `pair` has p and s, `at` is at the site and `selector` at s.east.
  result = false
  if not isCall(n): return
  var c = firstChild(n)
  if c.kind != Symbol or c.symId notin f.indices or
      c.symId.symBasename != "[]": return
  skip c
  if c.kind != Symbol or c.symId notin f.views: return
  let field = c.symId
  skip c
  if not isCall(c): return
  var arrow = firstChild(c)
  if arrow.kind != Symbol or arrow.symId notin f.arrows: return
  skip arrow
  var
    origin = -1
    lattice = default(SymId)
    lanes = false
    mode = Inner
  if arrow.kind == Symbol and a.site(arrow.symId) >= 0:
    let s = a.sites[a.site(arrow.symId)]
    lattice = s.lattice
    lanes = s.lanes
    if arrow.symId == a.sites[0].sym: mode = AtLoop
  elif f.moved(a, arrow, origin, lattice):
    lanes = a.sites[origin].lanes
    if origin == 0: mode = Moved
  else: return
  at = arrow
  skip arrow
  let root = selectorRoot(arrow)
  if root notin f.variables: return
  pair = (field: field, stencil: root, lattice: lattice, lanes: lanes,
    mode: mode)
  selector = arrow
  result = true

proc viewOn(f: Lowering; a: var Analysis; view, lattice: SymId): bool =
  ## Record that the view is read or written at sites of the lattice. A view
  ## has one lattice in a loop.
  for v in a.views:
    if v.view == view:
      if v.lattice != lattice and a.problem.len == 0:
        a.problem = "a view is read or written at the sites of one lattice " &
          "in a loop"
      return v.lattice == lattice
  a.views.add (view: view, lattice: lattice)
  true

proc validSites(f: Lowering; a: var Analysis; n: NifCursor): bool =
  # A whole view may only occur as the receiver of library indexing at a site
  # of the body: the loop's, one of an inner loop, either moved to a coarser
  # lattice, or a neighbour of one of these. Helpers consume site values,
  # never unchecked whole-field handles. Uses of a template declared in the
  # body are already expanded.
  var
    pair = default(ShiftPair)
    at = NifCursor()
    selector = NifCursor()
    origin = -1
    lattice = default(SymId)
  if n.stmtKind == TemplateS: return true
  if f.shifted(a, n, pair, at, selector):
    if not f.viewOn(a, pair.field, pair.lattice): return false
    return f.validSites(a, selector)
  if n.kind == Symbol: return n.symId notin f.views
  if n.kind != TagLit: return true
  if isCall(n):
    let fn = firstChild(n)
    if fn.kind == Symbol and fn.symId in f.indices:
      var arg = firstChild(n)
      skip arg
      if arg.kind == Symbol and arg.symId in f.views:
        let view = arg.symId
        skip arg
        if arg.kind == Symbol and a.site(arg.symId) >= 0:
          if not f.viewOn(a, view, a.sites[a.site(arg.symId)].lattice):
            return false
        elif f.moved(a, arg, origin, lattice):
          if fn.symId.symBasename == "[]=":
            if a.problem.len == 0:
              a.problem = "sites of a coarser lattice hold many of the " &
                "loop's: write them in a loop over that lattice"
            return false
          if not f.viewOn(a, view, lattice): return false
        else: return false
        skip arg
        while arg.hasMore:
          if not f.validSites(a, arg): return false
          skip arg
        return true
  var c = firstChild(n)
  if n.exprKind == DotX: return f.validSites(a, c)
  if n.exprKind == KvX or n.otherKind == KvU: skip c
  while c.hasMore:
    if not f.validSites(a, c): return false
    skip c
  true

proc storageIndexOnly(f: Lowering; a: Analysis; n: NifCursor): bool =
  # Packed GPU lanes only need their word and lane for field indexing, for
  # moving to a coarser lattice and for the sites of its block. Keep the full
  # token when user code reads it or passes it to another routine.
  let loop = a.sites[0].sym
  var
    origin = -1
    lattice = default(SymId)
  if n.stmtKind == TemplateS: return true
  if n.kind == Symbol: return n.symId != loop
  if n.kind != TagLit: return true
  if f.moved(a, n, origin, lattice): return true
  var c = firstChild(n)
  if isCall(n) and c.kind == Symbol and c.symId in f.siteIterators:
    var arg = c
    skip arg
    skip arg
    if arg.kind == Symbol and arg.symId == loop: return true
  if isCall(n) and c.kind == Symbol and c.symId in f.indices:
    var arg = c
    skip arg
    if arg.kind == Symbol and arg.symId in f.views:
      skip arg
      if arg.kind == Symbol and arg.symId == loop:
        skip arg
        c = arg
      else:
        var
          pair = default(ShiftPair)
          at = NifCursor()
          selector = NifCursor()
        if f.shifted(a, n, pair, at, selector):
          # The shifted read takes its site, of this loop, of an inner loop
          # or moved, and needs only the word and lane of it.
          return f.storageIndexOnly(a, selector)
  while c.hasMore:
    if not f.storageIndexOnly(a, c): return false
    skip c
  true

proc collectUses(
  f: Lowering;
  a: Analysis;
  n: NifCursor;
  locals: HashSet[SymId];
  caps, asked: var seq[SymId];
  pairs: var seq[ShiftPair]
) =
  ## The variables that n uses, the lattices that it asks for coordinates and
  ## the views that it reads through stencils
  let query = f.queried(n)
  var
    pair = default(ShiftPair)
    at = NifCursor()
    selector = NifCursor()
    origin = -1
    lattice = default(SymId)
  if n.stmtKind == TemplateS: return
  # The lattices of `->` and of blocks are used only for maps, which the loop
  # makes before it starts.
  if f.moved(a, n, origin, lattice): return
  if f.shifted(a, n, pair, at, selector):
    if pair notin pairs: pairs.add pair
    f.collectUses(a, selector, locals, caps, asked, pairs)
  elif query != default(SymId) and query notin locals:
    if query notin asked: asked.add query
    var c = firstChild(n)
    skip c
    skip c
    while c.hasMore:
      f.collectUses(a, c, locals, caps, asked, pairs)
      skip c
  elif n.kind == Symbol:
    if n.symId in f.variables and n.symId notin locals and n.symId notin caps:
      caps.add n.symId
  elif n.kind == TagLit:
    var
      over = -1
      unpacking = false
      c = firstChild(n)
    if f.innerLoop(a, n, over, lattice, unpacking):
      # The iterator, then the loop's variables and body
      skip c
      while c.hasMore:
        f.collectUses(a, c, locals, caps, asked, pairs)
        skip c
      return
    if n.exprKind == DotX:
      # Field names share the local symbol namespace.
      f.collectUses(a, c, locals, caps, asked, pairs)
      return
    if n.exprKind == KvX or n.otherKind == KvU: skip c
    while c.hasMore:
      f.collectUses(a, c, locals, caps, asked, pairs)
      skip c

proc captures(
  f: Lowering;
  a: var Analysis;
  n: NifCursor;
  results: array[2, SymId];
  pairs: var seq[ShiftPair]
): seq[SymId] =
  ## The variables that the body uses and does not declare, other than the
  ## site and the `results`. `pairs` gets the views read through stencils,
  ## and `a` the lattices that the body asks for coordinates and nothing else.
  var
    locals = initHashSet[SymId]()
    asked: seq[SymId] = @[]
    c = firstChild(n)
  locals.incl a.sites[0].sym
  for sym in results: locals.incl sym
  # Every symbol that the body defines, at any depth
  while c.hasMore:
    if c.kind == SymbolDef: locals.incl c.symId
    inc c
  result = @[]
  f.collectUses(a, n, locals, result, asked, pairs)
  # A lattice that the body uses otherwise too is captured whole.
  for lattice in asked:
    if lattice notin result: a.coordinates.add lattice

proc beginVar(o: var NifBuilder; name: string) =
  o.openTree("var")
  o.addIdent name
  o.addEmptyNode3()

proc beginCall(o: var NifBuilder; name: string) =
  o.openTree("call")
  o.addIdent name

proc libraryCall(f: Lowering; o: var NifBuilder; name: string; n: NifCursor) =
  o.openTree("call")
  o.addSymUse name & ".0." & f.library, n.info

proc libraryChoice(
  f: Lowering;
  o: var NifBuilder;
  name: string;
  n: NifCursor
) =
  ## A call of the two overloads of name, for words and for sites
  o.openTree("call", n.info)
  o.openTree("cchoice")
  o.addSymUse name & ".0." & f.library, n.info
  o.addSymUse name & ".1." & f.library, n.info
  o.closeTree()

proc indexedView(f: Lowering; n: NifCursor; loop: SymId): SymId =
  result = default(SymId)
  if n.exprKind notin {CallX, InfixX, HcallX}: return
  var c = firstChild(n)
  if c.kind != Symbol or c.symId notin f.indices or c.symId.symBasename != "[]":
    return
  skip c
  if c.kind != Symbol or c.symId notin f.views: return
  let receiver = c
  skip c
  if c.kind == Symbol and c.symId == loop:
    skip c
    if not c.hasMore: result = receiver.symId

proc readAt(
  f: Lowering;
  a: Analysis;
  n: NifCursor;
  view: var SymId;
  at: var NifCursor
): bool =
  ## Whether n reads a view at a site of the body, or at one moved to a
  ## coarser lattice, as in view[n] and view[n -> coarse]
  result = false
  if not isCall(n): return
  var
    c = firstChild(n)
    origin = -1
    lattice = default(SymId)
  if c.kind != Symbol or c.symId notin f.indices or c.symId.symBasename != "[]":
    return
  skip c
  if c.kind != Symbol or c.symId notin f.views: return
  view = c.symId
  skip c
  if (c.kind == Symbol and a.site(c.symId) >= 0) or
      f.moved(a, c, origin, lattice):
    at = c
    skip c
    result = not c.hasMore

proc emitPackedProduct(
  f: Lowering;
  o: var NifBuilder;
  store: NifCursor;
  caps: seq[SymId];
  loop: SymId
): bool =
  # Recognize exactly dst[n] = x[n]*y[n] after overload resolution. Captures
  # and view/token preflight have already run through the normal outline.
  # The factors of a fused expression are x[n] inside what the templates
  # that read operands at a site left.
  var target = firstChild(store)
  if target.symId.symBasename != "[]=": return false
  skip target
  if target.kind != Symbol or target.symId notin f.views: return false
  var site = target
  skip site
  if site.kind != Symbol or site.symId != loop: return false

  var product = site
  skip product
  product = sole(product)
  if product.exprKind notin {CallX, InfixX, HcallX}: return false
  var arg = firstChild(product)
  if arg.kind != Symbol or arg.symId notin f.packedProducts: return false
  skip arg

  let lhs = f.indexedView(sole(arg), loop)
  skip arg
  let
    rhs = f.indexedView(sole(arg), loop)
    dstIndex = caps.find(target.symId)
    lhsIndex = caps.find(lhs)
    rhsIndex = caps.find(rhs)
  if dstIndex < 0 or lhsIndex < 0 or rhsIndex < 0: return false

  f.libraryCall(o, "storePackedProduct", store)
  o.addIdent "exValue" & $dstIndex
  o.addIdent "exSite"
  o.addIdent "exValue" & $lhsIndex
  o.addIdent "exValue" & $rhsIndex
  o.closeTree()
  true

proc contributes(f: Lowering; n: NifCursor): bool =
  ## Whether this is the return of a site
  if n.exprKind notin {CallX, HcallX}: return false
  let fn = firstChild(n)
  fn.kind == Symbol and fn.symId in f.contributions

proc reduction(f: Lowering; n: NifCursor): Reduction =
  result = Reduction()
  if n.kind != TagLit: return
  var c = firstChild(n)
  if f.contributes(n):
    skip c
    skip c # value
    result.how = c
    skip c
    result.lanes = c
    skip c
    result.share = selectorRoot(c)
    skip c
    result.sum = selectorRoot(c)
    result.found = true
    return
  while c.hasMore:
    result = f.reduction(c)
    if result.found: return
    skip c

proc addLoopShape(o: var NifBuilder) =
  ## In a kernel, the shape of the slots of the loop's lattice, which the
  ## domain that it captures holds
  o.openTree("dot")
  o.openTree("dot")
  o.openTree("deref")
  o.addIdent "exEnv"
  o.closeTree()
  o.addIdent "domain"
  o.closeTree()
  o.addIdent "shape"
  o.closeTree()

proc sitePart(
  f: Lowering;
  a: Analysis;
  n: NifCursor;
  site: var NifCursor;
  indices: var seq[NifCursor]
): bool =
  # Recognize view[x][i] and view[x][i, j], which are indices of the data of a
  # vector or a matrix, at a site of the body, moved or shifted.
  result = false
  if n.kind != TagLit or n.tagText != "arrat": return
  var
    data = firstChild(n)
    index = data
    pair = default(ShiftPair)
    at = NifCursor()
    selector = NifCursor()
    view = default(SymId)
  skip index
  indices = @[index]
  if data.kind == TagLit and data.tagText == "arrat":
    index = firstChild(data)
    data = index
    skip index
    indices = @[index, indices[0]]
  if data.exprKind != DotX: return
  site = firstChild(data)
  var field = site
  skip field
  if field.kind != Symbol or field.symId.symBasename != "data": return
  while site.kind == TagLit and site.tagText == "expr": site = firstChild(site)
  result = f.readAt(a, site, view, at) or f.shifted(a, site, pair, at, selector)

proc emitBody(
  f: Lowering;
  a: Analysis;
  o: var NifBuilder;
  n: NifCursor;
  caps: seq[SymId];
  pairs: seq[ShiftPair]
)

proc emitView(
  f: Lowering;
  a: Analysis;
  o: var NifBuilder;
  view: NifCursor;
  at: NifCursor;
  caps: seq[SymId];
  pairs: seq[ShiftPair]
) =
  ## A view in the kernel. One read at sites of a coarser lattice is a Read
  ## view.
  var
    origin = -1
    lattice = default(SymId)
  if f.moved(a, at, origin, lattice):
    f.libraryCall(o, "remixReading", view)
    f.emitBody(a, o, view, caps, pairs)
    o.closeTree()
  else: f.emitBody(a, o, view, caps, pairs)

proc emitBody(
  f: Lowering;
  a: Analysis;
  o: var NifBuilder;
  n: NifCursor;
  caps: seq[SymId];
  pairs: seq[ShiftPair]
) =
  ## Copy the body of a site loop into its kernel, where the site is `exSite`,
  ## the captures are `exValue` locals, the stencils `exStencil`, the maps
  ## `exMap`, the shapes of slots `exShape` and the coordinates of lattices
  ## `exCoord` locals.
  let
    loop = a.sites[0].sym
    query = a.coordinates.find(f.queried(n))
  var
    pair = default(ShiftPair)
    at = NifCursor()
    selector = NifCursor()
    site = NifCursor()
    indices: seq[NifCursor] = @[]
    origin = -1
    lattice = default(SymId)
    unpacking = false
    view = default(SymId)
  if n.stmtKind == TemplateS: discard
  elif f.contributes(n):
    let how = f.reduction(n).how
    var value = firstChild(n)
    skip value
    o.openTree("stmts", n.info)
    f.libraryCall(o, "joinSite", n)
    o.addSubtree how
    o.addIdent "exResult"
    f.emitBody(a, o, value, caps, pairs)
    o.closeTree()
    o.openTree("ret", n.info)
    o.addDotToken()
    o.closeTree()
    o.closeTree()
  elif f.sitePart(a, n, site, indices):
    # Load this component instead of the whole site.
    if f.readAt(a, site, view, at):
      f.libraryChoice(o, "sitePart", n)
      var receiver = firstChild(site)
      skip receiver
      f.emitView(a, o, receiver, at, caps, pairs)
      f.emitBody(a, o, at, caps, pairs)
    else:
      discard f.shifted(a, site, pair, at, selector)
      f.libraryChoice(o, "stencilPart", n)
      o.addIdent "exStencil" & $pairs.find(pair)
      f.emitBody(a, o, at, caps, pairs)
      f.emitBody(a, o, selector, caps, pairs)
    for index in indices: f.emitBody(a, o, index, caps, pairs)
    o.closeTree()
  elif f.shifted(a, n, pair, at, selector):
    f.libraryCall(o, "stencilRead", n)
    o.addIdent "exStencil" & $pairs.find(pair)
    f.emitBody(a, o, at, caps, pairs)
    f.emitBody(a, o, selector, caps, pairs)
    o.closeTree()
  elif f.moved(a, n, origin, lattice):
    f.libraryChoice(o, "remixMapSite", n)
    o.addIdent "exMap" & $a.mapIndex(a.sites[origin].lattice, lattice)
    var c = firstChild(unwrapped(n))
    skip c
    f.emitBody(a, o, c, caps, pairs)
    o.closeTree()
  elif f.innerLoop(a, n, origin, lattice, unpacking):
    # The sites of a block or of a word, from the map or the shape of slots
    let
      s = asForStmt(n)
      outer = a.sites[origin]
    var c = firstChild(s.iter)
    skip c
    if not unpacking: skip c
    o.openTree("for", n.info)
    if unpacking:
      f.libraryChoice(o, "remixUnpackOf", n)
      if outer.lattice == default(SymId): o.addLoopShape()
      else: o.addIdent "exShape" & $a.shapes.find(outer.lattice)
    else:
      f.libraryChoice(o, "remixBlockOf", n)
      o.addIdent "exMap" & $a.mapIndex(lattice, outer.lattice)
    f.emitBody(a, o, c, caps, pairs)
    o.closeTree()
    o.addSubtree s.vars
    f.emitBody(a, o, s.body, caps, pairs)
    o.closeTree()
  elif query >= 0:
    # Asked of the coordinates of the lattice, and resolved again for them
    var c = firstChild(n)
    o.openTree("call", n.info)
    o.addIdent c.symId.symBasename
    skip c
    skip c
    o.addIdent "exCoord" & $query
    while c.hasMore:
      f.emitBody(a, o, c, caps, pairs)
      skip c
    o.closeTree()
  elif n.kind == Symbol and n.symId == loop: o.addIdent "exSite"
  elif n.kind == Symbol and n.symId in caps:
    o.addIdent "exValue" & $caps.find(n.symId)
  elif n.kind == TagLit:
    if n.exprKind in {DotX, KvX} or n.otherKind == KvU:
      var c = n
      o.copyInto(c):
        if n.exprKind == DotX:
          f.emitBody(a, o, c, caps, pairs)
          skip c
          while c.hasMore: o.takeTree c
        else:
          o.takeTree c
          while c.hasMore:
            f.emitBody(a, o, c, caps, pairs)
            skip c
      return
    # Calls are resolved again after FieldView captures become KernelView PODs.
    # Only library indexing needs that change; ordinary math keeps its
    # identity.
    if n.exprKind in {CallX, InfixX, HcallX}:
      var fn = firstChild(n)
      if fn.kind == Symbol and fn.symId in f.indices:
        if f.emitPackedProduct(o, n, caps, loop): return
        o.openTree("call", n.info)
        if fn.symId.symBasename == "loaded":
          o.openTree("cchoice")
          o.addSymUse "loaded.0." & f.library, n.info
          o.addSymUse "loaded.1." & f.library, n.info
          o.closeTree()
        elif fn.symId.symBasename == "partAt":
          o.addSymUse "partAt.0." & f.library, n.info
        else: o.addIdent fn.symId.symBasename
        skip fn
        if fn.hasMore and fn.kind == Symbol and fn.symId in f.views:
          let receiver = fn
          skip fn
          f.emitView(a, o, receiver, fn, caps, pairs)
        while fn.hasMore:
          f.emitBody(a, o, fn, caps, pairs)
          skip fn
        o.closeTree()
        return
    var c = n
    o.copyInto(c):
      while c.hasMore:
        f.emitBody(a, o, c, caps, pairs)
        skip c
  else: o.addSubtree n

proc emitOrder(f: Lowering; o: var NifBuilder; n: NifCursor; caps: seq[SymId]) =
  # Packed storage order needs every captured view to be packed.
  var views: seq[SymId] = @[]
  for sym in caps:
    if sym in f.views: views.add sym
  if views.len == 0: return

  f.libraryCall(o, "visitPacked", n)
  o.addIdent "exDomain"
  for i, sym in views:
    if i + 1 < views.len:
      o.openTree("infix")
      o.addIdent "and"
    f.libraryCall(o, "packedView", n)
    o.addSymUse sym, n.info
    o.closeTree()
  for i in 1..<views.len: o.closeTree()
  o.closeTree()

proc addLattice(o: var NifBuilder; lattice: SymId; n: NifCursor) =
  ## A lattice of the loop: its own, or a variable
  if lattice == default(SymId):
    o.openTree("dot")
    o.addIdent "exDomain"
    o.addIdent "lattice"
    o.closeTree()
  else: o.addSymUse lattice, n.info

proc addDomain(
  f: Lowering;
  o: var NifBuilder;
  lattice: SymId;
  lanes: bool;
  n: NifCursor
) =
  ## The loop's domain, on another lattice, or with the sites of words
  if lattice == default(SymId) and not lanes:
    o.addIdent "exDomain"
    return
  f.libraryCall(o, if lanes: "remixLaneDomain" else: "remixDomainOf", n)
  o.addIdent "exDomain"
  o.addLattice(lattice, n)
  o.closeTree()

proc bindPair(
  f: Lowering;
  o: var NifBuilder;
  n: NifCursor;
  pair: ShiftPair;
  context: SymId
) =
  f.libraryCall(o, "bindStencil", n)
  o.addSymUse pair.field, n.info
  o.addSymUse pair.stencil, n.info
  o.addSymUse context, n.info
  f.addDomain(o, pair.lattice, pair.lanes, n)
  o.addIdent "exPlan"
  o.closeTree()

proc addReduction(o: var NifBuilder; r: Reduction; n: NifCursor) =
  o.addSubtree r.how
  o.addSubtree r.lanes
  o.addSymUse r.share, n.info
  o.addSymUse r.sum, n.info

proc addResult(o: var NifBuilder; r: Reduction; name: string; n: NifCursor) =
  ## A parameter for where some sites have left what they return together
  o.openTree("param")
  o.addIdent name
  o.addEmptyNode2()
  o.openTree("ptr")
  o.beginCall "typeof"
  o.addSymUse r.share, n.info
  o.closeTree()
  o.closeTree()
  o.addDotToken()
  o.closeTree()

proc emitJoin(
  f: Lowering;
  o: var NifBuilder;
  n: NifCursor;
  r: Reduction;
  key: string
) =
  ## The procedure that joins two results, which a device also needs
  o.openTree("proc")
  o.addIdent "exJoin"
  o.addEmptyNode3()
  o.openTree("params")
  for name in ["exLeft", "exRight"]: o.addResult(r, name, n)
  o.closeTree()
  o.addDotToken()
  o.openTree("pragmas")
  o.openTree("exportc")
  o.addStrLit key
  o.closeTree()
  o.addIdent "cdecl"
  o.closeTree()
  o.addDotToken()
  o.openTree("stmts")
  f.libraryCall(o, "joinShares", n)
  o.addSubtree r.how
  o.addIdent "exLeft"
  o.addIdent "exRight"
  o.closeTree()
  o.closeTree()
  o.closeTree()

proc emitLocals(o: var NifBuilder; local, field: string; count: int) =
  ## Locals of the kernel for captures of the environment
  for i in 0..<count:
    o.openTree("let")
    o.addIdent local & $i
    o.addEmptyNode3()
    o.openTree("dot")
    o.openTree("deref")
    o.addIdent "exEnv"
    o.closeTree()
    o.addIdent field & $i
    o.closeTree()
    o.closeTree()

proc modelValue(
  f: Lowering;
  o: var NifBuilder;
  n: NifCursor;
  caps: seq[SymId]
) =
  ## Build a host expression from the types of operands. A dynamic call,
  ## projection or local binding needs its own rule. Never re-evaluate it.
  let value = sole(n)
  if value.kind == FloatLit:
    f.libraryCall(o, "scalarCost", n)
  elif value.kind == Symbol and value.symId in caps:
    f.libraryCall(o, "modeledOperand", n)
    o.addSymUse value.symId, n.info
  elif isCall(value) and firstChild(value).kind == Symbol:
    var arg = firstChild(value)
    let
      name = arg.symId.symBasename
      packed = arg.symId in f.packedProducts
      access = arg.symId in f.indices
    skip arg
    if access and name == "[]" and arg.kind == Symbol and arg.symId in f.views:
      f.libraryCall(o, "modeledOperand", n)
      o.addSymUse arg.symId, n.info
    elif access and name in ["value", "loaded"] and arg.hasMore:
      f.modelValue(o, arg, caps)
      return
    elif (packed or name in ["+", "-", "*"]) and arg.hasMore:
      let left = arg
      skip arg
      if arg.hasMore:
        let op = if packed or name == "*": "productCost" else: "sumCost"
        f.libraryCall(o, op, n)
        f.modelValue(o, left, caps)
        f.modelValue(o, arg, caps)
      else:
        f.modelValue(o, left, caps)
        return
    else: f.libraryCall(o, "unknownCost", n)
  else: f.libraryCall(o, "unknownCost", n)
  o.closeTree()

proc modelLoop(
  f: Lowering;
  o: var NifBuilder;
  n: NifCursor;
  caps: seq[SymId]
) =
  ## Count simple whole-site assignments once, before any split into
  ## interior and boundary work. Flag other kernels for explicit modeling.
  f.libraryCall(o, "accountSiteLoop", n)
  o.addIdent "exDomain"
  var body = n
  while body.stmtKind == StmtsS:
    var c = firstChild(body)
    if not c.hasMore: break
    let first = c
    skip c
    if c.hasMore: break
    body = first
  if isCall(body) and firstChild(body).kind == Symbol and
      firstChild(body).symId in f.indices and
      firstChild(body).symId.symBasename == "[]=":
    var arg = firstChild(body)
    skip arg
    if arg.kind == Symbol and arg.symId in f.views:
      skip arg
      skip arg
      f.modelValue(o, arg, caps)
      o.closeTree()
      return
  f.libraryCall(o, "unknownCost", n)
  o.closeTree()
  o.closeTree()

proc lower(
  f: var Lowering;
  o: var NifBuilder;
  n: NifCursor;
  context: SymId;
  accelerator: bool
): bool =
  ## Whether `n` is a site loop. If it is, emit its kernel and the launch of
  ## it, or an error if it is not valid.
  var
    args: seq[NifCursor] = @[]
    pairs: seq[ShiftPair] = @[]
  if n.stmtKind != ForS: return false
  let s = asForStmt(n)
  if s.iter.exprKind != CallX: return false
  let call = asCall(s.iter)
  if call.fn.kind != Symbol or
      not (f.owned(call.fn.symId, "sites") or call.fn.symId in f.iterators):
    return false

  for a in args(call): args.add a
  if args.len != 1: return false
  if context == default(SymId):
    o.addTree errorTree(
      "site loop requires a lexical execution context",
      n.info
    )
    return true

  let loop = asLocal(firstChild(s.vars)).name.symId
  var a = Analysis(sites: @[Site(sym: loop, lattice: default(SymId))])
  f.gatherSites(a, s.body)
  let reduction = f.reduction(s.body)
  if a.problem.len > 0 or not f.validSites(a, s.body):
    o.addTree errorTree(
      if a.problem.len > 0: a.problem
      else: "parallel views require direct indexing by the current site",
      n.info
    )
    return true
  let caps = f.captures(a, s.body, [reduction.share, reduction.sum], pairs)

  inc f.serial
  let
    prefix = if accelerator: "remix_device_" else: "remix_host_"
    name = f.moduleKey & "_" & $f.serial
    key = prefix & (if reduction.found: "reduce_" else: "") & name
  var orderCaps = caps

  # The domain, in packed order if every view is packed, and its size
  o.openTree("block", n.info)
  o.addDotToken()
  o.openTree("stmts")
  o.beginVar "exDomain"
  o.addSubtree args[0]
  o.closeTree()
  for pair in pairs:
    if pair.field notin orderCaps: orderCaps.add pair.field
  f.emitOrder(o, n, orderCaps)
  o.beginVar "exCount"
  f.libraryCall(o, "domainSize", n)
  o.addIdent "exDomain"
  o.closeTree()
  o.closeTree()

  f.modelLoop(o, s.body, caps)

  # The maps between lattices, and the shapes of the slots of words. Making
  # a map checks that its lattices are of a family.
  for i, m in a.maps:
    o.beginVar "exMap" & $i
    f.libraryCall(o, "remixMapOf", n)
    o.addLattice(m.source, n)
    o.addLattice(m.target, n)
    o.closeTree()
    o.closeTree()
  for i, lattice in a.shapes:
    o.beginVar "exShape" & $i
    f.libraryCall(o, "remixShapeOn", n)
    o.addSymUse lattice, n.info
    o.closeTree()
    o.closeTree()

  # Sites that need halos still in flight go last. Halos read at the sites
  # of inner loops are waited for.
  if pairs.len > 0:
    o.beginVar "exPlan"
    f.libraryCall(o, "newStencilSchedule", n)
    o.closeTree()
    o.closeTree()
    for pair in pairs:
      case pair.mode
      of AtLoop:
        f.libraryCall(o, "needHalo", n)
        o.addIdent "exPlan"
      of Moved:
        f.libraryCall(o, "needMappedHalo", n)
        o.addIdent "exPlan"
      else: f.libraryCall(o, "awaitHalo", n)
      o.addSymUse pair.field, n.info
      o.addSymUse pair.stencil, n.info
      o.addSymUse context, n.info
      if pair.mode != Inner: o.addIdent "exDomain"
      if pair.mode == Moved:
        o.addIdent "exMap" & $a.mapIndex(default(SymId), pair.lattice)
      o.closeTree()
    f.libraryCall(o, "schedule", n)
    o.addIdent "exPlan"
    o.addSymUse context, n.info
    o.addIdent "exDomain"
    o.addIdent "exCount"
    o.closeTree()

  # What the kernel captures
  f.libraryCall(o, "beginCapture", n)
  o.addSymUse context, n.info
  o.closeTree()

  o.beginVar "exCaptures"
  o.openTree("tup")
  o.openTree("kv")
  o.addIdent "domain"
  f.libraryCall(o, "capturedDomain", n)
  o.addIdent "exDomain"
  o.closeTree()
  o.closeTree()

  if pairs.len > 0:
    o.openTree("kv")
    o.addIdent "order"
    f.libraryCall(o, "interiorOrder", n)
    o.addIdent "exPlan"
    o.closeTree()
    o.closeTree()

  for i, sym in caps:
    o.openTree("kv")
    o.addIdent "c" & $i
    o.openTree("call")
    o.openTree("cchoice")
    o.addSymUse "captureAt.0." & f.library, n.info
    o.addSymUse "captureAt.1." & f.library, n.info
    o.closeTree()
    o.addSymUse sym, n.info
    o.addSymUse context, n.info
    var lattice = default(SymId)
    for v in a.views:
      if v.view == sym: lattice = v.lattice
    f.addDomain(o, lattice, false, n)
    o.closeTree()
    o.closeTree()
  for i, pair in pairs:
    o.openTree("kv")
    o.addIdent "s" & $i
    f.bindPair(o, n, pair, context)
    o.closeTree()
  for i in 0..<a.maps.len:
    o.openTree("kv")
    o.addIdent "m" & $i
    o.addIdent "exMap" & $i
    o.closeTree()
  for i in 0..<a.shapes.len:
    o.openTree("kv")
    o.addIdent "u" & $i
    o.addIdent "exShape" & $i
    o.closeTree()
  for i, lattice in a.coordinates:
    o.openTree("kv")
    o.addIdent "k" & $i
    f.libraryCall(o, "capturedCoordinates", n)
    o.addSymUse lattice, n.info
    o.closeTree()
    o.closeTree()
  o.closeTree()
  o.closeTree()

  # Typed exported root. The backend derives its capture type from this
  # signature.
  o.openTree("proc")
  o.addIdent "exBody"
  o.addEmptyNode3()
  o.openTree("params")
  o.openTree("param")
  o.addIdent "exEnv"
  o.addEmptyNode2()
  o.openTree("ptr")
  o.beginCall "typeof"
  o.addIdent "exCaptures"
  o.closeTree()
  o.closeTree()
  o.addDotToken()
  o.closeTree()
  o.openTree("param")
  o.addIdent "exIndex"
  o.addEmptyNode2()
  o.addIdent "int"
  o.addDotToken()
  o.closeTree()
  if reduction.found: o.addResult(reduction, "exResult", n)
  o.closeTree()
  o.addDotToken()

  o.openTree("pragmas")
  o.openTree("exportc")
  o.addStrLit key
  o.closeTree()
  o.addIdent "cdecl"
  o.closeTree()
  o.addDotToken()

  # The site, then each capture, stencil, map, shape and the coordinates of
  # lattices as locals of the kernel
  o.openTree("stmts")
  o.openTree("let")
  o.addIdent "exSite"
  o.addEmptyNode3()
  if f.storageIndexOnly(a, s.body): f.libraryCall(o, "domainStorageSite", n)
  else: f.libraryCall(o, "domainSite", n)
  o.openTree("dot")
  o.openTree("deref")
  o.addIdent "exEnv"
  o.closeTree()
  o.addIdent "domain"
  o.closeTree()
  if pairs.len > 0:
    f.libraryCall(o, "stencilIndex", n)
    o.openTree("dot")
    o.openTree("deref")
    o.addIdent "exEnv"
    o.closeTree()
    o.addIdent "order"
    o.closeTree()
    o.addIdent "exIndex"
    o.closeTree()
  else: o.addIdent "exIndex"
  o.closeTree()
  o.closeTree()

  for i, sym in caps:
    o.openTree(if sym in f.views: "var" else: "let")
    o.addIdent "exValue" & $i
    o.addEmptyNode3()
    if sym in f.views: f.libraryCall(o, "viewIn", n)
    o.openTree("dot")
    o.openTree("deref")
    o.addIdent "exEnv"
    o.closeTree()
    o.addIdent "c" & $i
    o.closeTree()
    if sym in f.views:
      o.openTree("dot")
      o.openTree("deref")
      o.addIdent "exEnv"
      o.closeTree()
      o.addIdent "domain"
      o.closeTree()
      o.closeTree()
    o.closeTree()

  o.emitLocals("exStencil", "s", pairs.len)
  o.emitLocals("exMap", "m", a.maps.len)
  o.emitLocals("exShape", "u", a.shapes.len)
  o.emitLocals("exCoord", "k", a.coordinates.len)

  f.emitBody(a, o, s.body, caps, pairs)
  o.closeTree()
  o.closeTree()

  if reduction.found: f.emitJoin(o, n, reduction, prefix & "join_" & name)

  # Launch it. With stencils, they are bound again for the sites that waited
  # for halos.
  if pairs.len == 0 and not reduction.found:
    f.libraryCall(o, "launch", n)
    o.addSymUse context, n.info
    o.addStrLit key
    o.beginCall "addr"
    o.addIdent "exCaptures"
    o.closeTree()
    o.addIdent "exCount"
    o.addIdent "exBody"
  elif pairs.len == 0:
    f.libraryCall(o, "launchLoop", n)
    o.addSymUse context, n.info
    o.addStrLit key
    o.addIdent "exCaptures"
    o.addIdent "exCount"
    o.addIdent "exBody"
    o.addReduction(reduction, n)
  else:
    f.libraryCall(
      o, if reduction.found: "launchStencilLoop" else: "launchStencil", n
    )
    o.addSymUse context, n.info
    o.addStrLit key
    o.addIdent "exCaptures"
    o.addIdent "exCount"
    o.addIdent "exPlan"
    o.addIdent "exBody"
    o.openTree("stmts")
    for i, pair in pairs:
      o.openTree("asgn")
      o.openTree("dot")
      o.addIdent "exCaptures"
      o.addIdent "s" & $i
      o.closeTree()
      f.bindPair(o, n, pair, context)
      o.closeTree()
    o.closeTree()
    if reduction.found: o.addReduction(reduction, n)
  o.closeTree()
  o.closeTree()
  o.closeTree()
  result = true

proc transform(
  f: var Lowering;
  o: var NifBuilder;
  n: NifCursor;
  context: SymId;
  parallel: bool = false;
  accelerator: bool = false
) =
  ## Copy `n`, outlining the site loops in parallel regions. Locals of the
  ## library's Context, AcceleratorRegion and ParallelRegion types set the
  ## context and the region for the statements after them.
  if parallel and n.stmtKind == ForS:
    if f.lower(o, n, context, accelerator): return
    o.addTree errorTree(
      "parallel iterator is not a recognized execution domain",
      n.info
    )
    return
  if n.stmtKind in {ProcS, FuncS, IteratorS, TemplateS} and
      isGeneric(asRoutine(n)):
    o.addSubtree n
  elif n.kind == TagLit:
    var
      ctx = context
      par = parallel
      device = accelerator
      c = n
    if n.stmtKind in {ProcS, FuncS}:
      ctx = default(SymId)
      par = false
    o.copyInto(c):
      while c.hasMore:
        if c.stmtKind in {LetS, VarS}:
          let d = asLocal(c)
          if d.typ.kind == Symbol:
            if f.owned(d.typ.symId, "Context"):
              ctx = d.name.symId
              device = false
            if f.owned(d.typ.symId, "AcceleratorRegion"): device = true
            if f.owned(d.typ.symId, "ParallelRegion"): par = true
        f.transform(o, c, ctx, par, device)
        skip c
  else: o.addSubtree n

proc main() =
  let input = loadPluginInput()
  var c = callArgs(input)
  let library = c.symText.split('.')[^1]
  skip c
  let geometry = c.symText.split('.')[^1]
  skip c
  let coordinates = c.symText.split('.')[^1]
  skip c
  # A generic view still carries a type application. Wait for the concrete
  # view before naming the kernel or different sizes get the same export.
  var scan = c
  scan.linearScan:
    if scan.stmtKind in {LetS, VarS}:
      let t = asLocal(scan).typ
      if t.typeKind == AtT and firstChild(t).kind == Symbol and
          firstChild(t).symId.symBasename in ["FieldView", "ProjectedView"]:
        saveTree deferExpansion()
        return
  let
    pos = input.info.lineCol
    key = input.info.filePath & ":" & $pos.line & ":" & $pos.col & renderNode(c)
  var
    lowering = Lowering(
      library: library,
      geometry: geometry,
      coordinates: coordinates,
      moduleKey: ($hash(key)).replace('-', 'm')
    )
    output = createTree()

  lowering.collect c
  lowering.transform(output, c, default(SymId))
  saveTree output

main()
