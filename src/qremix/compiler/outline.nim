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
## The loops follow accelerator_for and thread_for in Grid
## (https://github.com/paboyle/Grid). See ATTRIBUTION.md.

import plugins

import std/sets
import std/strutils
import std/hashes

type Lowering = object
  arrows: HashSet[SymId]
  variables, views, indices: HashSet[SymId]
  viewTypes, iterators, packedProducts, contributions: HashSet[SymId]
  library, moduleKey: string
  serial: int

proc owned(f: Lowering; sym: SymId; name: string): bool =
  sym.symBasename == name and symText(sym).endsWith("." & f.library)

proc collect(f: var Lowering; n: NifCursor) =
  var c = n
  c.linearScan:
    if c.stmtKind == TypeS:
      let d = asTypeDecl(c)
      if d.typevars.typeKind == AtT:
        let head = firstChild(d.typevars)
        if head.kind == Symbol and f.owned(head.symId, "FieldView"):
          f.viewTypes.incl d.name.symId
    elif c.stmtKind in {ProcS, FuncS, IteratorS, ConverterS}:
      let r = asRoutine(c)
      if r.pragmas.kind == TagLit:
        var flag = firstChild(r.pragmas)
        while flag.hasMore:
          if flag.kind == TagLit and flag.tagText == "semantics":
            let value = firstChild(flag)
            if value.kind == StrLit and
                value.stringValue == "remix.packedMatrixProduct":
              f.packedProducts.incl r.name.symId
          skip flag
      if r.typevars.typeKind == AtT:
        let head = firstChild(r.typevars)
        if head.kind == Symbol and
            (f.owned(head.symId, "[]") or f.owned(head.symId, "[]=") or
             f.owned(head.symId, "value") or f.owned(head.symId, "loaded")):
          f.indices.incl r.name.symId
        if head.kind == Symbol and f.owned(head.symId, "->"):
          f.arrows.incl r.name.symId
        if head.kind == Symbol and f.owned(head.symId, "siteIndices"):
          f.iterators.incl r.name.symId
        if head.kind == Symbol and f.owned(head.symId, "contribute"):
          f.contributions.incl r.name.symId

  c = n
  c.linearScan:
    if c.stmtKind in {LetS, VarS, GletS, GvarS, ResultS, CursorS} or
        c.otherKind == ParamU:
      let d = asLocal(c)
      if d.name.kind == SymbolDef:
        f.variables.incl d.name.symId
        if d.typ.kind == Symbol and d.typ.symId in f.viewTypes:
          f.views.incl d.name.symId

type ShiftPair = tuple[field, stencil: SymId]

proc selectorRoot(n: NifCursor): SymId =
  result = default(SymId)
  # s.east, s.family[i,j], and s[k] all have one explicit view receiver.
  if n.kind == Symbol: return n.symId
  if n.exprKind == DotX or (n.kind == TagLit and n.tagText == "expr"):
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

proc shifted(
  f: Lowering;
  n: NifCursor;
  loop: SymId;
  pair: var ShiftPair;
  selector: var NifCursor
): bool =
  result = false
  if n.exprKind notin {CallX, HcallX, InfixX}: return
  var c = firstChild(n)
  if c.kind != Symbol or c.symId notin f.indices or
      c.symId.symBasename != "[]": return
  skip c
  if c.kind != Symbol or c.symId notin f.views: return
  let field = c.symId
  skip c
  if c.exprKind notin {CallX, HcallX, InfixX}: return
  var arrow = firstChild(c)
  if arrow.kind != Symbol or arrow.symId notin f.arrows: return
  skip arrow
  if arrow.kind != Symbol or arrow.symId != loop: return
  skip arrow
  let root = selectorRoot(arrow)
  if root notin f.variables: return
  pair = (field, root)
  selector = arrow
  result = true

proc validSites(f: Lowering; n: NifCursor; loop: SymId): bool =
  # A whole view may only occur as the receiver of library indexing at this
  # exact site. Helpers consume site values, never unchecked whole-field
  # handles. Uses of a template declared in the body are already expanded.
  if n.stmtKind == TemplateS: return true
  var pair = default(ShiftPair)
  var selector = NifCursor()
  if f.shifted(n, loop, pair, selector): return f.validSites(selector, loop)
  if n.kind == Symbol: return n.symId notin f.views
  if n.kind != TagLit: return true
  if n.exprKind in {CallX, InfixX, HcallX}:
    let fn = firstChild(n)
    if fn.kind == Symbol and fn.symId in f.indices:
      var a = firstChild(n)
      skip a
      if a.kind == Symbol and a.symId in f.views:
        skip a
        if a.kind != Symbol or a.symId != loop: return false
        skip a
        while a.hasMore:
          if not f.validSites(a, loop): return false
          skip a
        return true
  var c = firstChild(n)
  if n.exprKind == DotX: return f.validSites(c, loop)
  if n.exprKind == KvX or n.otherKind == KvU: skip c
  while c.hasMore:
    if not f.validSites(c, loop): return false
    skip c
  true

proc storageIndexOnly(f: Lowering; n: NifCursor; loop: SymId): bool =
  # Packed GPU lanes only need their word and lane for field indexing. Keep
  # the full token when user code reads it or passes it to another routine.
  if n.stmtKind == TemplateS: return true
  if n.kind == Symbol: return n.symId != loop
  if n.kind != TagLit: return true
  var c = firstChild(n)
  if n.exprKind in {CallX, HcallX, InfixX} and c.kind == Symbol and
      c.symId in f.indices:
    var arg = c
    skip arg
    if arg.kind == Symbol and arg.symId in f.views:
      skip arg
      if arg.kind == Symbol and arg.symId == loop:
        skip arg
        c = arg
      else:
        var pair = default(ShiftPair)
        var selector = NifCursor()
        if f.shifted(n, loop, pair, selector):
          return f.storageIndexOnly(selector, loop)
  while c.hasMore:
    if not f.storageIndexOnly(c, loop): return false
    skip c
  true

proc collectUses(
  f: Lowering;
  n: NifCursor;
  locals: HashSet[SymId];
  caps: var seq[SymId];
  loop: SymId;
  pairs: var seq[ShiftPair]
) =
  if n.stmtKind == TemplateS: return
  var pair = default(ShiftPair)
  var selector = NifCursor()
  if f.shifted(n, loop, pair, selector):
    if pair notin pairs: pairs.add pair
    f.collectUses(selector, locals, caps, loop, pairs)
  elif n.kind == Symbol:
    if n.symId in f.variables and n.symId notin locals and n.symId notin caps:
      caps.add n.symId
  elif n.kind == TagLit:
    var c = firstChild(n)
    if n.exprKind == DotX:
      # Field names share the local symbol namespace.
      f.collectUses(c, locals, caps, loop, pairs)
      return
    if n.exprKind == KvX or n.otherKind == KvU: skip c
    while c.hasMore:
      f.collectUses(c, locals, caps, loop, pairs)
      skip c

proc captures(
  f: Lowering;
  n: NifCursor;
  loop: SymId;
  results: array[2, SymId];
  pairs: var seq[ShiftPair]
): seq[SymId] =
  var locals = initHashSet[SymId]()
  locals.incl loop
  for sym in results: locals.incl sym
  var c = firstChild(n)
  while c.hasMore:
    if c.kind == SymbolDef: locals.incl c.symId
    inc c
  result = @[]
  f.collectUses(n, locals, result, loop, pairs)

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

proc emitPackedProduct(
  f: Lowering;
  o: var NifBuilder;
  store: NifCursor;
  caps: seq[SymId];
  loop: SymId
): bool =
  # Recognize exactly dst[n] = x[n]*y[n] after overload resolution. Captures
  # and view/token preflight have already run through the normal outline.
  var target = firstChild(store)
  if target.symId.symBasename != "[]=": return false
  skip target
  if target.kind != Symbol or target.symId notin f.views: return false
  var site = target
  skip site
  if site.kind != Symbol or site.symId != loop: return false

  var product = site
  skip product
  if product.exprKind notin {CallX, InfixX, HcallX}: return false
  var arg = firstChild(product)
  if arg.kind != Symbol or arg.symId notin f.packedProducts: return false
  skip arg

  let lhs = f.indexedView(arg, loop)
  skip arg
  let
    rhs = f.indexedView(arg, loop)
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

proc sitePart(
  f: Lowering;
  n: NifCursor;
  loop: SymId;
  site: var NifCursor;
  indices: var seq[NifCursor]
): bool =
  # Recognize view[n][i] and view[n][i, j], which are indices of the data of a
  # vector or a matrix.
  result = false
  if n.kind != TagLit or n.tagText != "arrat": return
  var
    data = firstChild(n)
    index = data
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
  while site.kind == TagLit and site.tagText == "expr":
    site = firstChild(site)
  var pair = default(ShiftPair)
  var selector = NifCursor()
  result = f.indexedView(site, loop) != default(SymId) or
    f.shifted(site, loop, pair, selector)

type Reduction = object
  ## What a loop does with the values that its sites return, as the first of
  ## them says. Each has the type of the variable `share`.
  found: bool
  how, lanes: NifCursor
  share, sum: SymId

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

proc emitBody(
  f: Lowering;
  o: var NifBuilder;
  n: NifCursor;
  caps: seq[SymId];
  loop: SymId;
  pairs: seq[ShiftPair]
) =
  var pair = default(ShiftPair)
  var selector = NifCursor()
  var site = NifCursor()
  var indices: seq[NifCursor] = @[]
  if n.stmtKind == TemplateS: discard
  elif f.contributes(n):
    let how = f.reduction(n).how
    var value = firstChild(n)
    skip value
    o.openTree("stmts", n.info)
    f.libraryCall(o, "joinSite", n)
    o.addSubtree how
    o.addIdent "exResult"
    f.emitBody(o, value, caps, loop, pairs)
    o.closeTree()
    o.openTree("ret", n.info)
    o.addDotToken()
    o.closeTree()
    o.closeTree()
  elif f.sitePart(n, loop, site, indices):
    # Load this component instead of the whole site.
    let
      local = f.indexedView(site, loop)
      name = if local != default(SymId): "sitePart" else: "stencilPart"
    o.openTree("call", n.info)
    o.openTree("cchoice")
    o.addSymUse name & ".0." & f.library, n.info
    o.addSymUse name & ".1." & f.library, n.info
    o.closeTree()
    if local != default(SymId):
      o.addIdent "exValue" & $caps.find(local)
      o.addIdent "exSite"
    else:
      discard f.shifted(site, loop, pair, selector)
      o.addIdent "exStencil" & $pairs.find(pair)
      o.addIdent "exSite"
      f.emitBody(o, selector, caps, loop, pairs)
    for index in indices: f.emitBody(o, index, caps, loop, pairs)
    o.closeTree()
  elif f.shifted(n, loop, pair, selector):
    f.libraryCall(o, "stencilRead", n)
    o.addIdent "exStencil" & $pairs.find(pair)
    o.addIdent "exSite"
    f.emitBody(o, selector, caps, loop, pairs)
    o.closeTree()
  elif n.kind == Symbol and n.symId == loop:
    o.addIdent "exSite"
  elif n.kind == Symbol and n.symId in caps:
    o.addIdent "exValue" & $caps.find(n.symId)
  elif n.kind == TagLit:
    if n.exprKind in {DotX, KvX} or n.otherKind == KvU:
      var c = n
      o.copyInto(c):
        if n.exprKind == DotX:
          f.emitBody(o, c, caps, loop, pairs)
          skip c
          while c.hasMore: o.takeTree c
        else:
          o.takeTree c
          while c.hasMore:
            f.emitBody(o, c, caps, loop, pairs)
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
        else: o.addIdent fn.symId.symBasename
        skip fn
        while fn.hasMore:
          f.emitBody(o, fn, caps, loop, pairs)
          skip fn
        o.closeTree()
        return
    var c = n
    o.copyInto(c):
      while c.hasMore:
        f.emitBody(o, c, caps, loop, pairs)
        skip c
  else: o.addSubtree n

proc emitOrder(
  f: Lowering;
  o: var NifBuilder;
  n: NifCursor;
  caps: seq[SymId]
) =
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

proc bindPair(f: Lowering; o: var NifBuilder; n: NifCursor; pair: ShiftPair;
              context: SymId) =
  f.libraryCall(o, "bindStencil", n)
  o.addSymUse pair.field, n.info
  o.addSymUse pair.stencil, n.info
  o.addSymUse context, n.info
  o.addIdent "exDomain"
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

proc lower(
  f: var Lowering;
  o: var NifBuilder;
  n: NifCursor;
  context: SymId;
  accelerator: bool
): bool =
  if n.stmtKind != ForS: return false
  let s = asForStmt(n)
  if s.iter.exprKind != CallX: return false
  let call = asCall(s.iter)
  if call.fn.kind != Symbol or
      not (f.owned(call.fn.symId, "sites") or call.fn.symId in f.iterators):
    return false

  var args: seq[NifCursor] = @[]
  for a in args(call): args.add a
  if args.len != 1: return false
  if context == default(SymId):
    o.addTree errorTree(
      "site loop requires a lexical execution context",
      n.info
    )
    return true

  var pairs: seq[ShiftPair] = @[]
  let
    loop = asLocal(firstChild(s.vars)).name.symId
    reduction = f.reduction(s.body)
    caps = f.captures(s.body, loop, [reduction.share, reduction.sum], pairs)
  if not f.validSites(s.body, loop):
    o.addTree errorTree(
      "parallel views require direct indexing by the current site",
      n.info
    )
    return true

  inc f.serial
  let
    prefix = if accelerator: "remix_device_" else: "remix_host_"
    name = f.moduleKey & "_" & $f.serial
    key = prefix & (if reduction.found: "reduce_" else: "") & name

  o.openTree("block", n.info)
  o.addDotToken()
  o.openTree("stmts")
  o.beginVar "exDomain"
  o.addSubtree args[0]
  o.closeTree()
  var orderCaps = caps
  for pair in pairs:
    if pair.field notin orderCaps: orderCaps.add pair.field
  f.emitOrder(o, n, orderCaps)
  o.beginVar "exCount"
  f.libraryCall(o, "domainSize", n)
  o.addIdent "exDomain"
  o.closeTree()
  o.closeTree()

  if pairs.len > 0:
    o.beginVar "exPlan"
    f.libraryCall(o, "newStencilSchedule", n)
    o.closeTree()
    o.closeTree()
    for pair in pairs:
      f.libraryCall(o, "needHalo", n)
      o.addIdent "exPlan"
      o.addSymUse pair.field, n.info
      o.addSymUse pair.stencil, n.info
      o.addSymUse context, n.info
      o.addIdent "exDomain"
      o.closeTree()
    f.libraryCall(o, "schedule", n)
    o.addIdent "exPlan"
    o.addSymUse context, n.info
    o.addIdent "exDomain"
    o.addIdent "exCount"
    o.closeTree()

  f.libraryCall(o, "beginCapture", n)
  o.addSymUse context, n.info
  o.closeTree()

  o.beginVar "exCaptures"
  o.openTree("tup")
  o.openTree("kv")
  o.addIdent "domain"
  o.addIdent "exDomain"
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
    o.addIdent "exDomain"
    o.closeTree()
    o.closeTree()
  for i, pair in pairs:
    o.openTree("kv")
    o.addIdent "s" & $i
    f.bindPair(o, n, pair, context)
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

  o.openTree("stmts")
  o.openTree("let")
  o.addIdent "exSite"
  o.addEmptyNode3()
  if f.storageIndexOnly(s.body, loop):
    f.libraryCall(o, "domainStorageSite", n)
  else:
    f.libraryCall(o, "domainSite", n)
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

  for i in 0..<pairs.len:
    o.openTree("let")
    o.addIdent "exStencil" & $i
    o.addEmptyNode3()
    o.openTree("dot")
    o.openTree("deref")
    o.addIdent "exEnv"
    o.closeTree()
    o.addIdent "s" & $i
    o.closeTree()
    o.closeTree()

  f.emitBody(o, s.body, caps, loop, pairs)
  o.closeTree()
  o.closeTree()

  if reduction.found: f.emitJoin(o, n, reduction, prefix & "join_" & name)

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
    if n.stmtKind in {ProcS, FuncS}:
      ctx = default(SymId)
      par = false
    var c = n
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
  var lowering = Lowering(
    moduleKey: ($hash(input.info.filePath)).replace('-', 'm')
  )

  let defs = loadTypeDefinitions()
  var c = firstChild(defs)
  while c.hasMore:
    if c.kind == Symbol and c.symId.symBasename == "Context":
      lowering.library = symText(c.symId).split('.')[^1]
    skip c

  lowering.collect input
  var output = createTree()
  lowering.transform(output, input, default(SymId))
  saveTree output

main()
