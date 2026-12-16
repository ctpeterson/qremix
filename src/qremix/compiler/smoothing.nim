#[
file: src/qremix/compiler/smoothing.nim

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

## The compiler of smooth procedures, which carry the pragma `smooth`. Such a
## procedure may promise derivatives by setting two variables of its own:
##
##   proc action(u: Gauge; beta {.fixed.}: float64): float64 {.smooth.} =
##     result = ...                        # the point
##     tangent = ...                       # from u.tangent: forward mode
##     cotangent = proc (sigma: float64) = # into u.cotangent: reverse mode
##       u.cotangent += ...
##
## Each smooth procedure becomes overloads of its name. The plain one keeps
## only what the point needs. The tangent one takes `TangentPass()` first and
## the cotangent one `CotangentPass()`, then where to put the point and the
## tangent or the backward procedure, then pointers to the arguments and to
## their tangents or cotangents. A procedure that sets neither rule has both
## derived from the smooth procedures and arithmetic it calls, and a rule that
## one of those lacks is a compile error where a functor asks for it.
##
## A parameter of type `typedesc`, such as the group that a projection maps
## to, is held fixed. The faces take it as it is, a type under its own name,
## not by a pointer, and a call passes a type argument through unchanged.
##
## `apply` hands a call to a functor. The functors, and the helpers that the
## generated code calls, are in `qremix/field/smooth.nim`.
##
## Nimony hands a routine with the pragma to the template `smooth`, whose
## plugin this is, as the only statement of a list. Set `REMIX_SMOOTH_DUMP` to
## a file to have the plugin append what it generates there, as trees.

import plugins
import nimparser

import std/envvars
import std/syncio

{.feature: "assumeSync".} # a plugin runs on one thread

type
  Tree = object
    ## Code while it is rewritten. A leaf from the input keeps its cursor;
    ## a leaf made here is an identifier, or `.` for an empty slot.
    tag: string
    atom: NifCursor
    name: string
    info: LineInfo
    kids: seq[Tree]

  Hole = object
    ## An identifier in generated code that stands for a tree
    name: string
    tree: Tree

type
  Param = object
    ## A parameter of the smooth procedure being compiled
    name: string
    typ: Tree
    fixed: bool
    isType: bool  ## a typedesc, held fixed and passed as itself

  Routine = object
    ## The smooth procedure being compiled, and the rules it sets
    node: Tree
    params: seq[Param]
    ret: Tree
    body: Tree
    forward, reverse: bool
    info: LineInfo

type
  Slicer = object
    ## Which variables a face keeps: see `kept`
    locals, params, live, dead: seq[string]

type
  Atom = object
    id: int     ## a variable, or -1 for anything else
    tree: Tree  ## how plain code refers to it

  Derivation = object
    ## The variables of a derived face, and the parameters they depend on
    r: Routine
    reverse: bool
    names: seq[string]  ## variables by id: parameters, locals, temporaries
    deps: seq[seq[int]] ## the parameters each variable depends on
    count: int

var
  failed = false
  failure = ""
  failureInfo = NoLineInfo

proc fail(message: string; info: LineInfo) =
  if not failed:
    failed = true
    failure = message
    failureInfo = info

proc load(n: NifCursor): Tree =
  if n.kind == TagLit:
    result = Tree(tag: n.tagText, info: n.info)
    for c in children(n): result.kids.add load(c)
  else: result = Tree(atom: n, info: n.info)

proc leaf(name: string; info: LineInfo): Tree = Tree(name: name, info: info)

proc isLeaf(t: Tree): bool = t.tag.len == 0

proc text(t: Tree): string =
  ## The identifier that a leaf is, or ""
  result = ""
  if t.isLeaf:
    if t.name.len > 0:
      if t.name != ".": result = t.name
    elif t.atom.kind == Ident: result = t.atom.identText
    elif t.atom.kind == Symbol: result = t.atom.symId.symBasename

proc emit(o: var NifBuilder; t: Tree) =
  if t.tag.len > 0:
    o.openTree(t.tag, t.info)
    for k in t.kids: o.emit k
    o.closeTree()
  elif t.name == ".": o.addEmptyNode(t.info)
  elif t.name.len > 0: o.addIdent t.name
  else:
    var c = t.atom
    o.takeTree c

proc fill(t: Tree; holes: seq[Hole]): Tree =
  if t.isLeaf:
    let x = t.text
    if x.len > 0:
      for h in holes:
        if h.name == x: return h.tree
    return t
  result = Tree(tag: t.tag, info: t.info)
  for k in t.kids: result.kids.add fill(k, holes)

proc parsed(code: string; info: LineInfo; holes: seq[Hole]): Tree =
  ## `code` as `(stmts ...)`, with the identifiers of the holes replaced
  fill(load(parseStmt(code, info)), holes)

proc expression(code: string; info: LineInfo; holes: seq[Hole]): Tree =
  fill(load(parseExpr(code, info)), holes)

proc has(s: openArray[string]; x: string): bool =
  for y in s:
    if y == x: return true
  result = false

proc has(s: openArray[int]; x: int): bool =
  for y in s:
    if y == x: return true
  result = false

proc discarded(info: LineInfo): Tree =
  Tree(tag: "discard", info: info, kids: @[leaf(".", info)])

proc isUpdate(op: string): bool =
  op == "+=" or op == "-=" or op == "*=" or op == "/="

proc updateOp(t: Tree): string =
  ## The operator of `x += y` and the like, or ""
  result = ""
  if t.tag == "infix" and t.kids.len == 3 and isUpdate(t.kids[0].text):
    result = t.kids[0].text

proc isDecl(t: Tree): bool =
  t.tag == "let" or t.tag == "var" or t.tag == "const"

proc isCopy(t: Tree): bool =
  t.tag == "infix" and t.kids.len == 3 and t.kids[0].text == ":="

proc isAssign(t: Tree): bool =
  t.tag == "asgn" or t.isCopy or updateOp(t).len > 0

proc targetOf(t: Tree): Tree =
  if t.tag == "asgn": t.kids[0] else: t.kids[1]

proc valueOf(t: Tree): Tree =
  if t.tag == "asgn": t.kids[1] else: t.kids[2]

proc rootOf(t: Tree): string =
  ## The variable that an assignment target belongs to: `x` of `x[i].f`
  result = ""
  if t.isLeaf: result = t.text
  elif (t.tag == "at" or t.tag == "dot" or t.tag == "par") and t.kids.len > 0:
    result = rootOf(t.kids[0])

proc isRoutine(t: Tree): bool =
  t.tag == "proc" or t.tag == "func" or t.tag == "template" or
    t.tag == "iterator" or t.tag == "macro" or t.tag == "method"

proc command(t: Tree): string =
  ## The word of `within Host:` and other commands, or ""
  result = ""
  if t.tag == "cmd" and t.kids.len > 0: result = t.kids[0].text

proc isTangentOf(t: Tree; field: string): bool =
  ## `x.tangent` or `x.cotangent`
  t.tag == "dot" and t.kids.len >= 2 and t.kids[1].text == field

proc nestedLists(t: Tree; acc: var seq[Tree]; top: bool) =
  ## The statement lists in `t` that no other one in it contains
  if t.isLeaf: return
  if t.tag == "stmts" and not top:
    acc.add t
    return
  for k in t.kids: nestedLists(k, acc, false)

proc declared(t: Tree; acc: var seq[string]) =
  if t.isLeaf: return
  if t.isDecl and not acc.has(t.kids[0].text): acc.add t.kids[0].text
  for k in t.kids: declared(k, acc)

proc renamed(t: Tree; old, new: string): Tree =
  ## Outside nested routines, which have their own `result`
  if t.isLeaf:
    if t.text == old: return leaf(new, t.info)
    return t
  if t.isRoutine: return t
  result = Tree(tag: t.tag, info: t.info)
  for k in t.kids: result.kids.add renamed(k, old, new)

proc mentions(t: Tree; name: string): bool =
  if t.isLeaf: return t.text == name
  for k in t.kids:
    if mentions(k, name): return true
  result = false

proc label(r: Routine): string = r.node.kids[0].text

proc paramIndex(r: Routine; name: string): int =
  for i in 0..<r.params.len:
    if r.params[i].name == name: return i
  result = -1

proc paramNames(r: Routine): seq[string] =
  result = @[]
  for p in r.params: result.add p.name

proc readParams(r: var Routine) =
  ## Takes `{.fixed.}` off the parameters, which it is not a pragma
  for i in 0..<r.node.kids[4].kids.len:
    let p = r.node.kids[4].kids[i]
    if p.tag != "param": continue
    var fixed = false
    let pragmas = p.kids[2]
    if pragmas.tag == "pragmas":
      var kept: seq[Tree] = @[]
      for x in pragmas.kids:
        if x.text == "fixed": fixed = true
        else: kept.add x
      r.node.kids[4].kids[i].kids[2] =
        if kept.len == 0: leaf(".", pragmas.info)
        else: Tree(tag: "pragmas", info: pragmas.info, kids: kept)
    let
      t = p.kids[3]
      isType = (t.isLeaf and t.text == "typedesc") or
               (not t.isLeaf and t.kids.len > 0 and t.kids[0].isLeaf and
                t.kids[0].text == "typedesc")
    r.params.add Param(name: p.kids[0].text, typ: t, fixed: fixed or isType,
                       isType: isType)

proc scanRules(r: var Routine; t: Tree; safe: bool) =
  ## Which rules the body sets. They are set once, on every path.
  if t.isLeaf or t.isRoutine: return
  if t.tag == "asgn" or t.isCopy:
    let x = t.targetOf.text
    if x == "tangent" or (x == "cotangent" and not t.isCopy):
      if not safe:
        fail(r.label & ": set " & x &
             " where it is set on every path, outside branches and loops",
             t.info)
      if x == "tangent": r.forward = true
      else:
        r.reverse = true
        if t.kids[1].tag != "proc":
          fail(r.label & ": cotangent is a procedure of the cotangent of " &
               "the result", t.info)
      return
  var inner = false
  if t.tag == "stmts" or t.tag == "block" or command(t) == "within" or
      command(t) == "sequester":
    inner = safe
  for k in t.kids: r.scanRules(k, inner)

# Which code a face of the procedure needs. A variable is live if a kept
# statement reads it, or if it is a view for writing into a live one. A
# declaration is kept if its variable is live, an assignment if its target
# is, and a statement with nested lists if any of theirs is. The names in
# `dead`, and the tangents of the parameters when `tangent` is one of them,
# take everything that needs them away.

proc reads(s: Slicer; t: Tree; acc: var seq[string]) =
  if t.isLeaf:
    let x = t.text
    if x.len > 0: acc.add x
    return
  if t.tag == "stmts" or t.tag == "param": return
  if t.tag == "dot" and t.kids.len >= 2:
    if t.isTangentOf("tangent") and s.params.has(t.kids[0].text):
      acc.add "tangent"
    s.reads(t.kids[0], acc)
    return
  for k in t.kids: s.reads(k, acc)

proc targetReads(s: Slicer; t: Tree; acc: var seq[string]) =
  ## What writing to `t` reads: the indices, not the variable
  if t.isLeaf: return
  if t.tag == "at":
    s.targetReads(t.kids[0], acc)
    for i in 1..<t.kids.len: s.reads(t.kids[i], acc)
  elif (t.tag == "dot" or t.tag == "par") and t.kids.len > 0:
    s.targetReads(t.kids[0], acc)
  else: s.reads(t, acc)

proc ownReads(s: Slicer; st: Tree): seq[string] =
  result = @[]
  if st.isDecl:
    s.reads(st.kids[3], result)
    s.reads(st.kids[4], result)
  elif st.isAssign:
    s.targetReads(st.targetOf, result)
    s.reads(st.valueOf, result)
  else: s.reads(st, result)

proc isLive(s: Slicer; x: string): bool =
  if x.len == 0: return true
  if s.dead.has(x): return false
  if s.locals.has(x): return s.live.has(x)
  result = true

proc writtenView(value: Tree): string =
  ## `y` if `value` is `y.view(Write)` or `y.view(WriteDiscard)`
  result = ""
  if value.tag == "call" and value.kids.len == 2 and
      value.kids[0].isTangentOf("view") and
      (value.kids[1].text == "Write" or value.kids[1].text == "WriteDiscard"):
    result = rootOf(value.kids[0].kids[0])

proc kept(s: Slicer; st: Tree): bool =
  if st.isDecl:
    let x = st.kids[0].text
    if s.dead.has(x): return false
    if s.live.has(x): return true
    let source = writtenView(st.kids[4])
    return source.len > 0 and s.isLive(source)
  if st.isAssign: return s.isLive(rootOf(st.targetOf))
  var lists: seq[Tree] = @[]
  nestedLists(st, lists, true)
  if lists.len > 0:
    for list in lists:
      for x in list.kids:
        if s.kept(x): return true
    return false
  for x in s.ownReads(st):
    if s.dead.has(x): return false
  result = true

proc visit(s: var Slicer; list: Tree) =
  for st in list.kids:
    if s.kept(st):
      if st.isDecl and not s.live.has(st.kids[0].text):
        s.live.add st.kids[0].text
      for x in s.ownReads(st):
        if s.locals.has(x) and not s.live.has(x): s.live.add x
      var lists: seq[Tree] = @[]
      nestedLists(st, lists, true)
      for inner in lists: s.visit(inner)

proc filtered(s: Slicer; t: Tree; top: bool): Tree =
  if t.isLeaf: return t
  if t.tag == "stmts" and not top:
    result = Tree(tag: "stmts", info: t.info)
    for st in t.kids:
      if s.kept(st): result.kids.add s.filtered(st, true)
    if result.kids.len == 0: result.kids.add discarded(t.info)
    return
  result = Tree(tag: t.tag, info: t.info)
  for k in t.kids: result.kids.add s.filtered(k, false)

proc check(s: Slicer; list: Tree; face: string) =
  for st in list.kids:
    if s.kept(st):
      for x in s.ownReads(st):
        if s.dead.has(x):
          fail(face & " needs " & x & ", which only its rule may use",
               st.info)
      var lists: seq[Tree] = @[]
      nestedLists(st, lists, true)
      for inner in lists: s.check(inner, face)

proc sliced(r: Routine; dead: openArray[string]; face: string): Tree =
  ## The body without what only the rules in `dead` need
  var s = Slicer(params: r.paramNames)
  declared(r.body, s.locals)
  for x in dead: s.dead.add x
  while true:
    let before = s.live.len
    s.visit(r.body)
    if s.live.len == before: break
  s.check(r.body, face)
  result = s.filtered(r.body, false)

proc typeHoles(r: Routine): seq[Hole] =
  result = @[Hole(name: "remixRet", tree: r.ret)]
  for i in 0..<r.params.len:
    result.add Hole(name: "remixType" & $i, tree: r.params[i].typ)

proc header(r: Routine; pass, slot: string; lazy: bool): Tree =
  ## A face's declaration, without its body: `pass` is TangentPass or
  ## CotangentPass. Tangents and cotangents have the types that
  ## remixTangentOf gives, general where values are tagged. A generic face
  ## takes them as type variables of its own, which the call infers, since a
  ## parameter type computed from another type variable is not matched.
  let
    own = r.node.kids[3]
    generic = lazy or own.tag == "typevars"
  var
    code = "proc remixName"
    vars: seq[string] = @[]
    ret = "typeof(remixTangentOf(default(remixRet)))"
  if lazy: vars.add "remixMode: " & pass
  if generic:
    ret = "remixTanRet"
    vars.add ret
    for i in 0..<r.params.len:
      if not r.params[i].isType: vars.add "remixTanType" & $i
  if vars.len > 0:
    code.add "["
    for i in 0..<vars.len:
      if i > 0: code.add "; "
      code.add vars[i]
    code.add "]"
  code.add "(remixPass: " & (if lazy: "remixMode" else: pass) &
           "; remixPoint: var remixRet; " &
           (if pass == "TangentPass": "tangent: var " & ret
            else: "cotangent: var Back[" & ret & "]")
  for i in 0..<r.params.len:
    if r.params[i].isType:
      code.add "; " & r.params[i].name & ": remixType" & $i
    else: code.add "; remixIn" & $i & ": ptr remixType" & $i
  for i in 0..<r.params.len:
    code.add "; " & slot & $i & ": unchecked ptr " &
             (if r.params[i].isType: "int"
              elif generic: "remixTanType" & $i
              else: "typeof(remixTangentOf(default(remixType" & $i & ")))")
  code.add ")"
  if lazy: code.add " {.untyped.}"
  code.add " = discard"
  result = parsed(code, r.info, r.typeHoles).kids[0]
  result.kids[0] = r.node.kids[0]
  result.kids[1] = r.node.kids[1]
  if own.tag == "typevars":
    var all = own.kids
    for x in result.kids[3].kids: all.add x
    result.kids[3].kids = all
  let pragmas = r.node.kids[6]
  if pragmas.tag == "pragmas":
    if lazy:
      for x in pragmas.kids: result.kids[6].kids.add x
    else: result.kids[6] = pragmas

proc prologue(r: Routine; o: var seq[Tree]) =
  ## The parameters under their own names: a field is an alias of what its
  ## pointer points to, anything else a copy, so kernels can capture it
  var code = ""
  for i in 0..<r.params.len:
    let (p, n) = (r.params[i].name, $i)
    if r.params[i].isType: continue
    code.add "const remixField" & n & " = remixIsFieldValue(remixIn" & n &
             "[])\n" &
             "when remixField" & n & ":\n" &
             "  template " & p & ": untyped = remixIn" & n & "[]\n" &
             "else:\n" &
             "  let " & p & " = remixIn" & n & "[]\n"
  if code.len > 0:
    for st in parsed(code, r.info, @[]).kids: o.add st

proc unused(r: Routine; uses: seq[int]; what: string; o: var seq[Tree]) =
  ## A parameter of a differentiable type that the rule ignores is an error,
  ## unless it is held fixed
  var code = ""
  for i in 0..<r.params.len:
    let p = r.params[i]
    if not p.fixed and not uses.has(i):
      code.add "when differentiable(" & p.name & "):\n" &
               "  {.error: \"" & r.label & ": the " & what & " does not use " &
               p.name & "." & what & "; mark " & p.name &
               " {.fixed.} if it is held fixed\".}\n"
  if code.len > 0:
    for st in parsed(code, r.info, @[]).kids: o.add st

proc tangentsRead(r: Routine; t: Tree; uses: var seq[int]): Tree =
  ## `u.tangent` becomes the tangent the face was given
  if t.isLeaf: return t
  if t.isTangentOf("tangent"):
    let i = r.paramIndex(t.kids[0].text)
    if i >= 0:
      if not uses.has(i): uses.add i
      return leaf("remixTangent" & $i, t.info)
  if t.isTangentOf("cotangent") and r.paramIndex(t.kids[0].text) >= 0:
    fail(r.label & ": a cotangent is only written, by the cotangent " &
         "procedure", t.info)
  result = Tree(tag: t.tag, info: t.info)
  for k in t.kids: result.kids.add r.tangentsRead(k, uses)

proc tangentFace(r: Routine): Tree =
  var
    uses: seq[int] = @[]
    stmts: seq[Tree] = @[]
    code = ""
  let body = r.tangentsRead(renamed(r.sliced(["cotangent"], "the tangent"),
                                   "result", "remixPoint"), uses)
  r.prologue(stmts)
  for i in uses:
    let n = $i
    code.add "when remixField" & n & ":\n" &
             "  template remixTangent" & n & ": untyped = remixTan" & n &
             "[]\n" &
             "else:\n" &
             "  let remixTangent" & n & " = remixTan" & n & "[]\n"
  if code.len > 0:
    for st in parsed(code, r.info, @[]).kids: stmts.add st
  r.unused(uses, "tangent", stmts)
  for st in body.kids: stmts.add st
  result = r.header("TangentPass", "remixTan", false)
  result.kids[8] = Tree(tag: "stmts", info: r.info, kids: stmts)

proc closureRewritten(r: Routine; t: Tree; uses: var seq[int]): Tree =
  ## Inside the cotangent procedure, `u.cotangent += x` adds to the
  ## cotangent the face was given, if there is one
  if t.isLeaf:
    if t.text == "result":
      fail(r.label & ": the cotangent procedure cannot use result; give " &
           "what it needs a name of its own", t.info)
    return t
  let op = updateOp(t)
  if (op == "+=" or op == "-=") and t.kids[1].isTangentOf("cotangent"):
    let i = r.paramIndex(t.kids[1].kids[0].text)
    if i >= 0:
      if not uses.has(i): uses.add i
      let
        n = $i
        code = "if remixCot" & n & " != nil:\n" &
                   "  remixCot" & n & "[] " & op & " remixValue\n"
        value = r.closureRewritten(t.kids[2], uses)
      return parsed(code, t.info,
                    @[Hole(name: "remixValue", tree: value)]).kids[0]
  if t.isTangentOf("cotangent") and r.paramIndex(t.kids[0].text) >= 0:
    fail(r.label & ": add to a cotangent with += or -=", t.info)
  if t.isTangentOf("tangent") and r.paramIndex(t.kids[0].text) >= 0:
    fail(r.label & ": the cotangent procedure cannot use a tangent", t.info)
  result = Tree(tag: t.tag, info: t.info)
  for k in t.kids: result.kids.add r.closureRewritten(k, uses)

proc closuresRewritten(r: Routine; t: Tree; uses: var seq[int]): Tree =
  if t.isLeaf: return t
  if t.tag == "asgn" and t.kids[0].text == "cotangent" and
      t.kids[1].tag == "proc":
    let lambda = t.kids[1]
    var back = Tree(tag: "proc", info: lambda.info)
    for k in lambda.kids: back.kids.add k
    var pragmas = Tree(tag: "pragmas", info: lambda.info,
                       kids: @[leaf("closure", lambda.info)])
    if lambda.kids[6].tag == "pragmas":
      for x in lambda.kids[6].kids: pragmas.kids.add x
    back.kids[6] = pragmas
    back.kids[8] = r.closureRewritten(lambda.kids[8], uses)
    return Tree(tag: "asgn", info: t.info, kids: @[t.kids[0], back])
  if t.isTangentOf("cotangent") and r.paramIndex(t.kids[0].text) >= 0:
    fail(r.label & ": only the cotangent procedure adds to a cotangent",
         t.info)
  result = Tree(tag: t.tag, info: t.info)
  for k in t.kids: result.kids.add r.closuresRewritten(k, uses)

proc cotangentFace(r: Routine): Tree =
  var uses: seq[int] = @[]
  let body = r.closuresRewritten(
    renamed(r.sliced(["tangent"], "the cotangent"), "result", "remixPoint"),
    uses)
  var stmts: seq[Tree] = @[]
  r.prologue(stmts)
  r.unused(uses, "cotangent", stmts)
  for st in body.kids: stmts.add st
  result = r.header("CotangentPass", "remixCot", false)
  result.kids[8] = Tree(tag: "stmts", info: r.info, kids: stmts)

proc plainFace(r: Routine; derived: bool): Tree =
  let body =
    if derived: r.body
    else: r.sliced(["tangent", "cotangent"], "the point")
  var stmts = parsed("result = default(remixRet)", r.info, r.typeHoles).kids
  for st in body.kids: stmts.add st
  result = Tree(tag: r.node.tag, info: r.node.info)
  for k in r.node.kids: result.kids.add k
  result.kids[8] = Tree(tag: "stmts", info: r.info, kids: stmts)

# A procedure without rules has them derived from its body, statement by
# statement. Every call is a step `t = f(a, b)`, with its arguments made
# into variables first. Whether a step needs f's rule is decided while the
# code is compiled: if an argument depends on a parameter that is not held
# fixed and is of a differentiable type, and so is its result.
#
# The tangent face runs each active step through f's tangent face. The
# cotangent face keeps every variable in a box, so that the backward
# procedures of the steps can point at them, and records those procedures
# on a tape. Its own backward procedure runs the tape in reverse. Loops and
# branches run as they are: the tape records what happened.

proc idOf(d: Derivation; name: string): int =
  for i in 0..<d.names.len:
    if d.names[i] == name and name.len > 0: return i
  result = -1

proc isParam(d: Derivation; id: int): bool = id >= 0 and id < d.r.params.len

proc nameOf(d: Derivation; id: int): string =
  if d.names[id].len > 0: d.names[id] else: "remixTmp" & $id

proc storage(d: Derivation; id: int): string =
  ## The variable that holds a local in the tangent face. A local's own
  ## name is an alias, whose address cannot be taken.
  if d.names[id].len == 0 or d.names[id] == "remixResult": d.nameOf(id)
  else: "remixVal" & $id

proc fresh(d: var Derivation): int =
  d.names.add ""
  d.deps.add @[]
  result = d.names.len - 1

proc emitCode(
  d: Derivation;
  code: string;
  info: LineInfo;
  holes: seq[Hole];
  o: var seq[Tree]
) =
  for st in parsed(code, info, holes).kids: o.add st

proc collectDeps(d: var Derivation; t: Tree; acc: var seq[int]) =
  if t.isLeaf:
    let i = d.idOf(t.text)
    if i >= 0:
      if d.isParam(i):
        if not acc.has(i): acc.add i
      else:
        for p in d.deps[i]:
          if not acc.has(p): acc.add p
    return
  for k in t.kids: d.collectDeps(k, acc)

proc dependencies(d: var Derivation; t: Tree; changed: var bool) =
  if t.isLeaf: return
  var
    target = ""
    value: Tree = t
  if t.isDecl:
    target = t.kids[0].text
    value = t.kids[4]
  elif t.isAssign: target = rootOf(t.targetOf)
  let i = d.idOf(target)
  if i >= 0 and not d.isParam(i):
    var acc: seq[int] = @[]
    d.collectDeps(value, acc)
    if t.isAssign: d.collectDeps(t.targetOf, acc)
    for p in acc:
      if not d.deps[i].has(p):
        d.deps[i].add p
        changed = true
  for k in t.kids: d.dependencies(k, changed)

proc activity(d: Derivation; id: int; subject: string): string =
  ## Whether a variable is active, as a constant expression
  var terms = ""
  for p in d.deps[id]:
    if not d.r.params[p].fixed:
      if terms.len > 0: terms.add " or "
      terms.add "remixAct" & $p
  if terms.len == 0: "false"
  else: "(" & terms & ") and differentiable(" & subject & ")"

proc isWord(name: string): bool =
  result = name.len > 0 and name[0] in {'a'..'z', 'A'..'Z'}
  for c in name:
    if c notin {'a'..'z', 'A'..'Z', '0'..'9', '_'}: return false

proc knownFace(d: Derivation; callee: Tree): string =
  ## A test that is true when the callee's rules are derived. Its faces are
  ## then called whatever happens, so that their own errors are reported.
  let name = callee.text
  if isWord(name): "declared(remixDerived" & name & ") or "
  else: ""

proc missing(r: Routine; callee: Tree; rule: string): string =
  ## The error for a step whose rule is not known
  let name = callee.text
  if name.len > 0 and name[0] in {'+', '-', '*', '/', '<', '>', '=', '@',
                                    '$', '~', '&', '%', '|', '!', '^', '.'}:
    result = r.label & ": " & name & " has no " & rule & " for these " &
             "arguments; compute this in a smooth procedure that sets it"
  elif name.len > 0:
    result = r.label & ": " & name & " has no " & rule & "; set " & rule &
             " in " & name & ", or call a smooth procedure that has one"
  else: result = r.label & ": this call has no " & rule

proc atomFor(d: Derivation; id: int; info: LineInfo): Atom =
  Atom(id: id, tree: leaf(d.nameOf(id), info))

proc flatten(d: var Derivation; e: Tree; o: var seq[Tree]): Atom

proc plainTemporary(
  d: var Derivation;
  e: Tree;
  info: LineInfo;
  o: var seq[Tree]
): int =
  ## A temporary with the value of `e`, which has no derivative
  result = d.fresh()
  let
    n = $result
    holes = @[Hole(name: "remixPlain", tree: e)]
  if d.reverse:
    d.emitCode("var remixBox" & n & " = RemixBox[typeof(remixPlain)](value: " &
               "remixPlain)\n" &
               "var remixCotBox" & n & " = remixEmptyBox(remixBox" & n &
               ".value)\n" &
               "const remixAct" & n & " = false\n" &
               "remixKeep.add remixBox" & n & "\n" &
               "template remixTmp" & n & ": untyped = remixBox" & n &
               ".value\n", info, holes, o)
  else:
    d.emitCode("var remixTmp" & n & " = remixPlain\n" &
               "const remixAct" & n & " = false\n", info, holes, o)

proc step(d: var Derivation; e: Tree; o: var seq[Tree]): Atom =
  ## A call, operator or field selection as a step of its own
  var
    callee: Tree
    args: seq[Tree] = @[]
    shape = 0
  if e.tag == "call" or e.tag == "cmd":
    if e.kids[0].tag == "dot":
      callee = e.kids[0].kids[1]
      args.add e.kids[0].kids[0]
      shape = 1
    else: callee = e.kids[0]
    for i in 1..<e.kids.len:
      if e.kids[i].tag == "vv" or e.kids[i].tag == "kv":
        fail("a named argument cannot be differentiated yet", e.kids[i].info)
      args.add e.kids[i]
  elif e.tag == "infix":
    callee = e.kids[0]
    args = @[e.kids[1], e.kids[2]]
  elif e.tag == "prefix":
    callee = e.kids[0]
    args = @[e.kids[1]]
  else:
    callee = e.kids[1]
    args = @[e.kids[0]]
    shape = 2
  var atoms: seq[Atom] = @[]
  for a in args: atoms.add d.flatten(a, o)
  # The plain expression, with the arguments in their variables
  var plain = Tree(tag: e.tag, info: e.info)
  if shape == 1:
    plain.kids.add Tree(tag: "dot", info: e.kids[0].info,
                        kids: @[atoms[0].tree, callee])
    for i in 1..<atoms.len: plain.kids.add atoms[i].tree
  elif shape == 2: plain.kids = @[atoms[0].tree, callee]
  else:
    plain.kids.add callee
    for a in atoms: plain.kids.add a.tree
  let
    j = d.fresh()
    n = $j
  for a in atoms:
    if a.id >= 0:
      let inherited = d.deps[a.id]
      for p in inherited:
        if not d.deps[j].has(p): d.deps[j].add p
      if d.isParam(a.id) and not d.deps[j].has(a.id): d.deps[j].add a.id
  var
    holes = @[Hole(name: "remixPlain", tree: plain),
                  Hole(name: "remixCallee", tree: callee)]
    acts = ""
  for a in atoms:
    if a.id >= 0:
      if acts.len > 0: acts.add " or "
      acts.add "remixAct" & $a.id
  if acts.len == 0:
    d.names.setLen d.names.len - 1
    d.deps.setLen d.deps.len - 1
    return d.atomFor(d.plainTemporary(plain, e.info, o), e.info)
  # Arguments that are not variables are kept in variables of their own
  var
    hoist = ""
    pointers: seq[string] = @[]
    slots: seq[string] = @[]
  for k in 0..<atoms.len:
    let
      a = atoms[k]
      m = n & "x" & $k
    if a.id < 0:
      # A type goes to the callee as it is, anything else by a pointer to a
      # copy that the step keeps. Only a type is an argument that
      # remixNilSlotOf takes: `x is typedesc` is false for a type x, whose
      # own type is compared.
      holes.add Hole(name: "remixArg" & m, tree: a.tree)
      hoist.add "  when compiles(remixNilSlotOf(remixArg" & m & ")):\n" &
                "    template remixPtr" & m & ": untyped = remixArg" & m &
                "\n" &
                "    let remixSlot" & m & " = remixNilSlotOf(int)\n" &
                "  else:\n"
      if d.reverse:
        hoist.add "    let remixLit" & m & " = RemixBox[typeof(remixArg" & m &
                  ")](value: remixArg" & m & ")\n" &
                  "    remixKeep.add remixLit" & m & "\n" &
                  "    template remixPtr" & m & ": untyped = addr remixLit" &
                  m & ".value\n" &
                  "    let remixSlot" & m & " = remixNilSlot(remixLit" & m &
                  ".value)\n"
      else:
        hoist.add "    var remixLit" & m & " = remixArg" & m & "\n" &
                  "    template remixPtr" & m & ": untyped = addr remixLit" &
                  m & "\n" &
                  "    when differentiable(remixLit" & m & "):\n" &
                  "      var remixZero" & m & " = zeroOf(remixLit" & m & ")\n" &
                  "      let remixSlot" & m & " = remixSlotOf(addr remixZero" &
                  m & ")\n" &
                  "    else:\n" &
                  "      let remixSlot" & m & " = remixNilSlot(remixLit" & m &
                  ")\n"
      pointers.add "remixPtr" & m
      slots.add "remixSlot" & m
    elif d.isParam(a.id):
      pointers.add(if d.r.params[a.id].isType: d.r.params[a.id].name
                   else: "remixIn" & $a.id)
      slots.add(if d.reverse: "remixSlot" & $a.id else: "remixTS" & $a.id)
    else:
      let
        v = $a.id
        x = d.nameOf(a.id)
      if d.reverse:
        pointers.add "addr remixBox" & v & ".value"
        slots.add "(if remixCotBox" & v & " != nil: addr remixCotBox" & v &
                  ".value else: nil)"
      else:
        hoist.add "  when remixAct" & v & ":\n" &
                  "    let remixSlot" & m & " = remixSlotOf(addr remixTan" & v &
                  ")\n" &
                  "  elif differentiable(" & x & "):\n" &
                  "    var remixZero" & m & " = zeroOf(" & x & ")\n" &
                  "    let remixSlot" & m & " = remixSlotOf(addr remixZero" &
                  m & ")\n" &
                  "  else:\n" &
                  "    let remixSlot" & m & " = remixNilSlot(" & x & ")\n"
        pointers.add "addr " & d.storage(a.id)
        slots.add "remixSlot" & m
  var call = ""
  for p in pointers: call.add ", " & p
  for s in slots: call.add ", " & s
  call.add ")\n"
  let inner = call[0..<call.len - 2]
  var code = "type remixType" & n & " = typeof(remixPlain)\n" &
             "const remixAct" & n & " = (" & acts &
             ") and differentiable(remixPlain)\n" &
             "when remixAct" & n & ":\n" & hoist
  if d.reverse:
    code.add "  var remixBox" & n & " = RemixBox[remixType" & n &
             "](value: default(remixType" & n & "))\n" &
             "  var remixBack" & n & " = remixNoBack(remixBox" & n &
             ".value)\n" &
             "  when " & d.knownFace(callee) & "compiles(remixCallee(" &
             "CotangentPass(), remixBox" & n & ".value, remixBack" & n &
             inner & ")):\n" &
             "    remixCallee(CotangentPass(), remixBox" & n &
             ".value, remixBack" & n & call &
             "  else:\n" &
             "    {.error: \"" & missing(d.r, callee, "cotangent") & "\".}\n" &
             "  var remixCotBox" & n & " = remixSomeBox(zeroOf(remixBox" & n &
             ".value))\n" &
             "  remixTape.add remixBackStep(remixBack" & n & ", remixCotBox" &
             n & ")\n" &
             "else:\n" &
             "  var remixBox" & n & " = RemixBox[remixType" & n &
             "](value: remixPlain)\n" &
             "  var remixCotBox" & n & " = remixEmptyBox(remixBox" & n &
             ".value)\n" &
             "remixKeep.add remixBox" & n & "\n" &
             "template remixTmp" & n & ": untyped = remixBox" & n &
             ".value\n"
  else:
    code.add "  var remixTmp" & n & " = default(remixType" & n & ")\n" &
             "  var remixTan" & n & " = default(typeof(remixTangentOf(" &
             "remixTmp" & n & ")))\n" &
             "  when " & d.knownFace(callee) & "compiles(remixCallee(" &
             "TangentPass(), remixTmp" & n & ", remixTan" & n & inner &
             ")):\n" &
             "    remixCallee(TangentPass(), remixTmp" & n & ", remixTan" & n &
             call &
             "  else:\n" &
             "    {.error: \"" & missing(d.r, callee, "tangent") & "\".}\n" &
             "else:\n" &
             "  var remixTmp" & n & " = remixPlain\n"
  d.emitCode(code, e.info, holes, o)
  result = d.atomFor(j, e.info)

proc flatten(d: var Derivation; e: Tree; o: var seq[Tree]): Atom =
  ## `e` as a variable, or as itself if it is neither a variable nor a call
  if e.isLeaf:
    let i = d.idOf(e.text)
    return Atom(id: i, tree: e)
  if e.tag == "par" and e.kids.len == 1: return d.flatten(e.kids[0], o)
  if e.tag == "call" or e.tag == "cmd" or e.tag == "infix" or
      e.tag == "prefix" or (e.tag == "dot" and e.kids.len == 2):
    return d.step(e, o)
  var acc: seq[int] = @[]
  d.collectDeps(e, acc)
  if acc.len > 0:
    fail(d.r.label & ": cannot differentiate this; call a smooth " &
         "procedure instead", e.info)
  result = Atom(id: -1, tree: e)

proc owned(d: var Derivation; a: Atom; info: LineInfo; o: var seq[Tree]): int =
  ## A temporary with the value of `a`, which nothing else refers to
  if a.id < 0: return d.plainTemporary(a.tree, info, o)
  if not d.isParam(a.id) and d.names[a.id].len == 0: return a.id
  let copy = Tree(tag: "call", info: info,
                  kids: @[leaf("remixCopy", info), a.tree])
  result = d.step(copy, o).id

proc rebind(
  d: var Derivation;
  j: int;
  f: int;
  declare: bool;
  info: LineInfo;
  o: var seq[Tree]
) =
  ## Variable `j` takes the value of temporary `f`
  let (v, t, x) = ($j, $f, d.nameOf(j))
  var code = ""
  if d.reverse:
    if declare:
      code = "var remixBox" & v & " = remixBox" & t & "\n" &
             "var remixCotBox" & v & " = remixCotBox" & t & "\n" &
             "const remixAct" & v & " = " &
             d.activity(j, "remixBox" & v & ".value") & "\n" &
             "template " & x & ": untyped = remixBox" & v & ".value\n"
    else:
      code = "remixBox" & v & " = remixBox" & t & "\n" &
             "remixCotBox" & v & " = remixCotBox" & t & "\n"
  else:
    let w = d.storage(j)
    if declare:
      code = "var " & w & " = move(remixTmp" & t & ")\n" &
             "template " & x & ": untyped = " & w & "\n" &
             "const remixAct" & v & " = " & d.activity(j, w) & "\n" &
             "when remixAct" & v & ":\n" &
             "  when remixAct" & t & ":\n" &
             "    var remixTan" & v & " = move(remixTan" & t & ")\n" &
             "  else:\n" &
             "    var remixTan" & v & " = zeroOf(" & w & ")\n"
    else:
      code = w & " = move(remixTmp" & t & ")\n" &
             "when remixAct" & v & ":\n" &
             "  when remixAct" & t & ":\n" &
             "    remixTan" & v & " = move(remixTan" & t & ")\n" &
             "  else:\n" &
             "    remixTan" & v & " = zeroOf(" & w & ")\n"
  d.emitCode(code, info, @[], o)

proc statements(d: var Derivation; list: Tree): Tree
proc replaceLists(d: var Derivation; t: Tree): Tree

proc statement(d: var Derivation; st: Tree; o: var seq[Tree]) =
  let word = command(st)
  if word == "within" or word == "sequester" or word == "parallel" or
      word == "reduce" or st.tag == "ret" or st.tag == "yld":
    fail(d.r.label & ": a procedure without rules takes them from what it " &
         "calls; give this code its own smooth procedure", st.info)
    return
  if st.isDecl:
    let x = st.kids[0].text
    var value = st.kids[4]
    if value.isLeaf and value.text.len == 0 and value.name == ".":
      value = Tree(tag: "call", info: st.info,
                   kids: @[leaf("default", st.info), st.kids[3]])
    let f = d.owned(d.flatten(value, o), st.info, o)
    d.rebind(d.idOf(x), f, true, st.info, o)
    return
  if st.isAssign:
    let
      target = st.targetOf
      j = d.idOf(target.text)
    if not target.isLeaf or j < 0 or d.isParam(j):
      fail(d.r.label & ": only local variables can be assigned here",
           st.info)
      return
    var value = st.valueOf
    let op = updateOp(st)
    if op.len > 0:
      value = Tree(tag: "infix", info: st.info,
                   kids: @[leaf(op[0..0], st.info), target, value])
    let f = d.owned(d.flatten(value, o), st.info, o)
    d.rebind(j, f, false, st.info, o)
    return
  var lists: seq[Tree] = @[]
  nestedLists(st, lists, true)
  if lists.len == 0:
    o.add st
    return
  o.add d.replaceLists(st)

proc replaceLists(d: var Derivation; t: Tree): Tree =
  if t.isLeaf: return t
  if t.tag == "stmts": return d.statements(t)
  result = Tree(tag: t.tag, info: t.info)
  for k in t.kids: result.kids.add d.replaceLists(k)

proc statements(d: var Derivation; list: Tree): Tree =
  var o: seq[Tree] = @[]
  for st in list.kids: d.statement(st, o)
  if o.len == 0: o.add discarded(list.info)
  result = Tree(tag: "stmts", info: list.info, kids: o)

proc derivedFace(r: Routine; reverse: bool): Tree =
  let body = renamed(r.body, "result", "remixResult")
  var
    d = Derivation(r: r, reverse: reverse)
    locals: seq[string] = @[]
    changed = true
    o: seq[Tree] = @[]
    code = ""

  # The variables: parameters, then locals, then the result
  for p in r.params:
    d.names.add p.name
    d.deps.add @[]
  declared(r.body, locals)
  for x in locals:
    if d.idOf(x) < 0:
      d.names.add x
      d.deps.add @[]
  d.names.add "remixResult"
  d.deps.add @[]
  let res = d.names.len - 1

  # What each depends on, to a fixed point, since loops carry dependencies
  while changed:
    changed = false
    d.dependencies(body, changed)

  # The slots of the parameters, and the result
  r.prologue(o)
  for i in 0..<r.params.len:
    let (p, n) = (r.params[i].name, $i)
    code.add "const remixAct" & n & " = " &
             (if r.params[i].fixed: "false"
              else: "differentiable(" & p & ")") & "\n"
    if r.params[i].isType:
      if reverse: code.add "let remixSlot" & n & " = remixCot" & n & "\n"
      else: code.add "let remixTS" & n & " = remixTan" & n & "\n"
    elif reverse:
      code.add "when remixAct" & n & ":\n" &
               "  let remixSlot" & n & " = remixCot" & n & "\n" &
               "else:\n" &
               "  let remixSlot" & n & " = remixNilSlot(remixIn" & n & "[])\n"
    else:
      code.add "when remixAct" & n & ":\n" &
               "  let remixTS" & n & " = remixTan" & n & "\n" &
               "elif differentiable(" & p & "):\n" &
               "  var remixZero" & n & " = zeroOf(" & p & ")\n" &
               "  let remixTS" & n & " = remixSlotOf(addr remixZero" & n &
               ")\n" &
               "else:\n" &
               "  let remixTS" & n & " = remixNilSlot(" & p & ")\n"
  let rn = $res
  if reverse:
    code.add "var remixTape = remixNewTape()\n" &
             "var remixKeep = remixNewKeep()\n" &
             "var remixBox" & rn & " = RemixBox[remixRet](value: " &
             "default(remixRet))\n" &
             "var remixCotBox" & rn & " = remixEmptyBox(remixBox" & rn &
             ".value)\n" &
             "const remixAct" & rn & " = " &
             d.activity(res, "remixBox" & rn & ".value") & "\n" &
             "template remixResult: untyped = remixBox" & rn & ".value\n"
  else:
    code.add "var remixResult = default(remixRet)\n" &
             "const remixAct" & rn & " = " &
             d.activity(res, "remixResult") & "\n" &
             "when remixAct" & rn & ":\n" &
             "  var remixTan" & rn & " = default(typeof(remixTangentOf(" &
             "remixResult)))\n"
  d.emitCode(code, r.info, r.typeHoles, o)

  # The steps, then the point and its rule
  for st in d.statements(body).kids: o.add st
  if reverse:
    code = "remixCopyInto(remixPoint, remixResult)\n" &
           "let remixFinal = remixCotBox" & rn & "\n" &
           "cotangent = proc (sigma: remixTanRet) {.closure.} =\n" &
           "  if remixFinal != nil:\n" &
           "    accumulate(remixFinal.value, sigma)\n" &
           "    for remixStep in countdown(remixTape.high, 0):\n" &
           "      remixTape[remixStep]()\n" &
           "  discard remixKeep.len\n"
  else:
    code = "remixPoint = move(remixResult)\n" &
           "when remixAct" & rn & ":\n" &
           "  tangent = move(remixTan" & rn & ")\n" &
           "else:\n" &
           "  tangent = zeroOf(remixPoint)\n"
  d.emitCode(code, r.info, r.typeHoles, o)

  if reverse: result = r.header("CotangentPass", "remixCot", true)
  else: result = r.header("TangentPass", "remixTan", true)
  result.kids[8] = Tree(tag: "stmts", info: r.info, kids: o)

include taylorfaces
include lifting
include linearize

proc smoothed(node: Tree): Tree =
  result = Tree(tag: "stmts", info: node.info)
  if node.tag != "proc" or node.kids.len < 9 or node.kids[0].text.len == 0:
    fail("smooth is a pragma of a procedure with a name", node.info)
    return
  var r = Routine(node: node, ret: node.kids[5], body: node.kids[8],
                  info: node.info)
  r.readParams()
  if r.ret.isLeaf and r.ret.text.len == 0:
    fail(r.label & ": a smooth procedure has a result", node.info)
    return
  if r.body.tag != "stmts":
    r.body = Tree(tag: "stmts", info: r.body.info, kids: @[r.body])
  let body = r.body
  r.scanRules(body, true)
  let derived = not r.forward and not r.reverse
  result.kids.add r.plainFace(derived)
  r.addTaylorFace(result)
  r.addLift(result)
  if derived:
    if isWord(r.label):
      let star = if r.node.kids[1].text.len > 0: "*" else: ""
      for st in parsed("const remixDerived" & r.label & star & " = true",
                       r.info, @[]).kids:
        result.kids.add st
    result.kids.add r.derivedFace(false)
    result.kids.add r.derivedFace(true)
  else:
    if r.forward: result.kids.add r.tangentFace()
    if r.reverse: result.kids.add r.cotangentFace()

proc applied(functor, call: Tree; which: string): Tree =
  let
    reverse = which != "remixRunTangent"
    checkpoint = which == "remixCheckpoint"
    check = which == "remixAdjointCheck"
  ## `functor.apply f(a, b)`: f's face for the functor, with the arguments
  ## found by where they are. An argument without an address, such as a
  ## constant or the value of a call, is held by the functor, and a type is
  ## passed as it is.
  if (call.tag != "call" and call.tag != "cmd") or
      call.kids[0].tag == "dot":
    fail("apply takes a call, as in reverse.apply action(u, beta)", call.info)
    return leaf(".", call.info)
  var
    holes = @[Hole(name: (if check: "remixCheck" else: "remixFunctor"),
                   tree: functor),
                  Hole(name: "remixCallee", tree: call.kids[0])]
    code = "(block:\n"
  if check:
    code.add "  var remixFunctor = newFunctor(Cotangent)\n"
  elif reverse:
    code.add "  remixBegin(remixFunctor)\n"
  var plain, pointers, slots, directions, pairs = ""
  for i in 1..<call.kids.len:
    let
      a = call.kids[i]
      n = $(i - 1)
      slot = if reverse: "remixCotangentSlot" else: "remixTangentSlot"
    holes.add Hole(name: "remixArgument" & n, tree: a)
    code.add "  when compiles(remixNilSlotOf(remixArgument" & n & ")):\n" &
             "    template remixArg" & n & ": untyped = remixArgument" & n &
             "\n" &
             "    template remixValue" & n & ": untyped = remixArgument" & n &
             "\n" &
             "    let remixRunSlot" & n & " = remixNilSlotOf(int)\n" &
             "  else:\n" &
             "    when compiles(addr remixArgument" & n & "):\n" &
             "      let remixArg" & n & " = addr remixArgument" & n & "\n" &
             "    else:\n" &
             "      let remixArg" & n & " = remixHold(remixFunctor, " &
             "remixArgument" & n & ")\n" &
             "    template remixValue" & n & ": untyped = remixArg" & n &
             "[]\n" &
             "    let remixRunSlot" & n & " = " & slot & "(remixFunctor, " &
             "remixArg" & n & ")\n"
    if check:
      # Both passes see the same arguments, even for expressions with
      # side effects. A type parameter has neither slots nor a pairing.
      code.add "  when compiles(remixNilSlotOf(remixArgument" & n & ")):\n" &
        "    let remixDir" & n & " = remixNilSlotOf(int)\n" &
        "  else:\n" &
        "    let remixDir" & n & " = remixTangentSlot(" &
        "remixDirections(remixCheck), remixArg" & n & ")\n"
      directions.add ", remixDir" & n
      pairs.add "  when not compiles(remixNilSlotOf(remixArgument" &
        n & ")):\n" &
        "    remixRhs += remixInputPair(remixCheck, remixFunctor, " &
        "remixSeen, remixArg" & n & ")\n"
    if i > 1: plain.add ", "
    plain.add "remixValue" & n
    pointers.add ", remixArg" & n
    slots.add ", remixRunSlot" & n
  code.add "  var remixPoint = default(typeof(remixCallee(" & plain & ")))\n"
  if check:
    code.add "  var remixOther = default(typeof(remixPoint))\n" &
      "  var remixAlong = default(typeof(remixTangentOf(remixPoint)))\n" &
      "  remixCallee(TangentPass(), remixPoint, remixAlong" &
      pointers & directions & ")\n" &
      "  var remixBack = remixNoBack(remixOther)\n" &
      "  remixCallee(CotangentPass(), remixOther, remixBack" &
      pointers & slots & ")\n" &
      "  remixRecord(remixFunctor, remixBack)\n" &
      "  let remixLhs = remixOutputPair(remixCheck, remixFunctor, " &
      "remixAlong)\n  var remixRhs = 0.0\n" &
      "  var remixSeen: seq[pointer] = @[]\n" & pairs &
      "  remixReport(remixLhs, remixRhs))"
  elif checkpoint:
    # Only the arguments and cotangent slots survive the forward pass.
    # Rebuild and consume the pullback inside the deferred procedure.
    code.add "  remixPoint = remixCallee(" & plain & ")\n" &
      "  type RemixSeed = typeof(remixTangentOf(remixPoint))\n" &
      "  let remixLater = proc (seed: RemixSeed) {.closure.} =\n" &
      "    var value = default(typeof(remixPoint))\n" &
      "    var back = remixNoBack(value)\n" &
      "    remixCallee(CotangentPass(), value, back" & pointers & slots &
      ")\n    back(seed)\n" &
      "  remixRecord(remixFunctor, remixLater)\n" &
      "  remixPoint)\n"
  elif reverse:
    code.add "  var remixBack = remixNoBack(remixPoint)\n" &
             "  remixCallee(CotangentPass(), remixPoint, remixBack" &
             pointers & slots & ")\n" &
             "  remixRecord(remixFunctor, remixBack)\n" &
             "  remixPoint)\n"
  else:
    code.add "  var remixTangent = default(typeof(remixTangentOf(" &
             "remixPoint)))\n" &
             "  remixCallee(TangentPass(), remixPoint, remixTangent" &
             pointers & slots & ")\n" &
             "  (remixPoint, remixTangent))\n"
  result = expression(code, call.info, holes)

proc shown(t: Tree; depth: int; o: var string) =
  ## Readable output for REMIX_SMOOTH_DUMP
  o.add "\n"
  for i in 0..<depth: o.add "  "
  if t.tag.len > 0:
    o.add "(" & t.tag
    for k in t.kids: shown(k, depth + 1, o)
    o.add ")"
  elif t.name.len > 0: o.add t.name
  else:
    case t.atom.kind
    of Ident, Symbol: o.add t.text
    of IntLit: o.add $t.atom.intValue
    of FloatLit: o.add $t.atom.floatValue
    of StrLit: o.add "\"" & t.atom.stringValue & "\""
    else: o.add "?"

proc main() =
  let
    input = loadPluginInput()
    which = pluginName(input)
  var
    args = callArgs(input)
    tree: Tree
  if which == "smooth":
    var routine = load(args)
    if routine.tag == "stmts" and routine.kids.len == 1:
      routine = routine.kids[0]
    tree = smoothed(routine)
  elif which == "remixLinearize":
    tree = linearized(load(args))
  elif which == "remixLift" or which == "remixBuildLift":
    tree = lifted(which, args)
  elif which == "remixHigher" or which == "remixSeries":
    let functor = load(args)
    skip args
    tree = higherCall(functor, load(args), which == "remixSeries")
  else:
    let functor = load(args)
    skip args
    tree = applied(functor, load(args), which)
  let dump = getEnv("REMIX_SMOOTH_DUMP")
  if dump.len > 0:
    var o = ""
    shown(tree, 0, o)
    var f: File
    if open(f, dump, fmAppend):
      f.write o & "\n"
      f.close()
  if failed: saveTree errorTree(failure, failureInfo)
  else:
    var o = createTree()
    o.emit tree
    saveTree o

main()
