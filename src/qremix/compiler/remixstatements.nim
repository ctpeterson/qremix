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
##
## An if or a case whose conditions are fields or packed words is data
## parallel: each site takes its values from the branch that holds there, as
## with Grid's where (https://github.com/paboyle/Grid). See ATTRIBUTION.md.

import plugins

import std/strutils

const
  Updates = ["+=", "-=", "*=", "/="]
  Valued = ["block", "elif", "else", "of", "expr", "try", "except",
            "finally"]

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
  operatorName(op) in ["+", "-", "*", "/", "adj", "conj", "trace",
                       "remixChoose", "<", "<=", "==", "!=", ">", ">=", "and",
                       "or", "xor", "not", "mod", "div"]

proc simpleTarget(n: NifCursor): bool =
  if n.kind in {Ident, Symbol}: return true
  if n.exprKind != DotX: return false
  var a = firstChild(n)
  if not simpleTarget(a): return false
  skip a
  a.kind in {Ident, Symbol}

proc element(n: NifCursor): bool =
  ## Part of a variable, such as v[n] or v[n][i, j]
  if n.exprKind != AtX: return false
  var root = n
  while root.exprKind == AtX: root = firstChild(root)
  simpleTarget(root)

proc elementUpdate(n: NifCursor): bool =
  if n.exprKind != InfixX: return false
  var c = firstChild(n)
  if operatorName(c) notin Updates: return false
  skip c
  element(c)

proc flatShift(n: NifCursor): bool =
  ## A flat stencil selector in n -> s[k]. Families use s.name[k].
  if n.exprKind != InfixX: return false
  var c = firstChild(n)
  if operatorName(c) != "->": return false
  skip c
  skip c
  c.exprKind == AtX and firstChild(c).kind in {Ident, Symbol}

proc hasElementUpdate(n: NifCursor): bool =
  if elementUpdate(n) or flatShift(n): return true
  if n.kind == TagLit:
    var c = firstChild(n)
    while c.hasMore:
      if hasElementUpdate(c): return true
      skip c
  false

proc pure(n: NifCursor): bool =
  ## Whether an index can be evaluated twice
  case n.kind
  of Ident, Symbol, IntLit, UIntLit, CharLit: return true
  else: discard
  if n.exprKind notin {DotX, ParX, AtX, InfixX, PrefixX}: return false
  var c = firstChild(n)
  if n.exprKind in {InfixX, PrefixX}:
    if operatorName(c) notin ["+", "-", "*", "div", "mod", "and", "or", "xor",
                              "not", "shl", "shr"]:
      return false
    skip c
  while c.hasMore:
    if not pure(c): return false
    skip c
  true

proc holdIndices(o: var NifBuilder; n: NifCursor; held: var int) =
  ## Evaluate an element's other indices first.
  if n.exprKind != AtX: return
  var c = firstChild(n)
  holdIndices(o, c, held)
  skip c
  while c.hasMore:
    if not pure(c):
      o.openTree("let", c.info)
      o.addIdent "remixIndex" & $held
      for i in 0..<3: o.addDotToken()
      o.addSubtree c
      o.closeTree()
      inc held
    skip c

proc addElement(o: var NifBuilder; n: NifCursor; held: var int) =
  if n.exprKind != AtX:
    o.addSubtree n
    return
  o.openTree(n.tagId, n.info)
  var c = firstChild(n)
  addElement(o, c, held)
  skip c
  while c.hasMore:
    if pure(c): o.addSubtree c
    else:
      o.addIdent "remixIndex" & $held
      inc held
    skip c
  o.closeTree()

# An if or a case is data parallel where its conditions or its selector are
# fields or packed words: every branch is computed at every site, and each site
# takes its values from the branch that holds there. Types are not known here,
# so each if and case is emitted twice under a when: as it is written, for
# bools and single values, and lowered, for fields and words. The lowering runs
# the statements of each branch in order, as the branch would run, and names
# each value that it computes with a let. Each target takes the value of the
# branch that holds through remixChoose, and is assigned once every value is
# computed. A let that is read once is put where it is read, so that an if on
# fields is one loop over sites.

type
  Pass = object
    ## The module of the library's templates, the names made so far, and the
    ## depth in procedures, whose ifs and cases are left as they are
    module: string
    names: int
    routines: int

  Value = object
    ## A value of the lowering: a let, or a name as it is written
    name: string
    tree: NifCursor

  Binding = object
    ## What a branch has given a target or a let so far. wholes are the keys
    ## of what a target is a part of, such as v[n] and v for v[n][0].
    key: string
    value: Value
    target: bool
    wholes: seq[string]

  Lowering = object
    ## The lets of the values that an if or a case computes, its targets as
    ## they are first spelled, and what is wrong with it
    lets: NifBuilder
    keys: seq[string]
    targets: seq[NifCursor]
    error: string
    at: NifCursor

const
  OnMasks = "an if or a case on fields or masks "
  OnlyStores = "the branches of an if or a case on fields or masks " &
    "assign values, update them and have lets, and nothing else"
  OnlyValues = "the branches of an if or a case on fields or masks that " &
    "has a value have lets and then the value, and nothing else"
  OneName = "the lets in the branches of an if or a case on fields or " &
    "masks have one name and a value"
  Computed = "remixValue"

proc fresh(p: var Pass; prefix: string): string =
  result = prefix & $p.names
  inc p.names

proc key(n: NifCursor): string =
  ## Text that is the same for the same tree
  case n.kind
  of Ident: n.identText
  of Symbol: n.symId.symBasename
  of IntLit: $n.intValue
  of UIntLit: $n.uintValue & "u"
  of FloatLit: $n.floatValue
  of StrLit: "\"" & n.stringValue & "\""
  of DotToken: "."
  of TagLit:
    var
      text = "(" & n.tagText
      c = firstChild(n)
    while c.hasMore:
      text.add " "
      text.add key(c)
      skip c
    text & ")"
  else: "?"

proc spelling(n: NifCursor): string =
  ## A target as it is written, for messages
  case n.exprKind
  of AtX:
    var c = firstChild(n)
    result = spelling(c) & "["
    skip c
    var first = true
    while c.hasMore:
      if not first: result.add ", "
      result.add spelling(c)
      first = false
      skip c
    result.add "]"
  of DotX:
    var c = firstChild(n)
    result = spelling(c) & "."
    skip c
    result.add spelling(c)
  else:
    result = case n.kind
      of Ident, Symbol: operatorName(n)
      of IntLit: $n.intValue
      else: "..."

proc rootOf(n: NifCursor): NifCursor =
  ## The variable of a target, such as v of v[n][i] or of v.x
  result = n
  while result.exprKind in {AtX, DotX}: result = firstChild(result)

proc addNames(n: NifCursor; names: var seq[string]) =
  ## The names that a tree has, other than those of fields
  case n.kind
  of Ident, Symbol: names.add operatorName(n)
  of TagLit:
    var c = firstChild(n)
    if n.exprKind == DotX:
      addNames(c, names)
      return
    while c.hasMore:
      addNames(c, names)
      skip c
  else: discard

proc branching(n: NifCursor): bool =
  ## Whether a tree is an if or a case
  n.kind == TagLit and n.tagText in ["if", "case"]

proc hasBranching(n: NifCursor): bool =
  if branching(n): return true
  if n.kind == TagLit:
    var c = firstChild(n)
    while c.hasMore:
      if hasBranching(c): return true
      skip c
  false

proc branchesOf(n: NifCursor): NifCursor =
  ## The first branch of an if or a case
  result = firstChild(n)
  if n.tagText == "case": skip result

proc bodyOf(branch: NifCursor): NifCursor =
  result = firstChild(branch)
  if branch.otherKind != ElseU: skip result

proc hasElse(n: NifCursor): bool =
  var c = branchesOf(n)
  while c.hasMore:
    if c.otherKind == ElseU: return true
    skip c
  false

proc dispatched(n: NifCursor): bool =
  ## Whether a when is one made here, which chooses between an if or a case
  ## as it is written and with masks
  if n.kind != TagLit or n.stmtKind != WhenS: return false
  var t = firstChild(firstChild(n))
  while t.exprKind == InfixX and operatorName(firstChild(t)) == "and":
    t = firstChild(t)
    skip t
  t.exprKind == CallX and operatorName(firstChild(t)) == "remixPlain"

proc routine(n: NifCursor): bool =
  n.stmtKind in {ProcS, FuncS, IteratorS, ConverterS, MethodS, MacroS,
                 TemplateS}

proc update(n: NifCursor): bool =
  ## Whether a statement is x += y or another update
  n.exprKind == InfixX and operatorName(firstChild(n)) in Updates

proc addLet(o: var NifBuilder; name: string; info: LineInfo) =
  ## Opens a let of that name, for its value.
  o.openTree("let", info)
  o.addIdent name
  o.addEmptyNode3()

proc addError(o: var NifBuilder; message: string; at: NifCursor) =
  ## An error where masks are chosen. Bools never see it.
  o.addTree errorTree(message, at)

proc partOf(a, b: NifCursor): bool =
  ## Whether b is a part of a, such as v[n][0] of v[n]
  let whole = key(a)
  var t = b
  while t.exprKind in {AtX, DotX}:
    t = firstChild(t)
    if key(t) == whole: return true
  false

proc addBound(o: var NifBuilder; v: Value) =
  if v.name.len > 0: o.addIdent v.name
  else: o.addSubtree v.tree

proc lastChild(n: NifCursor): NifCursor =
  var c = firstChild(n)
  result = c
  while c.hasMore:
    result = c
    skip c

proc bindingOf(env: seq[Binding]; key: string): int =
  ## The latest binding of a key, or -1
  for i in countdown(env.high, 0):
    if env[i].key == key: return i
  -1

proc wholesOf(target: NifCursor): seq[string] =
  ## The keys of what a target is a part of
  result = @[]
  var t = target
  while t.exprKind in {AtX, DotX}:
    t = firstChild(t)
    result.add key(t)

proc partAssigned(env: seq[Binding]; key: string): bool =
  ## Whether a branch has assigned a part of what key spells
  for b in env:
    if b.target and key in b.wholes: return true
  false

proc addIndexNames(target: NifCursor; names: var seq[string]) =
  ## The names that the indices of a target read
  var t = target
  while t.exprKind in {AtX, DotX}:
    var index = firstChild(t)
    skip index
    if t.exprKind == AtX:
      while index.hasMore:
        addNames(index, names)
        skip index
    t = firstChild(t)

proc fail(l: var Lowering; message: string; at: NifCursor) =
  if l.error.len == 0:
    l.error = message
    l.at = at

proc kept(n: NifCursor): int =
  ## The child that a read leaves as it is: the field of a dot and the name
  ## of a named argument
  if n.exprKind == DotX: 1
  elif n.tagText == "kv": 0
  else: -1

proc partRead(n: NifCursor; env: seq[Binding]; at: var NifCursor): bool =
  ## Whether n reads what its branch has assigned a part of, which it cannot
  ## compose
  if n.kind in {Ident, Symbol} or n.exprKind in {AtX, DotX}:
    let k = key(n)
    if env.bindingOf(k) >= 0: return false
    if env.partAssigned(k):
      at = n
      return true
  if n.kind != TagLit: return false
  var
    c = firstChild(n)
    i = 0
  while c.hasMore:
    if i != kept(n) and partRead(c, env, at): return true
    inc i
    skip c
  false

proc checkRead(l: var Lowering; n: NifCursor; env: seq[Binding]) =
  var at = n
  if partRead(n, env, at):
    l.fail(OnMasks & "reads " & spelling(at) & " after assigning a part " &
           "of it", at)

proc addRead(o: var NifBuilder; n: NifCursor; env: seq[Binding]) =
  ## n as a branch reads it: with what the branch has given its targets and
  ## lets so far
  if n.kind in {Ident, Symbol} or n.exprKind in {AtX, DotX}:
    let i = env.bindingOf(key(n))
    if i >= 0:
      o.addBound(env[i].value)
      return
  if n.kind != TagLit:
    o.addSubtree n
    return
  var
    c = firstChild(n)
    i = 0
  o.openTree(n.tagId, n.info)
  while c.hasMore:
    if i == kept(n): o.addSubtree c
    else: o.addRead(c, env)
    inc i
    skip c
  o.closeTree()

proc bound(
  l: var Lowering;
  p: var Pass;
  n: NifCursor;
  env: seq[Binding]
): Value =
  ## A value that a branch computes from what it has assigned so far. A name
  ## needs no let of its own.
  if n.kind in {Ident, Symbol}:
    let i = env.bindingOf(key(n))
    if i >= 0: return env[i].value
    if not env.partAssigned(key(n)): return Value(name: "", tree: n)
  l.checkRead(n, env)
  result = Value(name: p.fresh(Computed), tree: n)
  l.lets.addLet(result.name, n.info)
  l.lets.addRead(n, env)
  l.lets.closeTree()

# Conditions

proc ranged(n: NifCursor): bool =
  n.exprKind == InfixX and operatorName(firstChild(n)) in ["..", "..<"]

proc addTest(o: var NifBuilder; test: NifCursor; selector: Value) =
  ## The condition of a value or a range of an `of`. A case of a mask has
  ## `of true` and `of false`.
  let spelled = if test.kind in {Ident, Symbol}: operatorName(test) else: ""
  if spelled == "true":
    o.addBound(selector)
  elif spelled == "false":
    o.openTree("prefix", test.info)
    o.addIdent "not"
    o.addBound(selector)
    o.closeTree()
  elif not ranged(test):
    o.openTree("infix", test.info)
    o.addIdent "=="
    o.addBound(selector)
    o.addSubtree test
    o.closeTree()
  else:
    var c = firstChild(test)
    let upper = if operatorName(c) == "..": "<=" else: "<"
    skip c
    let low = c
    skip c
    o.openTree("infix", test.info)
    o.addIdent "and"
    o.openTree("infix", test.info)
    o.addIdent "<="
    o.addSubtree low
    o.addBound(selector)
    o.closeTree()
    o.openTree("infix", test.info)
    o.addIdent upper
    o.addBound(selector)
    o.addSubtree c
    o.closeTree()
    o.closeTree()

proc ofCondition(
  l: var Lowering;
  p: var Pass;
  test: NifCursor;
  selector: Value
): Value =
  ## A let of the condition of an `of`, which holds where one of its values
  ## does
  var
    count = 0
    c = firstChild(test)
  while c.hasMore:
    inc count
    skip c
  result = Value(name: p.fresh(Computed), tree: test)
  l.lets.addLet(result.name, test.info)
  for i in 1..<count:
    l.lets.openTree("infix", test.info)
    l.lets.addIdent "or"
  c = firstChild(test)
  var i = 0
  while c.hasMore:
    l.lets.addTest(c, selector)
    if i > 0: l.lets.closeTree()
    inc i
    skip c
  l.lets.closeTree()

proc exhaustive(n: NifCursor): bool =
  ## Whether a case without an else has `of true` and `of false`, as a case
  ## of a mask can
  if n.tagText != "case" or hasElse(n): return false
  var
    truth = false
    falsity = false
    c = branchesOf(n)
  while c.hasMore:
    if c.otherKind == OfU:
      var label = firstChild(firstChild(c))
      while label.hasMore:
        if label.kind in {Ident, Symbol}:
          if operatorName(label) == "true": truth = true
          elif operatorName(label) == "false": falsity = true
        skip label
    skip c
  truth and falsity

proc addChoice(
  l: var Lowering;
  p: var Pass;
  n: NifCursor;
  conditions, values: seq[Value]
): Value =
  ## The value of the branch that holds: a let of a chain of remixChoose. The
  ## last value is taken where no condition holds, and its own is not read.
  if values.len == 1: return values[0]
  result = Value(name: p.fresh(Computed), tree: n)
  l.lets.addLet(result.name, n.info)
  for i in 0..<values.len - 1:
    l.lets.openTree("call", n.info)
    l.lets.addIdent "remixChoose"
    l.lets.addBound(conditions[i])
    l.lets.addBound(values[i])
  l.lets.addBound(values[^1])
  for i in 0..<values.len - 1: l.lets.closeTree()
  l.lets.closeTree()

# The statements of branches, in order

proc evalChoice(
  l: var Lowering;
  p: var Pass;
  n: NifCursor;
  env: var seq[Binding];
  value: bool
): Value

proc store(
  l: var Lowering;
  p: var Pass;
  n: NifCursor;
  env: var seq[Binding]
) =
  ## An assignment or an update in a branch. What it gives its target is what
  ## the later statements of the branch read.
  var
    c = firstChild(n)
    operator = ""
  if update(n):
    operator = operatorName(c)[0..0]
    skip c
  let target = c
  skip c
  if not (simpleTarget(target) or element(target)):
    l.fail(OnMasks & "assigns variables and their elements", n)
    return
  var indices: seq[string] = @[]
  addIndexNames(target, indices)
  for x in indices:
    if env.bindingOf(x) >= 0:
      l.fail(OnMasks & "assigns " & spelling(target) & " at an index " &
             "that its branch computes", n)
      return
  let
    k = key(target)
    wholes = wholesOf(target)
  for b in env:
    if b.target and (k in b.wholes or b.key in wholes):
      l.fail(OnMasks & "assigns " & spelling(target) & " and what it is a " &
             "part of, or a part of it", n)
      return

  var given: Value
  if operator.len == 0: given = l.bound(p, c, env)
  else:
    l.checkRead(target, env)
    l.checkRead(c, env)
    given = Value(name: p.fresh(Computed), tree: n)
    l.lets.addLet(given.name, n.info)
    l.lets.openTree("infix", n.info)
    l.lets.addIdent operator
    l.lets.addRead(target, env)
    l.lets.addRead(c, env)
    l.lets.closeTree()
    l.lets.closeTree()
  env.add Binding(key: k, value: given, target: true, wholes: wholes)
  if k notin l.keys:
    l.keys.add k
    l.targets.add target

proc evalStatement(
  l: var Lowering;
  p: var Pass;
  c: NifCursor;
  env: var seq[Binding];
  value: bool
) =
  ## A statement of a branch, before its value if it has one
  if c.stmtKind in {LetS, VarS, ConstS}:
    let d = asLocal(c)
    if d.name.kind != Ident or d.val.kind == DotToken:
      l.fail(OneName, c)
      return
    let v = l.bound(p, d.val, env)
    env.add Binding(key: d.name.identText, value: v, target: false,
                    wholes: @[])
  elif c.stmtKind == DiscardS and firstChild(c).kind == DotToken: discard
  elif value: l.fail(OnlyValues, c)
  elif c.stmtKind == AsgnS or update(c): l.store(p, c, env)
  elif branching(c): discard l.evalChoice(p, c, env, false)
  else: l.fail(OnlyStores, c)

proc evalBody(
  l: var Lowering;
  p: var Pass;
  body: NifCursor;
  env: var seq[Binding];
  value: bool
): Value =
  ## Runs the statements of a branch in order. With value, the last is the
  ## value of the branch, which it returns.
  result = Value()
  if body.stmtKind != StmtsS:
    if not value: l.evalStatement(p, body, env, false)
    elif branching(body): result = l.evalChoice(p, body, env, true)
    else: result = l.bound(p, body, env)
    return
  var
    count = 0
    c = firstChild(body)
  while c.hasMore:
    inc count
    skip c
  if value and count == 0:
    l.fail(OnlyValues, body)
    return
  c = firstChild(body)
  var i = 0
  while c.hasMore and l.error.len == 0:
    inc i
    if value and i == count:
      if branching(c): return l.evalChoice(p, c, env, true)
      return l.bound(p, c, env)
    l.evalStatement(p, c, env, value)
    skip c

proc evalChoice(
  l: var Lowering;
  p: var Pass;
  n: NifCursor;
  env: var seq[Binding];
  value: bool
): Value =
  ## Lowers an if or a case of a branch, which gives the targets in env the
  ## values that it chooses. With value, it is an expression, whose value it
  ## returns.
  result = Value()
  var selector = Value()
  if n.tagText == "case": selector = l.bound(p, firstChild(n), env)
  let total = exhaustive(n)
  var
    count = 0
    c = branchesOf(n)
  while c.hasMore:
    inc count
    skip c

  # Each branch runs from the values before the if or the case.
  var
    conditions: seq[Value] = @[]
    values: seq[Value] = @[]
    ends: seq[seq[Binding]] = @[]
    fallback = false
    i = 0
  c = branchesOf(n)
  while c.hasMore and l.error.len == 0:
    inc i
    fallback = c.otherKind == ElseU or (total and i == count)
    if fallback: conditions.add Value()
    elif c.otherKind == ElifU:
      conditions.add l.bound(p, firstChild(c), env)
    else: conditions.add l.ofCondition(p, firstChild(c), selector)
    var arm = env
    values.add l.evalBody(p, bodyOf(c), arm, value)
    ends.add arm
    skip c
  if l.error.len > 0: return
  if value:
    if not fallback:
      l.fail(OnMasks & "that has a value needs an else", n)
      return
    return l.addChoice(p, n, conditions, values)

  # Each target that a branch assigns takes the value of the branch that
  # holds, or keeps its value where none does.
  let start = env.len
  var keys: seq[string] = @[]
  for arm in ends:
    for j in start..<arm.len:
      if arm[j].target and arm[j].key notin keys: keys.add arm[j].key
  for k in keys:
    let b = env.bindingOf(k)
    var
      before = Value(name: "", tree: l.targets[l.keys.find(k)])
      picked: seq[Value] = @[]
      wholes: seq[string] = @[]
      choices = conditions
    if b >= 0: before = env[b].value
    for arm in ends:
      let a = arm.bindingOf(k)
      if a >= start:
        picked.add arm[a].value
        wholes = arm[a].wholes
      else: picked.add before
    if not fallback:
      choices.add Value()
      picked.add before
    let v = l.addChoice(p, n, choices, picked)
    env.add Binding(key: k, value: v, target: true, wholes: wholes)

proc checkParts(l: var Lowering) =
  ## Branches that assign a target and a part of it
  let targets = l.targets
  for a in targets:
    for b in targets:
      if key(a) != key(b) and partOf(a, b):
        l.fail(OnMasks & "assigns " & spelling(a) & " and a part of it", b)

proc lowering(n: NifCursor): Lowering =
  result = Lowering(
    lets: createTree(),
    keys: @[],
    targets: @[],
    error: "",
    at: n
  )
  result.lets.openTree("stmts", n.info)

# The lets of a lowering that are read once are put where they are read. The
# rest are computed first, in order. A target that a later assignment reads is
# assigned after every value is computed.

type Inliner = object
  names: seq[string]
  values: seq[NifCursor]
  reads: seq[int]

proc computed(n: NifCursor): bool =
  ## Whether a statement is a let of a value of the lowering
  if n.stmtKind != LetS: return false
  let name = firstChild(n)
  name.kind == Ident and name.identText.startsWith(Computed)

proc countReads(inl: var Inliner; n: NifCursor) =
  case n.kind
  of Ident:
    let i = inl.names.find(n.identText)
    if i >= 0: inc inl.reads[i]
  of TagLit:
    var c = firstChild(n)
    if computed(n): skip c
    while c.hasMore:
      inl.countReads(c)
      skip c
  else: discard

proc inliner(lowered: NifCursor): Inliner =
  result = Inliner(names: @[], values: @[], reads: @[])
  var c = firstChild(lowered)
  while c.hasMore:
    if computed(c):
      result.names.add firstChild(c).identText
      result.values.add asLocal(c).val
      result.reads.add 0
    skip c
  result.countReads(lowered)

proc inlined(inl: Inliner; name: string): int =
  ## The let of that name if it is read once, or -1
  let i = inl.names.find(name)
  if i >= 0 and inl.reads[i] == 1: i
  else: -1

proc addInlined(o: var NifBuilder; inl: Inliner; n: NifCursor) =
  case n.kind
  of Ident:
    let i = inl.inlined(n.identText)
    if i >= 0: o.addInlined(inl, inl.values[i])
    else: o.addSubtree n
  of TagLit:
    var c = firstChild(n)
    o.openTree(n.tagId, n.info)
    while c.hasMore:
      o.addInlined(inl, c)
      skip c
    o.closeTree()
  else: o.addSubtree n

proc addInlinedNames(inl: Inliner; n: NifCursor; names: var seq[string]) =
  ## The names that n reads, with the lets that are read once in place
  case n.kind
  of Ident:
    let i = inl.inlined(n.identText)
    if i >= 0: inl.addInlinedNames(inl.values[i], names)
    else: names.add n.identText
  of Symbol: names.add operatorName(n)
  of TagLit:
    var
      c = firstChild(n)
      j = 0
    while c.hasMore:
      if not (n.exprKind == DotX and j == 1): inl.addInlinedNames(c, names)
      inc j
      skip c
  else: discard

proc hasKept(inl: Inliner): bool =
  for r in inl.reads:
    if r != 1: return true
  false

proc addKept(o: var NifBuilder; inl: Inliner; lowered: NifCursor) =
  ## The lets that are not read once, in order
  var c = firstChild(lowered)
  while c.hasMore:
    if computed(c) and inl.inlined(firstChild(c).identText) < 0:
      var d = firstChild(c)
      o.openTree(c.tagId, c.info)
      for i in 0..<4: o.takeTree d
      o.addInlined(inl, d)
      o.closeTree()
    skip c

proc addStores(
  o: var NifBuilder;
  inl: Inliner;
  lowered: NifCursor;
  p: var Pass
) =
  ## The assignments of the targets
  var
    stores: seq[NifCursor] = @[]
    roots: seq[string] = @[]
    reads: seq[seq[string]] = @[]
    c = firstChild(lowered)
  while c.hasMore:
    if c.stmtKind == AsgnS:
      let target = firstChild(c)
      var
        value = target
        names: seq[string] = @[]
      skip value
      addIndexNames(target, names)
      inl.addInlinedNames(value, names)
      stores.add c
      roots.add operatorName(rootOf(target))
      reads.add names
    skip c
  var held: seq[string] = @[]
  for i in 0..<stores.len:
    var hold = false
    for j in i + 1..<stores.len:
      if roots[i] in reads[j]: hold = true
    held.add(if hold: p.fresh("remixNew") else: "")
  for i in 0..<stores.len:
    let target = firstChild(stores[i])
    var value = target
    skip value
    if held[i].len > 0: o.addLet(held[i], target.info)
    else:
      o.openTree("asgn", target.info)
      o.addSubtree target
    o.addInlined(inl, value)
    o.closeTree()
  for i in 0..<stores.len:
    if held[i].len > 0:
      let target = firstChild(stores[i])
      o.openTree("asgn", target.info)
      o.addSubtree target
      o.addIdent held[i]
      o.closeTree()

# Both ways, under a when

proc addStatements(o: var NifBuilder; n: NifCursor; p: var Pass; used: bool)

proc transform(o: var NifBuilder; n: NifCursor; p: var Pass; keep = false)

proc addPlainTest(o: var NifBuilder; n: NifCursor; p: var Pass) =
  ## Whether the selector and the conditions of an if or a case are single
  ## values, rather than one for each site
  var tests: seq[NifCursor] = @[]
  if n.tagText == "case": tests.add firstChild(n)
  var c = branchesOf(n)
  while c.hasMore:
    if c.otherKind == ElifU: tests.add firstChild(c)
    skip c
  for i in 1..<tests.len:
    o.openTree("infix", n.info)
    o.addIdent "and"
  for i in 0..<tests.len:
    o.openTree("call", tests[i].info)
    o.addSymUse "remixPlain.0." & p.module, tests[i].info
    o.addStatements(tests[i], p, true)
    o.closeTree()
    if i > 0: o.closeTree()

proc addLabels(o: var NifBuilder; labels: NifCursor) =
  ## The values of an `of` as Nimony's case takes them, with ranges that
  ## include their ends: `a..<b` is `a..pred(b)`.
  o.openTree(labels.tagId, labels.info)
  var c = firstChild(labels)
  while c.hasMore:
    if ranged(c) and operatorName(firstChild(c)) == "..<":
      var part = firstChild(c)
      skip part
      o.openTree("infix", c.info)
      o.addIdent ".."
      o.addSubtree part
      skip part
      o.openTree("call", c.info)
      o.addIdent "pred"
      o.addSubtree part
      o.closeTree()
      o.closeTree()
    else: o.addSubtree c
    skip c
  o.closeTree()

proc addWritten(
  o: var NifBuilder;
  n: NifCursor;
  p: var Pass;
  used, context: bool
) =
  ## An if or a case as it is written, with what is in it lowered. The elif
  ## branches of a case are those of an if in its else, which Nimony asks for,
  ## and its ranges include their ends.
  var
    c = firstChild(n)
    inner = false
  o.openTree(n.tagId, n.info)
  if n.tagText == "case":
    o.addStatements(c, p, true)
    skip c
  while c.hasMore:
    if n.tagText == "case" and c.otherKind == ElifU and not inner:
      inner = true
      o.openTree("else", c.info)
      o.openTree("stmts", c.info)
      o.openTree("if", c.info)
    var part = firstChild(c)
    o.openTree(c.tagId, c.info)
    if c.otherKind == OfU:
      o.addLabels(part)
      skip part
    elif c.otherKind == ElifU:
      o.addStatements(part, p, true)
      skip part
    if used or not context: o.addStatements(part, p, used)
    else: o.transform(part, p)
    o.closeTree()
    skip c
  if inner:
    for i in 0..<3: o.closeTree()
  o.closeTree()

proc openDispatch(o: var NifBuilder; n: NifCursor; p: var Pass) =
  ## Opens a when, whose first branch is for single values.
  o.openTree("when", n.info)
  o.openTree("elif", n.info)
  o.addPlainTest(n, p)
  o.openTree("stmts", n.info)

proc elseDispatch(o: var NifBuilder; n: NifCursor) =
  ## Closes the branch for single values and opens that for masks.
  o.closeTree()
  o.closeTree()
  o.openTree("else", n.info)
  o.openTree("stmts", n.info)

proc closeDispatch(o: var NifBuilder) =
  for i in 0..<3: o.closeTree()

proc addMaskedValue(o: var NifBuilder; n: NifCursor; p: var Pass) =
  ## An if or a case with a value, with masks
  var
    l = lowering(n)
    env: seq[Binding] = @[]
  let v = l.evalChoice(p, n, env, true)
  if l.error.len > 0:
    o.addError(l.error, l.at)
    return
  l.lets.addBound(v)
  l.lets.closeTree()
  let
    lowered = snapshot(l.lets)
    inl = inliner(lowered)
  var chain = createTree()
  if inl.hasKept:
    chain.openTree("block", n.info)
    chain.addDotToken()
    chain.openTree("stmts", n.info)
    chain.addKept(inl, lowered)
    chain.addInlined(inl, lastChild(lowered))
    chain.closeTree()
    chain.closeTree()
  else: chain.addInlined(inl, lastChild(lowered))
  let c = snapshot(chain)
  o.addStatements(c, p, true)

proc addValueDispatch(o: var NifBuilder; n: NifCursor; p: var Pass) =
  o.openDispatch(n, p)
  o.addWritten(n, p, true, false)
  o.elseDispatch(n)
  o.addMaskedValue(n, p)
  o.closeDispatch()

proc addStatementDispatch(
  o: var NifBuilder;
  n: NifCursor;
  p: var Pass;
  context: bool
) =
  ## An if or a case of statements. With masks, its branches assign.
  o.openDispatch(n, p)
  o.addWritten(n, p, false, context)
  o.elseDispatch(n)

  var
    l = lowering(n)
    env: seq[Binding] = @[]
  discard l.evalChoice(p, n, env, false)
  l.checkParts()
  if l.error.len > 0: o.addError(l.error, l.at)
  else:
    for i in 0..<l.keys.len:
      l.lets.openTree("asgn", n.info)
      l.lets.addSubtree l.targets[i]
      l.lets.addBound(env[env.bindingOf(l.keys[i])].value)
      l.lets.closeTree()
    l.lets.closeTree()
    let
      lowered = snapshot(l.lets)
      inl = inliner(lowered)
    var masked = createTree()
    masked.openTree("block", n.info)
    masked.addDotToken()
    masked.openTree("stmts", n.info)
    masked.addKept(inl, lowered)
    masked.addStores(inl, lowered, p)
    masked.closeTree()
    masked.closeTree()
    let c = snapshot(masked)
    if context: o.transform(c, p)
    else: o.addStatements(c, p, false)
  o.closeDispatch()

proc addValue(o: var NifBuilder; n: NifCursor; p: var Pass; keep: bool) =
  ## A value. keep leaves an if or a case at its root as it is written.
  if keep and branching(n): o.addWritten(n, p, true, false)
  else: o.addStatements(n, p, true)

proc addChosenStatement(o: var NifBuilder; n: NifCursor; p: var Pass) =
  ## x = if ... or let x = case ... among the statements of a context: as it
  ## is written, or with masks, which the expression plugin fuses
  let init = n.stmtKind != AsgnS
  var rhs = firstChild(n)
  if init: rhs = asLocal(n).val
  else: skip rhs
  o.openDispatch(rhs, p)
  o.transform(n, p, keep = true)
  o.elseDispatch(rhs)
  var
    l = lowering(rhs)
    env: seq[Binding] = @[]
  let v = l.evalChoice(p, rhs, env, true)
  if l.error.len > 0: o.addError(l.error, l.at)
  else:
    l.lets.addBound(v)
    l.lets.closeTree()
    let
      lowered = snapshot(l.lets)
      inl = inliner(lowered)
    var chosen = createTree()
    chosen.openTree("stmts", n.info)
    chosen.addKept(inl, lowered)
    var d = firstChild(n)
    chosen.openTree(n.tagId, n.info)
    for i in 0..<(if init: 4 else: 1): chosen.takeTree d
    chosen.addInlined(inl, lastChild(lowered))
    chosen.closeTree()
    chosen.closeTree()
    let c = snapshot(chosen)
    o.transform(c, p)
  o.closeDispatch()

proc updateElement(o: var NifBuilder; n: NifCursor; p: var Pass) =
  ## The elements of views are read and written by procedures, and are not
  ## variables that an operator could change. For them a += b is a = a + b.
  var target = firstChild(n)
  let operator = operatorName(target)
  skip target
  var rhs = target
  skip rhs

  template emitTarget() =
    var held = 0
    addElement(o, target, held)

  template emitUpdate() =
    o.openTree("infix", n.info)
    o.addIdent operator
    emitTarget()
    o.addStatements(rhs, p, true)
    o.closeTree()

  o.openTree("block", n.info)
  o.addDotToken()
  o.openTree("stmts", n.info)
  var held = 0
  holdIndices(o, target, held)
  o.openTree("when", n.info)
  o.openTree("elif", n.info)
  o.openTree("call", n.info)
  o.addIdent "compiles"
  emitUpdate()
  o.closeTree()
  o.openTree("stmts", n.info)
  emitUpdate()
  o.closeTree()
  o.closeTree()
  o.openTree("else", n.info)
  o.openTree("stmts", n.info)
  o.openTree("asgn", n.info)
  emitTarget()
  o.openTree("infix", n.info)
  o.addIdent operator[0..0]
  emitTarget()
  o.addStatements(rhs, p, true)
  o.closeTree()
  o.closeTree()
  o.closeTree()
  o.closeTree()
  o.closeTree()
  o.closeTree()
  o.closeTree()

# A method-style reduction is a command with a dot or a call as its head.
# Only a for statement in the trailing position belongs to this syntax.
proc reducesWith(n: NifCursor): bool =
  if n.exprKind notin {CmdX, CallX}: return false
  var
    head = firstChild(n)
    loop = head
  skip loop
  if loop.stmtKind != ForS: return false
  if head.exprKind == CallX: head = firstChild(head)
  if head.exprKind != DotX: return false
  var name = firstChild(head)
  skip name
  operatorName(name) == "reduce"

proc reduces(n: NifCursor): bool =
  ## Whether there is a reduction in an expression
  if n.exprKind in {CallX, CmdX}:
    var c = firstChild(n)
    if operatorName(c) == "reduce" or reducesWith(n): return true
  if n.kind == TagLit:
    var c = firstChild(n)
    while c.hasMore:
      if reduces(c): return true
      skip c
  false

proc addStatements(o: var NifBuilder; n: NifCursor; p: var Pass; used: bool) =
  ## Copy a tree, such as a kernel, in which only elements are updated, and
  ## ifs and cases are data parallel. used says whether n is a value.
  if dispatched(n): o.addSubtree n
  elif branching(n) and p.routines == 0:
    if used: o.addValueDispatch(n, p)
    else: o.addStatementDispatch(n, p, false)
  elif elementUpdate(n): updateElement(o, n, p)
  elif flatShift(n):
    # Both a named view and an unnamed stencil have a core. Indexing the
    # tuple of names directly would select a field by its tuple position.
    var c = firstChild(n)
    o.openTree(n.tagId, n.info)
    o.takeTree c
    o.takeTree c
    o.openTree("at", c.info)
    var point = firstChild(c)
    o.openTree("dot", c.info)
    o.takeTree point
    o.addIdent "core"
    o.closeTree()
    while point.hasMore: o.takeTree point
    o.closeTree()
    o.closeTree()
  elif reducesWith(n):
    var
      methodCall = firstChild(n)
      loop = methodCall
      how = methodCall
    skip loop
    if methodCall.exprKind == CallX:
      methodCall = firstChild(methodCall)
      how = methodCall
    skip how
    let
      dest = firstChild(methodCall)
      byBlock = how.hasMore and how.stmtKind != ForS and
        operatorName(how) notin ["sum", "min", "max"]
    if byBlock:
      o.openTree("call", n.info)
      o.addIdent "remixReduceInto"
      o.addSubtree dest
    else:
      o.openTree("asgn", n.info)
      o.addSubtree dest
      o.openTree("call", n.info)
      o.addSymUse "reduction.0." & p.module, n.info
      if not how.hasMore or how.stmtKind == ForS: o.addIdent "sum"
    while how.hasMore and how.stmtKind != ForS:
      o.takeTree how
    o.addStatements(loop, p, false)
    o.closeTree()
    if not byBlock: o.closeTree()
  elif hasElementUpdate(n) or reduces(n) or hasBranching(n):
    # A statement in statements is a value only if it is the last of a value.
    let nested = routine(n)
    if nested: inc p.routines
    var
      count = 0
      c = firstChild(n)
    while c.hasMore:
      inc count
      skip c
    c = firstChild(n)
    o.openTree(n.tagId, n.info)
    var i = 0
    while c.hasMore:
      inc i
      # Only blocks and branches have values, which are those of their
      # statements, and of the last of these.
      if n.stmtKind == StmtsS: addStatements(o, c, p, used and i == count)
      elif c.otherKind in {ElifU, ElseU, OfU}: addStatements(o, c, p, used)
      elif c.stmtKind == StmtsS:
        addStatements(o, c, p, used and n.tagText in Valued)
      else: addStatements(o, c, p, true)
      skip c
    o.closeTree()
    if nested: dec p.routines
  else: o.addSubtree n

proc transform(o: var NifBuilder; n: NifCursor; p: var Pass; keep = false) =
  ## A statement of a context. keep leaves an if or a case that is the value
  ## of an assignment as it is written.
  if dispatched(n):
    o.addSubtree n
    return
  if branching(n):
    o.addStatementDispatch(n, p, true)
    return

  # The target and the value of an assignment or a declaration
  if n.stmtKind in {AsgnS, LetS, VarS}:
    let init = n.stmtKind != AsgnS
    var
      target = firstChild(n)
      rhs = target
    if init:
      let d = asLocal(n)
      target = d.name
      rhs = d.val
    else: skip rhs
    if not keep and branching(rhs):
      o.addChosenStatement(n, p)
      return

    # The library's template that takes the statement, if any
    var hook = ""
    if simpleTarget(target) and not reduces(rhs):
      if candidate(rhs):
        hook = if init: "remixInitExpr" else: "remixAssignExpr"
      elif not init: hook = "remixStoreResult"
    if init:
      var d = firstChild(n)
      o.openTree(n.tagId, n.info)
      for i in 0..<4: o.takeTree d
    if hook.len > 0:
      o.openTree("call", n.info)
      o.addSymUse hook & ".0." & p.module
      if not init: o.addSubtree target
      o.addValue(rhs, p, keep)
      o.closeTree()
    elif init: o.addValue(rhs, p, keep)
    else:
      o.openTree("asgn", n.info)
      o.addStatements(target, p, true)
      o.addValue(rhs, p, keep)
      o.closeTree()
    if init: o.closeTree()
  elif n.kind == TagLit and n.tagText in ["stmts", "block"]:
    var c = firstChild(n)
    o.openTree(n.tagId, n.info)
    while c.hasMore:
      transform(o, c, p)
      skip c
    o.closeTree()
  elif n.kind == TagLit and n.tagText in ["while", "for"]:
    # The body is the last.
    var c = firstChild(n)
    o.openTree(n.tagId, n.info)
    while c.hasMore:
      var next = c
      skip next
      if next.hasMore: o.addStatements(c, p, true)
      else: transform(o, c, p)
      skip c
    o.closeTree()
  elif n.stmtKind == WhenS:
    var c = firstChild(n)
    o.openTree(n.tagId, n.info)
    while c.hasMore:
      var part = firstChild(c)
      o.openTree(c.tagId, c.info)
      if c.otherKind == ElifU:
        o.addSubtree part
        skip part
      transform(o, part, p)
      o.closeTree()
      skip c
    o.closeTree()
  else:
    # Nested procedures and explicit kernels constitute separate execution
    # scopes.
    o.addStatements(n, p, false)

proc main() =
  var
    resultTree = createTree()
    args = callArgs(loadPluginInput())
  var p = Pass(module: symText(args.symId).split('.')[^1], names: 0,
               routines: 0)
  skip args
  transform(resultTree, args, p)
  saveTree resultTree

main()
