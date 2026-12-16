#[
file: src/qremix/compiler/stencilsyntax.nim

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

## A declaration executes twice. Constant evaluation enumerates integer
## family keys and ordinals, and host construction adds the displacements in
## that same order. Only the selected ordinal reaches the site lookup.

import plugins

import std/parseutils
import std/strutils

type
  Row = object
    keys: seq[int]
    ordinal: int
  Label = object
    name: string
    rows: seq[Row]

type Form = enum
  Labels ## Add the names of the entries to a string
  Pattern ## The same, with the displacements
  Entries ## Add the displacements to a stencil

func decimal(s: string): int =
  var v: BiggestInt = 0
  discard parseutils.parseBiggestInt(s, v)
  int(v)

proc nameOf(n: NifCursor): string =
  ## A name that the program wrote. In a template, the name of anything that
  ## is already declared has become a symbol, or a choice of them.
  if n.kind == Ident: n.identText
  elif n.kind == Symbol: n.symId.symBasename
  elif n.kind == TagLit and n.exprKind in {OchoiceX, CchoiceX}:
    nameOf(firstChild(n))
  else: ""

proc call(o: var NifBuilder; module, fn: string; info: LineInfo) =
  o.openTree("call", info)
  o.addSymUse fn & ".0." & module, info

proc declarations(
  o: var NifBuilder;
  body: NifCursor;
  module: string;
  target: SymId;
  form: Form
) =
  ## Each entry of a stencil's body, as `form` says, in the same for loops and
  ## ifs. `target` is the string or the stencil that they are added to.
  for n in body.children:
    if n.stmtKind == ForS:
      let loop = asForStmt(n)
      o.withTree ForS, n.info:
        o.addSubtree loop.iter
        o.addSubtree loop.vars
        o.withTree StmtsS, n.info:
          declarations(o, loop.body, module, target, form)
    elif n.stmtKind == IfS:
      o.withTree IfS, n.info:
        for branch in n.children:
          var part = firstChild(branch)
          o.openTree(branch.tag, branch.info)
          if part.hasMore and part.stmtKind != StmtsS: o.takeTree part
          o.withTree StmtsS, branch.info:
            declarations(o, part, module, target, form)
          o.closeTree()
    elif n.kind == TagLit and n.tagText == "comment": discard
    else:
      if n.exprKind notin {CallX, CmdX}:
        o.addTree errorTree("expected a stencil label, a for loop or an if", n)
        return
      let
        entry = firstChild(n)
        name = if entry.exprKind == AtX: firstChild(entry) else: entry
      var value = entry
      skip value
      if nameOf(name) == "" or not value.hasMore or
          value.stmtKind != StmtsS:
        o.addTree errorTree(
          "expected label: displacement or label[keys]: displacement", n
        )
        return
      let delta = firstChild(value)
      if not delta.hasMore:
        o.addTree errorTree("missing stencil displacement", n)
        return
      var tail = delta
      skip tail
      skip value
      if tail.hasMore or value.hasMore:
        o.addTree errorTree("each stencil entry needs one displacement", n)
        return

      # Labels write "name,keys;" and patterns "name,keys:displacement;" into
      # the string. Entries add the displacement to the stencil.
      if form != Entries:
        o.withTree CallS, n.info:
          o.bindSym "add"
          o.addSymUse target, n.info
          o.addStrLit nameOf(name)
        if entry.exprKind == AtX:
          var key = name
          skip key
          while key.hasMore:
            let keyInfo = key.info
            o.withTree CallS, keyInfo:
              o.bindSym "add"
              o.addSymUse target, keyInfo
              o.addStrLit ","
            o.withTree CallS, keyInfo:
              o.bindSym "add"
              o.addSymUse target, keyInfo
              o.withTree CallX, keyInfo:
                o.bindSym "$"
                o.withTree BlockS, keyInfo:
                  o.addDotToken()
                  o.withTree StmtsS, keyInfo:
                    o.withTree LetS, keyInfo:
                      o.addIdent "remixStencilKey"
                      o.addEmptyNode2()
                      o.bindSym "int"
                      o.takeTree key
                    o.addIdent "remixStencilKey"
        if form == Pattern:
          o.call module, "addDisplacement", n.info
          o.addSymUse target, n.info
          o.addSubtree delta
          o.closeTree()
        o.withTree CallS, n.info:
          o.bindSym "add"
          o.addSymUse target, n.info
          o.addStrLit ";"
      else:
        o.withTree DiscardS, n.info:
          o.call module, "addStencilEntry", n.info
          o.addSymUse target, n.info
          o.addSubtree delta
          o.closeTree()

proc described(
  o: var NifBuilder;
  body: NifCursor;
  module: string;
  form: Form;
  info: LineInfo
) =
  ## A string with the entries
  let rows = genSym()
  o.withTree BlockS, info:
    o.addDotToken()
    o.withTree StmtsS, info:
      o.withTree VarS, info:
        o.addSymDef rows, info
        o.addEmptyNode3()
        o.addStrLit ""
      declarations(o, body, module, rows, form)
      o.addSymUse rows, info

proc newStencil(o: var NifBuilder; input: NifCursor; module: string) =
  var arg = callArgs(input)
  skip arg
  let lattice = arg
  skip arg
  let parity = arg
  skip arg
  let body = arg

  if body.stmtKind != StmtsS:
    # A pattern, or the parity of a stencil without entries
    o.openTree("call", input.info)
    o.openTree("cchoice")
    o.addSymUse "startStencil.0." & module, input.info
    o.addSymUse "startStencil.1." & module, input.info
    o.closeTree()
    o.addSubtree lattice
    o.addSubtree parity
    o.addSubtree body
    o.closeTree()
    return

  # Named points and families. Their labels are a constant, and the stencil
  # gets their displacements in the same order.
  let
    encoded = genSym()
    checked = genSym()
    geometry = genSym()
  o.withTree BlockS, input.info:
    o.addDotToken()
    o.withTree StmtsS, input.info:
      o.withTree ConstS, input.info:
        o.addSymDef encoded, input.info
        o.addEmptyNode3()
        described(o, body, module, Labels, input.info)
      # Validate separately so overload resolution cannot swallow the diagnostic
      # while probing declaredStencil's static type argument.
      o.withTree ConstS, input.info:
        o.addSymDef checked, input.info
        o.addEmptyNode3()
        o.withTree CallX, input.info:
          o.addSymUse "checkedStencilSchema.0." & module, input.info
          o.addSymUse "StencilCore.0." & module, input.info
          o.withTree StaticX, input.info: o.addSymUse encoded, input.info
      o.withTree LetS, input.info:
        o.addSymDef geometry, input.info
        o.addEmptyNode3()
        o.withTree CallX, input.info:
          o.addSymUse "newStencilGeometry.0." & module, input.info
          o.addSubtree lattice
          o.addSubtree parity
      declarations(o, body, module, geometry, Entries)
      o.withTree CallS, input.info:
        o.addSymUse "finishStencil.0." & module, input.info
        o.addSymUse geometry, input.info
      o.withTree CallX, input.info:
        o.withTree AtX, input.info:
          o.addSymUse "declaredStencil.0." & module, input.info
          o.addSymUse checked, input.info
        o.addSymUse geometry, input.info

proc stringArg(arg: NifCursor): string =
  let n = if arg.exprKind == SufX: firstChild(arg) else: arg
  if n.kind == StrLit: n.stringValue else: ""

proc names(
  o: var NifBuilder; arg: NifCursor; module: string; validate, shape: bool
) =
  var
    labels: seq[Label] = @[]
    ordinal = 0
  for record in stringArg(arg).split(';'):
    if record.len == 0: continue
    # A pattern also has the displacement, after a colon.
    let
      values = record.split(':')[0].split(',')
      name = values[0]
    var
      pos = 0
      row = Row(ordinal: ordinal, keys: @[])
    if name == "core":
      o.addTree errorTree("'core' is reserved by the stencil view", arg)
      return
    while pos < labels.len and labels[pos].name != name: inc pos
    if pos == labels.len: labels.add(Label(name: name, rows: @[]))
    for k in 1..<values.len: row.keys.add decimal(values[k])
    for existing in labels[pos].rows:
      if existing.keys.len != row.keys.len or existing.keys == row.keys:
        o.addTree errorTree(
          "duplicate stencil label or incompatible family keys: " & record, arg
        )
        return
    labels[pos].rows.add row
    inc ordinal
  if ordinal == 0:
    o.addTree errorTree(
      "a stencil declaration must contain at least one entry", arg
    )
    return

  # A valid schema is its own value.
  if validate:
    o.addStrLit stringArg(arg)
    return

  if shape:
    o.openTree("tuple", arg.info)
    o.openTree("kv")
    o.addIdent "core"
    o.addSymUse "StencilCore.0." & module, arg.info
    o.closeTree()
    for label in labels:
      o.openTree("kv")
      o.addIdent label.name
      if label.rows[0].keys.len == 0:
        o.addSymUse "StencilPoint.0." & module, arg.info
      else:
        var mapping = ""
        for row in label.rows:
          for key in row.keys: mapping.add $key & ","
          mapping.add $row.ordinal & ";"
        o.openTree("at", arg.info)
        o.addSymUse "StencilFamily.0." & module
        o.addStrLit mapping
        o.closeTree()
      o.closeTree()
    o.closeTree()
    return
  o.openTree("tup", arg.info)
  o.openTree("kv", arg.info)
  o.addIdent "core"
  o.openTree("call", arg.info)
  o.addIdent "default"
  o.addSymUse "StencilCore.0." & module, arg.info
  o.closeTree()
  o.closeTree()
  for label in labels:
    o.openTree("kv", arg.info)
    o.addIdent label.name
    if label.rows[0].keys.len == 0:
      o.call module, "stencilOrdinal", arg.info
      o.addIntLit label.rows[0].ordinal
      o.closeTree()
    else:
      var mapping = ""
      for row in label.rows:
        for key in row.keys: mapping.add $key & ","
        mapping.add $row.ordinal & ";"
      o.openTree("call", arg.info)
      o.addIdent "default"
      o.openTree("at", arg.info)
      o.addSymUse "StencilFamily.0." & module
      o.addStrLit mapping
      o.closeTree()
      o.closeTree()
    o.closeTree()
  o.closeTree()

proc dispatch(
  o: var NifBuilder;
  keys: seq[NifCursor];
  entries: seq[Row];
  depth: int;
  info: LineInfo
) =
  var emitted: seq[int] = @[]
  if depth == keys.len:
    o.addIntLit entries[0].ordinal
    return
  o.openTree("case", info)
  o.addSubtree keys[depth]
  for row in entries:
    let k = row.keys[depth]
    var matches: seq[Row] = @[]
    if k in emitted: continue
    emitted.add k
    for other in entries:
      if other.keys[depth] == k: matches.add other
    o.openTree("of")
    o.openTree("ranges")
    o.addIntLit k
    o.closeTree()
    o.withTree StmtsS, info: dispatch(o, keys, matches, depth + 1, info)
    o.closeTree()
  o.openTree("else")
  o.withTree StmtsS, info: o.addIntLit(-1)
  o.closeTree()
  o.closeTree()

proc family(o: var NifBuilder; arg: NifCursor) =
  var
    key = arg
    keys: seq[NifCursor] = @[]
    rows: seq[Row] = @[]
  skip key
  if key.kind == TagLit and key.tagText in ["bracket", "aconstr"]:
    for child in key.children: keys.add child
  else:
    while key.hasMore:
      keys.add key
      skip key
  for record in stringArg(arg).split(';'):
    if record.len == 0: continue
    let values = record.split(',')
    if values.len != keys.len + 1:
      o.addTree errorTree("incorrect number of stencil family indices", arg)
      return
    var row = Row(ordinal: decimal(values[values.len - 1]), keys: @[])
    for i in 0..<keys.len: row.keys.add decimal(values[i])
    rows.add row
  if rows.len == 0:
    o.addTree errorTree("missing stencil family mapping", arg)
    return
  dispatch(o, keys, rows, 0, arg.info)

proc halo(o: var NifBuilder; input: NifCursor) =
  ## Halo(a, b, c) becomes including(including(newHaloScope(a), b), c).
  var
    others = callArgs(input)
    first = callArgs(input)
  skip others
  var rest = others
  while rest.hasMore:
    o.openTree("call", input.info)
    o.addIdent "including"
    skip rest
  o.withTree CallX, input.info:
    o.addIdent "newHaloScope"
    o.takeTree first
  while others.hasMore:
    o.takeTree others
    o.closeTree()

proc main() =
  let input = loadPluginInput()
  if pluginName(input) == "Halo":
    var o = createTree()
    halo(o, input)
    saveTree o
    return

  if pluginName(input) == "exchange":
    let owner = genSym()
    var
      o = createTree()
      args = callArgs(input)
    o.withTree BlockS, input.info:
      o.addDotToken()
      o.withTree StmtsS, input.info:
        o.withTree LetS, input.info:
          o.addSymDef owner, input.info
          o.addEmptyNode3()
          # The first argument is a stencil, or a field as the others are.
          o.withTree CallX, input.info:
            o.addIdent "exchanger"
            o.takeTree args
        while args.hasMore:
          o.withTree CallS, input.info:
            o.addIdent "exchange"
            o.addSymUse owner, input.info
            o.takeTree args
    saveTree o
    return

  if pluginName(input) == "[]":
    var
      outp = createTree()
      args = callArgs(input)
    outp.openTree("call", input.info)
    outp.addIdent "[]"
    outp.withTree CallX, input.info:
      outp.bindSym "typeof"
      outp.addSubtree args
    outp.takeTree args
    outp.openTree("bracket")
    while args.hasMore: outp.takeTree args
    outp.closeTree()
    outp.closeTree()
    saveTree outp
    return

  let
    marker = callArgs(input)
    symbol = if marker.typeKind == TypedescT: firstChild(marker) else: marker
    module = symbol.symText.split('.')[^1]
  var
    arg = marker
    o = createTree()
  skip arg
  case pluginName(input)
  of "buildStencil": newStencil(o, input, module)
  of "describedStencil": described(o, arg, module, Pattern, input.info)
  of "stencilShape":
    if stringArg(arg).len == 0:
      saveTree deferExpansion()
      return
    names(o, arg, module, false, true)
  of "checkedStencilSchema", "stencilNames":
    names(o, arg, module, pluginName(input) == "checkedStencilSchema", false)
  else: family(o, arg)
  saveTree o

main()
