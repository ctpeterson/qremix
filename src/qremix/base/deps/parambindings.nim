#[
file: src/qremix/base/deps/parambindings.nim

The MIT License (MIT)

Copyright (c) 2026 Curtis Taylor Peterson
Copyright (c) 2017 James C. Osborn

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

## Expand host parameter bindings into ordinary typed Nimony declarations.

import plugins

import std/strutils

proc beginBinding(o: var NifBuilder; name: NifCursor) =
  o.openTree("let", name.info)
  o.addSubtree name
  o.addEmptyNode3()

# A let for each assignment in the body. A host parameter reads setParam, and
# an XML one readElement or readAttribute, below the path of the sections
# around it.
proc bindings(
  o: var NifBuilder;
  body: NifCursor;
  module: string;
  xml: bool;
  document: SymId;
  path: seq[string]
) =
  var n = firstChild(body)
  while n.hasMore:
    if not xml and n.exprKind in {CallX, CmdX}:
      var name = firstChild(n)
      if name.kind != Ident:
        o.addTree errorTree("expected a parameter name", n)
        return
      let key = name.identText
      var body = name
      skip body
      if not body.hasMore or body.stmtKind != StmtsS:
        o.addTree errorTree("expected name: Type = value", n)
        return
      var decl = firstChild(body)
      if not decl.hasMore or decl.stmtKind != AsgnS:
        o.addTree errorTree("expected name: Type = value", n)
        return
      var value = firstChild(decl)
      let destType = value
      skip value
      skip decl
      skip body
      if decl.hasMore or body.hasMore:
        o.addTree errorTree("expected one default value", n)
        return
      o.beginBinding(name)
      o.openTree("call", n.info)
      o.addSubtree destType
      o.openTree("call", n.info)
      o.addSymUse "setParam.0." & module, n.info
      o.addStrLit key
      o.addSubtree value
      o.closeTree()
      o.closeTree()
      o.closeTree()
    elif n.stmtKind == AsgnS:
      var name = firstChild(n)
      if name.kind != Ident:
        o.addTree errorTree("parameter bindings need a plain variable name", n)
        return
      let key = name.identText
      var value = name
      skip value
      let attr = xml and value.exprKind == CallX and
                 firstChild(value).eqIdent("attr")
      var
        attribute = value
        fallback = value
      if attr:
        var args = firstChild(value)
        skip args
        if args.hasMore:
          attribute = args
          skip args
        if not args.hasMore:
          o.addTree errorTree("attr expects a name and default value", n)
          return
        fallback = args
        skip args
        if args.hasMore:
          o.addTree errorTree("attr expects two arguments", n)
          return

      o.beginBinding(name)
      o.openTree("call", n.info)
      if xml:
        o.addSymUse (if attr: "readAttribute.0." else: "readElement.0.") &
                    module, n.info
        o.addSymUse document, n.info
        o.openTree("bracket")
        for part in path: o.addStrLit part
        if not attr: o.addStrLit key
        o.closeTree()
        if attr:
          o.addSubtree attribute
          o.addSubtree fallback
        else: o.addSubtree value
      else:
        o.addSymUse "setParam.0." & module, n.info
        o.addStrLit key
        o.addSubtree value
      o.closeTree()
      o.closeTree()
    elif xml and n.exprKind in {CallX, CmdX}:
      var section = firstChild(n)
      if section.kind != Ident:
        o.addTree errorTree("XML sections must be identifiers", n)
        return
      let key = section.identText
      skip section
      if not section.hasMore or section.stmtKind != StmtsS:
        o.addTree errorTree("XML sections require a block", n)
        return
      bindings(o, section, module, xml, document, path & @[key])
      skip section
      if section.hasMore:
        o.addTree errorTree("XML sections take no arguments", n)
        return
    elif n.kind != TagLit or n.tagText != "comment":
      o.addTree errorTree("expected a parameter assignment", n)
      return
    skip n

proc main() =
  let
    input = loadPluginInput()
    name = pluginName(input)
    xml = name == "xmlBindings"
  var arg = callArgs(input)
  let module = symText(arg.symId).split('.')[^1]
  skip arg
  var o = createTree()
  if name == "memberBinding":
    let target = arg
    skip arg
    if arg.kind != Ident:
      o.addTree errorTree("expected an object member name", arg)
    else:
      let field = arg
      skip arg
      o.openTree("if")
      o.openTree("elif")
      o.openTree("call")
      o.addSymUse "configureMember.0." & module, field.info
      o.openTree("dot")
      o.addSubtree target
      o.addSubtree field
      o.closeTree()
      o.takeTree arg
      o.addStrLit field.identText
      o.closeTree()
      o.takeTree arg
      o.closeTree()
      o.closeTree()
    saveTree o
    return

  o.openTree("stmts")
  let document = genSym()
  if xml:
    o.openTree("let")
    o.addSymDef document, arg.info
    o.addEmptyNode3()
    o.openTree("call")
    o.addSymUse "readInput.0." & module, arg.info
    o.takeTree arg
    o.closeTree()
    o.closeTree()
  if arg.stmtKind != StmtsS:
    o.addTree errorTree("parameters require a block of assignments", arg)
  else: bindings(o, arg, module, xml, document, @[])
  o.closeTree()
  saveTree o

main()
