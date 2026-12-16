#[
file: src/qremix/compiler/typefn.nim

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

## The operations here change types at compile time. Pointwise arithmetic
## and access to lanes are ordinary Nimony functions in the tensor module.
##
## Deriving a site's scalar and packed types from one another follows the type
## traits of Grid (https://github.com/paboyle/Grid). See ATTRIBUTION.md.

import plugins

import std/strutils

type Arguments = object
  ## A type, followed through its aliases, and for an instance such as
  ## Matrix[T, N] its head, the name of that, its element and its extent
  base, head, element, extent: NifCursor
  name: string

type Resolution = object
  ## The definitions of types, the suffix of the tensor module, the symbols
  ## whose definitions the compiler has to send, and whether a type is still
  ## a type variable
  definitions: NifCursor
  moduleSuffix: string
  missing: seq[SymId]
  deferred: bool

proc inspect(state: var Resolution; t: NifCursor): Arguments =
  result = default(Arguments)
  var node = t

  while node.kind == Symbol:
    let decl = findDecl(state.definitions, node.symId)

    if not decl.hasMore:
      state.missing.add node.symId
      return
    if isTypevarDecl(decl):
      state.deferred = true
      return
    if decl.stmtKind != TypeS: return

    let d = asTypeDecl(decl)
    if d.typevars.typeKind == AtT:
      node = d.typevars
      break
    node = d.body

  result.base = node
  if node.typeKind == AtT:
    var c = firstChild(node)

    if c.kind == Symbol:
      result.head = c
      result.name = c.symId.symBasename
      skip c
      result.element = c
      skip c
      result.extent = c

proc transform(
  state: var Resolution;
  tree: var NifBuilder;
  t: NifCursor,
  lanes: NifCursor;
  operation: string
) =
  ## Emit the type that `operation` makes of `t`. scalarType is the type under
  ## any vectors and matrices; the others keep vectors and matrices and change
  ## their elements. The tag of a matrix, which names the set it is in, stays
  ## with packing and lanes. wideType, the type of a sum, and generalType drop
  ## it, since a sum of group elements is in no group.
  let
    shape = state.inspect(t)
    own =
      shape.name.len > 0 and shape.head.symText.endsWith(state.moduleSuffix)
  if state.deferred or state.missing.len > 0: return

  if operation == "scalarType":
    if own and shape.name in ["Vector", "TaggedMatrix"]:
      state.transform(tree, shape.element, lanes, operation)
    else: tree.addSubtree t
  elif own and (shape.name == "Vector" or shape.name == "TaggedMatrix" or
                (operation == "wideType" and shape.name == "Word")):
    tree.withTree AtT, t.info:
      tree.addSubtree shape.head
      state.transform(tree, shape.element, lanes, operation)
      tree.addSubtree shape.extent
      if shape.name == "TaggedMatrix" and
        operation in ["wideType", "generalType"]:
        tree.addSymUse("General.0" & state.moduleSuffix)
      elif operation notin ["wideType", "generalType"]:
        var tag = shape.extent
        skip tag
        while tag.hasMore:
          tree.addSubtree tag
          skip tag
  elif operation == "generalType": tree.addSubtree t
  elif operation == "wideType":
    if own and shape.name in ["Real", "Complex", "PackedComplex"]:
      tree.withTree AtT, t.info:
        tree.addSubtree shape.head
        tree.addIntLit 64
        if shape.name == "PackedComplex": tree.addSubtree shape.extent
    elif shape.base.typeKind in {FT, IT, UT}:
      tree.openTree(shape.base.tagText, t.info)
      tree.addIntLit 64
      tree.closeTree()
    else: tree.addTree errorTree("unsupported reduction element type", t)
  elif operation == "packedType":
    tree.withTree AtT, t.info:
      if own and shape.name == "Complex":
        tree.addSymUse("PackedComplex.0" & state.moduleSuffix)
        tree.addSubtree shape.element
      else:
        tree.addSymUse("Word.0" & state.moduleSuffix)
        tree.addSubtree t
      tree.addSubtree lanes
  elif own and shape.name == "PackedComplex":
    tree.withTree AtT, t.info:
      tree.addSymUse("Complex.0" & state.moduleSuffix)
      tree.addSubtree shape.element
  elif own and shape.name == "Word": tree.addSubtree shape.element
  else: tree.addSubtree t

proc expand(call, defs: NifCursor): NifBuilder =
  var arg = callArgs(call)

  result = createTree()
  case pluginName(call)
  of "storageType", "checkedExtent":
    if arg.exprKind == SufX: arg = firstChild(arg)
    if arg.kind != IntLit: return deferExpansion()

    let value = arg.intValue
    if pluginName(call) == "checkedExtent":
      if value <= 0: return errorTree("tensor extent must be positive", call)
      result.addSubtree arg
    elif value == 16:
      var half = callArgs(call)
      skip half
      if half.typeKind == TypedescT: half = firstChild(half)
      result.addSubtree half
    elif value == 32 or value == 64:
      result.openTree("f", arg.info)
      result.addSubtree arg
      result.closeTree()
    else: return errorTree("precision must be H, S or D", call)
  else:
    let t = if arg.typeKind == TypedescT: firstChild(arg) else: arg
    skip arg

    var owner = arg
    if pluginName(call) == "packedType": skip owner
    if owner.typeKind == TypedescT: owner = firstChild(owner)
    if owner.kind != Symbol:
      return errorTree("expected tensor module symbol", call)

    let suffix = "." & owner.symText.split('.')[^1]
    var state = Resolution(
      definitions: defs,
      moduleSuffix: suffix,
      missing: @[],
      deferred: false
    )

    state.transform(result, t, arg, pluginName(call))
    if state.deferred: return deferExpansion()
    if state.missing.len > 0: return needTypes(state.missing)

saveTree expand(loadPluginInput(), loadTypeDefinitions())
