#[
file: src/qremix/compiler/executioncalls.nim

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

## Select the inputs that Batch iterates or Precision converts. The call
## stays unresolved until the input types and the callee agree.

import plugins
import std/strutils

proc rewrite(input: NifCursor): NifBuilder =
  result = createTree()
  let
    kind = pluginName(input)
    batch = kind in ["remixBatchCall", "remixBatchTangent"]
    tangent = kind == "remixBatchTangent"
    marker = callArgs(input)
    sym = if marker.typeKind == TypedescT: firstChild(marker) else: marker
    lib = "." & sym.symText.split('.')[^1]
  var f = marker
  skip f
  var call = f
  skip call
  if call.exprKind notin {CallX, CmdX}:
    return errorTree("apply expects a procedure call", call)
  let callee = firstChild(call)
  var arg = callee
  skip arg
  if not arg.hasMore:
    return errorTree("missing input argument to apply", call)

  let
    helper =
      if tangent: "mapDirections"
      elif batch: "mapBatch"
      elif kind == "remixLinearPrecisionCall": "linearAtPrecision"
      else: "atWorkingPrecision"
    item =
      if tangent: "remixBatchPoint"
      elif batch: "remixBatchItem"
      else: "remixConvertedInput"
  result.openTree("call", call.info)
  result.addSymUse helper & ".0" & lib, call.info
  if not batch: result.addSubtree f
  result.takeTree arg
  if tangent:
    if not arg.hasMore:
      return errorTree("Batch of Tangent needs a set of directions", call)
    result.takeTree arg
  result.openTree("call", call.info)
  result.addSubtree callee
  result.addIdent item
  while arg.hasMore: result.takeTree arg
  result.closeTree()
  result.closeTree()

saveTree rewrite(loadPluginInput())
