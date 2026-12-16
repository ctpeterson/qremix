#[
file: src/qremix/compiler/linearize.nim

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

## Transform a call into a point and two callable products. Every product
## gets a fresh set of slots, so seeds and intermediate tape entries do not
## leak between iterations of a solver.

proc linearized(call: Tree): Tree =
  if call.tag notin ["call", "cmd"] or call.kids.len < 2:
    fail("linearization takes a call with an input", call.info)
    return leaf(".", call.info)
  var
    holes = @[Hole(name: "remixCallee", tree: call.kids[0])]
    code = "(block:\n"
    args = ""
  for i in 1..<call.kids.len:
    let
      n = $(i - 1)
      arg = "remixArgument" & n
      saved = "remixFixed" & n
    holes.add Hole(name: arg, tree: call.kids[i])
    if i == 1:
      code.add "  let remixBase = remixSnapshot(" & arg & ")\n"
      args.add "remixBase.value"
    else:
      code.add "  when compiles(remixNilSlotOf(" & arg & ")):\n" &
        "    template " & saved & ": untyped = " & arg & "\n" &
        "  else:\n" &
        "    let remixBox" & n & " = remixSnapshot(" & arg & ")\n" &
        "    template " & saved & ": untyped = remixBox" & n & ".value\n"
      args.add ", " & saved
  let fn = "remixCallee(" & args & ")"
  code.add "  var remixValue = " & fn & "\n" &
    "  type RemixDomain = typeof(remixTangentOf(remixBase.value))\n" &
    "  type RemixRange = typeof(remixTangentOf(remixValue))\n" &
    "  let remixPush = proc (du: RemixDomain): RemixRange {.closure.} =\n" &
    "    var forward = newFunctor(Tangent)\n" &
    "    remixCopyInto(forward.tangent(remixBase.value), du)\n" &
    "    var (point, along) = forward.apply " & fn & "\n" &
    "    result = move(along)\n" &
    "  let remixPull = proc (dy: RemixRange): RemixDomain {.closure.} =\n" &
    "    var reverse = newFunctor(Cotangent)\n" &
    "    discard reverse.apply " & fn & "\n" &
    "    reverse.seed(dy)\n" &
    "    remixCopyInto(result, reverse.cotangent(remixBase.value))\n" &
    "  (move(remixValue), newDifferential(remixPush, remixPull)))"
  result = expression(code, call.info, holes)
