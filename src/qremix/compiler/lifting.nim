#[
file: src/qremix/compiler/lifting.nim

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

## Reusable transformations of smooth procedures. Included by smoothing.nim.

proc addLift(r: Routine; output: var Tree) =
  # Save the signature only. The plugin generates code for a particular
  # transformation when the caller lifts this procedure.
  if not isWord(r.label) or r.node.kids[3].tag == "typevars": return
  let star = if r.node.kids[1].text.len > 0: "*" else: ""
  var
    flags = "[false"
    types = ""
  for i in 0..<r.params.len:
    let t = "remixType" & $i
    if i != 0: types.add ", "
    types.add t
    if r.params[i].fixed: flags.add ", false"
    else: flags.add ", differentiable(default(" & t & "))"
  flags.add "]"
  let code = "template remixLifted" & r.label & star &
    "(remixKind: static[string]): untyped {.untyped.} =\n" &
    "  remixBuildLift(remixKind, " & flags & ", " & r.label &
    ", remixRet, [" & types & "])"
  for st in parsed(code, r.info, r.typeHoles).kids:
    output.kids.add st

proc lifted(which: string; args: NifCursor): Tree =
  var a = args
  let mode = a.stringValue
  skip a
  if which == "remixLift":
    let name = load(a)
    if not isWord(name.text):
      fail("lift expects a named smooth procedure", a.info)
      return leaf(".", a.info)
    let helper = "remixLifted" & name.text
    if mode == "identity":
      return expression("(when declared(" & helper & "): " & helper &
        "(\"identity\") else: " & name.text & ")", a.info, @[])
    return expression(helper & "(\"" & mode & "\")", a.info, @[])

  let flags = load(a)
  skip a
  let callee = load(a)
  skip a
  let output = load(a)
  skip a
  let inputs = load(a)
  # The typed array begins with the array type and a false sentinel.
  # The sentinel gives even a nullary signature an element type.
  if flags.tag != "aconstr" or flags.kids.len != inputs.kids.len + 2:
    fail("lift needs one activity flag per parameter", a.info)
    return leaf(".", a.info)
  var
    holes = @[Hole(name: "remixCallee", tree: callee),
              Hole(name: "remixOutput", tree: output)]
    params, pointers, slots, plain, setup = ""
    resultTypes = "remixOutput"
    results = "remixValue"
  let
    tangent = mode == "tangent"
    reverse = mode == "cotangent" or mode == "gradient"
    derivative = "typeof(remixTangentOf(default(remixOutput)))"
  for i in 0..<inputs.kids.len:
    let
      n = $i
      typ = "remixIn" & n
      arg = "x" & n
      d = "d" & n
      dType = "typeof(remixTangentOf(default(" & typ & ")))"
    holes.add Hole(name: typ, tree: inputs.kids[i])
    if i != 0:
      params.add "; "
      plain.add ", "
    params.add arg & ": " & typ
    plain.add arg
    pointers.add ", addr " & arg
    var flag = flags.kids[2 + i]
    while flag.tag == "expr" and flag.kids.len == 1: flag = flag.kids[0]
    if flag.tag notin ["true", "false"]:
      fail("lift needs a static differentiable rule", a.info)
      return leaf(".", a.info)
    if flag.tag == "true":
      slots.add ", remixSlotOf(addr " & d & ")"
      if tangent: params.add "; " & d & ": " & dType
      if reverse:
        resultTypes.add ", " & dType
        results.add ", " & d
        setup.add "    var " & d & " = zeroOf(" & arg & ")\n"
    else:
      slots.add ", remixNilSlot(" & arg & ")"
  if mode in ["Linearization", "GaussNewton", "AdjointLinearization"]:
    if inputs.kids.len == 0:
      fail("linearization needs an argument", a.info)
      return leaf(".", a.info)
    let
      domain = "typeof(remixTangentOf(default(remixIn0)))"
      types =
        if mode == "GaussNewton": domain & ", " & domain
        elif mode == "AdjointLinearization": derivative & ", " & domain
        else: domain & ", " & derivative
      code = "(block:\n  proc remixLifted(" & params & "): " &
        "(remixOutput, Differential[" & types & "]) =\n" &
        "    let remixLinear = " & mode &
        (if mode == "AdjointLinearization": "()" else: "Functor()") &
        "\n    remixLinear.apply remixCallee(" & plain & ")\n  remixLifted)"
    return expression(code, a.info, holes)

  if tangent:
    resultTypes.add ", " & derivative
    results.add ", remixAlong"
  if mode == "cotangent":
    if params.len != 0: params.add "; "
    params.add "sigma: " & derivative
  if results != "remixValue": resultTypes = "(" & resultTypes & ")"
  var code = "(block:\n  proc remixLifted(" & params & "): " &
    resultTypes & " =\n"
  if mode == "identity":
    code.add "    remixCallee(" & plain & ")\n"
  else:
    code.add setup & "    var remixValue = default(remixOutput)\n"
    if tangent:
      code.add "    var remixAlong = default(" & derivative & ")\n" &
        "    remixCallee(TangentPass(), remixValue, remixAlong" &
        pointers & slots & ")\n"
    else:
      let seed = if mode == "cotangent": "sigma" else: "1.0"
      code.add "    var remixBack = remixNoBack(remixValue)\n" &
        "    remixCallee(CotangentPass(), remixValue, remixBack" &
        pointers & slots & ")\n" &
        "    remixBack(" & seed & ")\n"
    code.add "    (" & results & ")\n"
  result = expression(code & "  remixLifted)", a.info, holes)
