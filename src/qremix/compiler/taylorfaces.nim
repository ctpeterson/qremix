#[
file: src/qremix/compiler/taylorfaces.nim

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

## Scalar Taylor overloads of smooth procedures. Included by smoothing.nim.

proc addTaylorFace(r: Routine; outp: var Tree) =
  # Recompile the plain expression with truncated series for its active
  # scalars. Leave the extra overload lazy so single-site procedures that
  # have no Taylor rule can still be used in first-order computations.
  if r.ret.text != "float64" or r.node.kids[3].tag == "typevars": return
  var
    active = false
    code = "proc remixName[remixDegree: static[int]]("
    prelude = ""
  for i in 0..<r.params.len:
    let
      p = r.params[i]
      arg = "remixInput" & $i
    if i > 0: code.add "; "
    if p.typ.text != "float64":
      code.add p.name & ": remixType" & $i
    elif p.fixed:
      code.add arg & ": Taylor[remixDegree]"
      prelude.add "  let " & p.name & " = " & arg & ".a[0]\n"
    else:
      active = true
      code.add p.name & ": Taylor[remixDegree]"
  if not active: return
  code.add "): Taylor[remixDegree] {.untyped.} =\n" & prelude &
    "  result = taylor[remixDegree](0.0)\n"
  var
    face = parsed(code, r.info, r.typeHoles).kids[0]
    guarded = parsed("when declared(Taylor): discard", r.info, @[]).kids[0]
  face.kids[0] = r.node.kids[0]
  face.kids[1] = r.node.kids[1]
  let body = outp.kids[0].kids[8]
  for i in 1..<body.kids.len: face.kids[8].kids.add body.kids[i]
  guarded.kids[0].kids[1] = Tree(tag: "stmts", info: r.info, kids: @[face])
  outp.kids.add guarded

proc higherCall(functor, call: Tree; series: bool): Tree =
  if (call.tag != "call" and call.tag != "cmd") or call.kids.len < 2:
    fail("higher-order apply takes a call with an input", call.info)
    return leaf(".", call.info)
  var
    holes = @[Hole(name: "remixFunctor", tree: functor),
              Hole(name: "remixCallee", tree: call.kids[0])]
    args = ""
    extra = ""
    lifted = ""
  for i in 1..<call.kids.len:
    let arg = "remixArgument" & $i
    holes.add Hole(name: arg, tree: call.kids[i])
    if i > 1:
      args.add ", "
      extra.add ", " & arg
      lifted.add ", "
    args.add arg
    lifted.add "remixJetInput(remixFunctor, " & arg & ", " & $i & ")"
  var code = "(block:\n" &
    "  when typeof(remixArgument1) is float64:\n" &
    "    remixJetResult(remixFunctor, remixCallee(" & lifted & "))\n"
  if series:
    # Jet and mixed directions have their own overloads for field inputs.
    code.add "  else:\n" &
      "    remixCallee(remixFunctor, " & args & "))"
  else:
    code.add "  elif remixFunctor is HessianFunctor:\n" &
      "    remixCallee(HessianPass(), " & args & ")\n" &
      "  else:\n" &
      "    let remixBase = addr remixArgument1\n" &
      "    var (remixGradient, remixHessian) = remixCallee(HessianPass(), " &
      "remixBase[]" & extra & ")\n" &
      "    remixForcePair(remixFunctor, remixBase[], " &
      "remixGradient, remixHessian))"
  result = expression(code, call.info, holes)
