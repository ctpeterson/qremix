#[
file: tests/nimony/fixtures/fieldcontracts.nim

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

## Field ownership, view lifetime, and layout contract fixtures.

import qremix/field/private/nativeaccess
import qremix/backend/execution
import qremix/comms/communicator

import std/cmdline

proc expired(): FieldView[float64, Read] =
  let l = newLattice([16])
  var f = l.newField(float64)

  within Host:
    var w = f.view(WriteDiscard)

    parallel for n in l.sites(Dense): w[n] = 1.0
  within Host: return f.view(Read)

proc main(which: string) =
  let
    l = newLattice([16])
    other = newLattice([16])
  var f = l.newField(float64)

  if which == "uninitialized":
    within Host: discard f.view(Read)
    return
  if which == "incomplete":
    var m = l.newField(Matrix[Complex[D], 2])

    within Accelerator:
      var v = m.view(WriteDiscard)

      parallel for n in l.sites(Dense): v[n][0, 0] = complex[D](1.0)
    return
  if which == "stalecomponent":
    var
      m = l.newField(Matrix[float64, 2])
      escaped: typeof(
        default(FieldView[Matrix[float64, 2], WriteDiscard])[
          default(LaneIndex[RemixLanes])
        ]
      )

    within Host:
      var v = m.view(WriteDiscard)

      parallel for n in l.sites(Dense): v[n] = default(Matrix[float64, 2])
      escaped = v[siteAt(domain(l, ScalarSite), 0)]
    escaped[0, 1] = 5.0
    return
  if which == "parity":
    let cb = l.newCheckerboardLattice()
    var
      e = cb.newField(float64)
      o = cb.newField(float64)

    e.setParity(Even)
    o.setParity(Odd)
    within Host:
      var w = e.view(WriteDiscard)

      parallel for n in cb.sites(Dense): w[n] = 4.0
    within Accelerator:
      let r = e.view(Read)
      var w = o.view(WriteDiscard)

      parallel for n in cb.sites(Dense): w[n] = r[n]
    return
  if which == "packedproductread":
    var result = l.newField(Matrix[Complex[S], 2])

    within Host:
      var z = fusionWrite(executionContext, result, false)
      let unread = fusionAliasRead(z)

      parallel for n in l.sites(Packed): z[n] = unread[n]*unread[n]
    return
  if which == "stale":
    let v = expired()
    # Even with a valid matching token from the expired owner's scope, buffer
    # access must consult its lease. Transport uses the same checked operation.
    discard viewBuffer(v)
    return
  if which == "lexpacked":
    var a = l.newField(float64, layout = Lexicographic)

    within Accelerator:
      var w = a.view(WriteDiscard)

      parallel for n in l.sites(Packed): w[n] = 1.0
    return
  if which == "untagged":
    var a = l.newCheckerboardLattice().newField(float64)

    within Host: discard a.view(WriteDiscard)
    return
  within Host:
    var w = f.view(WriteDiscard)

    parallel for n in l.sites(Dense): w[n] = 1.0
  if which == "alias":
    within Host:
      let
        r = f.view(Read)
        w = f.view(Write)

      discard viewBuffer(r)
      discard viewBuffer(w)
  elif which == "domain":
    within Accelerator:
      var w = f.view(Write)

      parallel for n in other.sites(Dense): w[n] = 2.0
  elif which == "context":
    within Host:
      var r = f.view(Write)

      within Host:
        parallel for n in l.sites(Dense): r[n] = 3.0
  elif which == "serialtoken":
    within Host:
      var w = f.view(Write)

      for n in other.sites(Dense): w[n] = 3.0
  else: panic("unknown case")

remixInit()
main(paramStr(1))
remixFinalize()
