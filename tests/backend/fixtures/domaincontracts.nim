#[
file: tests/backend/fixtures/domaincontracts.nim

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

## Exercise validation at construction, field assignment and stencil reads.

import qremix

import std/cmdline

proc run(which: string) =
  let
    full = newLattice([16, 8])
    half = full.newCheckerboardLattice()

  case which
  of "projectedOnly", "expiredProjection", "staleProjection":
    let st = full.newStencil(forwardStencil(2))
    var
      src = full.DiracFermion()
      dst = full.HalfFermion()
    src.fill(default(SpinorSite[D, 4]))
    sequester Halo(st):
      let halfSpin = src.exchange(SpinProject)
      if which == "expiredProjection":
        sequester Halo(st):
          within Host: discard halfSpin.view(Read)
      if which == "staleProjection": src.fill(default(SpinorSite[D, 4]))
      within Host:
        let
          s = st.view(Read)
          h = halfSpin.view(Read)
          v = src.view(Read)
        var w = dst.view(WriteDiscard)
        if which == "projectedOnly":
          parallel for n in full.sites(Dense): w[n] = project(
            SpinProject, v[n -> s.forward[0]], 1
          )
        else:
          parallel for n in full.sites(Dense): w[n] = h[n -> s.forward[0]]
  of "orphanAsync":
    sequester Async: discard
  of "pendingWrite", "pendingRefresh":
    let g = full.newStencil()
    var
      src = full.newField(Real[D])
      dst = src.newLike()

    discard g.add([1, 0])
    src.fill(makeReal[D](1))
    sequester Halo(g), Async:
      src.exchange()
      within Accelerator:
        let
          v = src.view(Read)
          s = g.view(Read)
        var d = dst.view(WriteDiscard)
        parallel for n in full.sites(Packed): d[n] = v[n -> s[0]]
      if which == "pendingRefresh": src.refresh()
      else:
        within Host: discard src.view(Write)
  of "missingHalo", "staleHalo", "wrongStencil", "expiredStencil", "noHalo",
     "editedStencil":
    let g = full.newStencil()
    var
      src = full.newField(Real[D])
      dst = src.newLike()

    discard g.add([1, 0])
    finishStencil(g)
    src.fill(makeReal[D](1.0))
    if which == "noHalo": g.exchange(src)
    sequester Halo(g):
      if which != "missingHalo": g.exchange(src)
      let other = full.newStencil()
      discard other.add([0, 1])
      finishStencil(other)
      var saved: StencilCore
      within Host: saved = g.view(Read)
      if which == "editedStencil":
        discard g.add([-1, 0])
        finishStencil(g)
      if which == "staleHalo": src.fill(makeReal[D](2.0))
      within Host:
        let p = src.view(Read)
        var d = dst.view(WriteDiscard)
        let s = if which == "expiredStencil": saved
                elif which == "wrongStencil": other.view(Read)
                else: g.view(Read)
        parallel for n in full.sites(Packed): d[n] = p[n -> s[0]]
  of "period": discard newLattice([0, 8])
  of "mpisize": discard newLattice([8, 8], mpi = [2, 1])
  of "lanes": discard newLattice([16, 8], simd = [1, 1])
  of "mask": discard full.newCheckerboardLattice(mask = [0, 1], checkerDim = 0)
  of "oddaxis": discard newLattice([16, 5]).newCheckerboardLattice()
  of "family": discard latticeMap(full, newLattice([16, 8]))
  of "finer": discard latticeMap(full.coarsen([2, 1]), full)
  of "block": discard full.coarsen([3, 1])
  of "blockTarget":
    let
      coarse = full.coarsen([2, 1])
      other = full.coarsen([1, 2])
    var
      u = full.newField(Real[D])
      c = other.newField(Real[D])
    within Host:
      var w = u.view(WriteDiscard)
      parallel for n in full.sites(Packed): w[n] = makeReal[D](1.0)
    within Host:
      let r = u.view(Read)
      c.reduce(coarse) for n in full.sites(Packed):
        return r[n]
  of "displacement":
    let stencil = full.newStencil()
    discard stencil.add([1])
  of "mismatch", "parity", "source", "held":
    let another = newLattice([16, 8])
    var
      src = full.newField(Real[D])
      wrong = another.newField(Real[D])

    src.fill(makeReal[D](2.0))
    if which == "mismatch":
      within Accelerator: wrong = src
    elif which == "parity":
      var
        evenField = half.newField(Real[D])
        oddField = half.newField(Real[D])

      pickCheckerboard(Even, evenField, src)
      pickCheckerboard(Odd, oddField, src)
      within Host: evenField = oddField
    else:
      let stencil = full.newStencil:
        east: [1, 0]

      sequester Halo(stencil):
        if which == "source":
          wrong.fill(makeReal[D](1.0))
          wrong.exchange()
        else:
          src.exchange()
          var dst = src.newLike()
          within Host:
            let
              v = src.view(Read)
              s = stencil.view(Read)
            var d = dst.view(WriteDiscard)

            parallel for n in full.sites(Dense): d[n] = v[n -> s.east]
            discard src.view(Write)
  else: panic("unknown test")

remix.init()
run(paramStr(1))
remix.finalize()
