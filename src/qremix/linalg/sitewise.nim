#[
file: src/qremix/linalg/sitewise.nim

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

## The loops of the doors from whole fields to the site algorithms of
## qremix/linalg (fields.nim): a new field like another, and the loops that
## set each site of a field from the sites of one or two others, packed for
## the packed layout and one site at a time for the lexicographic one, in the
## context that runs on the device of the rank, or on its threads.
##
## ```nim
## proc generalOf*[E; N, K: static[int]; G](
##   x: Field[Vector[TaggedMatrix[E, N, G], K]]
## ): Field[Vector[Matrix[E, N], K]] {.untyped.} =
##   result = fieldLike(x, Vector[Matrix[E, N], K])
##   eachLink(result, x, general, K)       # result[n][k] = general(x[n][k])
## ```
##
## eachSite(z, x, f) sets z[n] = f(x[n]), eachSite(z, x, y, f) sets
## z[n] = f(x[n], y[n]), and eachLink does the same on each of the K
## matrices of fields of vectors of them. The forms "With" pass one more
## argument, the same at every site, such as a number or a type, after the
## sites: eachSiteWith(z, u, power, t) sets z[n] = power(u[n], t).

import qremix/backend/execution

proc fieldLike*[T, R](x: Field[T]; site: typedesc[R]): Field[R] {.untyped.} =
  ## A field of sites of type R on the lattice of x, in its layout and with
  ## its parity. It has no contents.
  result = fieldWithLayout(x.lattice, R, x.fieldLayout)
  if x.parity != UnsetParity: result.setParity(x.parity)

template eachSite*(z, x, f: untyped) {.untyped.} =
  ## z[n] = f(x[n]) at every site
  block:
    let l = x.lattice
    within Accelerator:
      let a = x.view(Read)
      var w = z.view(WriteDiscard)
      if x.fieldLayout == AoSoA:
        parallel for n in l.sites(Packed): w[n] = f(a[n])
      else:
        parallel for n in l.sites(Dense): w[n] = f(a[n])

template eachSite*(z, x, y, f: untyped) {.untyped.} =
  ## z[n] = f(x[n], y[n]) at every site
  block:
    let l = x.lattice
    require(x.fieldLayout == y.fieldLayout, "the fields differ in layout")
    within Accelerator:
      let
        a = x.view(Read)
        b = y.view(Read)
      var w = z.view(WriteDiscard)
      if x.fieldLayout == AoSoA:
        parallel for n in l.sites(Packed): w[n] = f(a[n], b[n])
      else:
        parallel for n in l.sites(Dense): w[n] = f(a[n], b[n])

template eachLink*(z, x, f: untyped; links: static[int]) {.untyped.} =
  ## z[n][k] = f(x[n][k]) for each of the links of every site
  block:
    let l = x.lattice
    within Accelerator:
      let a = x.view(Read)
      var w = z.view(WriteDiscard)
      if x.fieldLayout == AoSoA:
        parallel for n in l.sites(Packed):
          for k in 0..<links: w[n][k] = f(a[n][k])
      else:
        parallel for n in l.sites(Dense):
          for k in 0..<links: w[n][k] = f(a[n][k])

template eachLink*(z, x, y, f: untyped; links: static[int]) {.untyped.} =
  ## z[n][k] = f(x[n][k], y[n][k]) for each of the links of every site
  block:
    let l = x.lattice
    require(x.fieldLayout == y.fieldLayout, "the fields differ in layout")
    within Accelerator:
      let
        a = x.view(Read)
        b = y.view(Read)
      var w = z.view(WriteDiscard)
      if x.fieldLayout == AoSoA:
        parallel for n in l.sites(Packed):
          for k in 0..<links: w[n][k] = f(a[n][k], b[n][k])
      else:
        parallel for n in l.sites(Dense):
          for k in 0..<links: w[n][k] = f(a[n][k], b[n][k])

template eachSiteWith*(z, x, f, s: untyped) {.untyped.} =
  ## z[n] = f(x[n], s) at every site
  block:
    let l = x.lattice
    within Accelerator:
      let a = x.view(Read)
      var w = z.view(WriteDiscard)
      if x.fieldLayout == AoSoA:
        parallel for n in l.sites(Packed): w[n] = f(a[n], s)
      else:
        parallel for n in l.sites(Dense): w[n] = f(a[n], s)

template eachSiteWith*(z, x, y, f, s: untyped) {.untyped.} =
  ## z[n] = f(x[n], y[n], s) at every site
  block:
    let l = x.lattice
    require(x.fieldLayout == y.fieldLayout, "the fields differ in layout")
    within Accelerator:
      let
        a = x.view(Read)
        b = y.view(Read)
      var w = z.view(WriteDiscard)
      if x.fieldLayout == AoSoA:
        parallel for n in l.sites(Packed): w[n] = f(a[n], b[n], s)
      else:
        parallel for n in l.sites(Dense): w[n] = f(a[n], b[n], s)

template eachLinkWith*(z, x, f, s: untyped; links: static[int]) {.untyped.} =
  ## z[n][k] = f(x[n][k], s) for each of the links of every site
  block:
    let l = x.lattice
    within Accelerator:
      let a = x.view(Read)
      var w = z.view(WriteDiscard)
      if x.fieldLayout == AoSoA:
        parallel for n in l.sites(Packed):
          for k in 0..<links: w[n][k] = f(a[n][k], s)
      else:
        parallel for n in l.sites(Dense):
          for k in 0..<links: w[n][k] = f(a[n][k], s)

template eachLinkWith*(z, x, y, f, s: untyped; links: static[int]) {.untyped.} =
  ## z[n][k] = f(x[n][k], y[n][k], s) for each of the links of every site
  block:
    let l = x.lattice
    require(x.fieldLayout == y.fieldLayout, "the fields differ in layout")
    within Accelerator:
      let
        a = x.view(Read)
        b = y.view(Read)
      var w = z.view(WriteDiscard)
      if x.fieldLayout == AoSoA:
        parallel for n in l.sites(Packed):
          for k in 0..<links: w[n][k] = f(a[n][k], b[n][k], s)
      else:
        parallel for n in l.sites(Dense):
          for k in 0..<links: w[n][k] = f(a[n][k], b[n][k], s)
