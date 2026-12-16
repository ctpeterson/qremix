#[
file: src/qremix/linalg/fields.nim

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

## The door from whole fields to the site algorithms of qremix/linalg. A
## site function of a matrix has a procedure of the same name on fields of
## those matrices and on fields of vectors of them, such as gauge fields,
## which applies the in-house site function at every site, in packed loops
## on the device or the threads of each rank (sitewise.nim). Those that are
## smooth are smooth procedures, whose tangents and cotangents are fields of
## general matrices; their tangents and cotangents are procedures on fields
## as well. By category:
##
## - fieldexponentials.nim: exp, dexp and its inverse
## - fieldlogarithms.nim: log
## - fieldcayley.nim: the Cayley map, its inverse, dcay and its inverse
## - fieldpowers.nim: powers and geodesics
## - fieldalgebras.nim: projections onto algebras, coordinates and back, the
##   adjoint action, other representations, and Haar and Gaussian fields
## - fielddecompositions.nim: inverses, determinants, polar decompositions,
##   projections onto groups, functions of Hermitian matrices and spectra
##
## ```nim
## import qremix/linalg/fields
##
## let u = exp(p)                          # p a field of su(3) on each link
## var reverse = newFunctor(Cotangent)
## discard reverse.apply action(exp(p))
## ```
##
## Nothing here calls a vendor's library: their routines copy matrices into
## their own layouts, which packed site code does not need to do. They are a
## separate, explicit import, qremix/linalg/vendor.

import qremix/linalg/sitewise
import qremix/linalg/fieldexponentials
import qremix/linalg/fieldlogarithms
import qremix/linalg/fieldcayley
import qremix/linalg/fieldpowers
import qremix/linalg/fieldalgebras
import qremix/linalg/fielddecompositions

export sitewise, fieldexponentials, fieldlogarithms, fieldcayley, fieldpowers,
  fieldalgebras, fielddecompositions
