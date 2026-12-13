#[
file: src/qremix/linalg.nim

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

## Dense linear algebra on the matrices of one site, and many of the same
## algorithms on whole fields of them. Each algorithm has one name for every
## group, algebra and general matrix, and the type of a matrix selects its
## method. The site procedures run in kernels on every backend; many have a
## procedure of the same name on fields (linalg/fields.nim), which applies
## it at every site. With them come the operations on numbers of scalars.nim
## and the operation counts of algebraflops.nim, which the site modules
## export. `import qremix` includes it. See "Site linear algebra" in
## docs/qremix.md.
##
## The routines of the GPU vendors' BLAS and LAPACK are a separate, explicit
## import, qremix/linalg/vendor, since it links those libraries.

import qremix/linalg/basics
import qremix/linalg/norms
import qremix/linalg/generators
import qremix/linalg/algebraprojections
import qremix/linalg/groupprojections
import qremix/linalg/representations
import qremix/linalg/adjoint
import qremix/linalg/deviation
import qremix/linalg/exponentials
import qremix/linalg/expderivatives
import qremix/linalg/logarithms
import qremix/linalg/cayley
import qremix/linalg/powers
import qremix/linalg/inverses
import qremix/linalg/factorizations
import qremix/linalg/eigensystems
import qremix/linalg/hermitian
import qremix/linalg/polar
import qremix/linalg/pseudoinverses
import qremix/linalg/subgroups
import qremix/linalg/compressed
import qremix/linalg/random
import qremix/linalg/fields

export basics, norms, generators, algebraprojections, groupprojections
export representations, adjoint, deviation, exponentials, expderivatives
export logarithms, cayley, powers, inverses, factorizations, eigensystems
export hermitian, polar, pseudoinverses, subgroups, compressed, random
export fields
