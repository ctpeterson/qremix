#[
file: src/qremix/field/groups/sets.nim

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

## The groups and Lie algebras that a matrix can be in, and the names of the
## matrices and vectors in them.
##
## A matrix in a group is an ordinary `Matrix`, with the same components,
## layout and packing: its type only says which set it is in, so that a
## procedure such as `lieAlgebraProjection` or `exp` can take it whatever it
## is, and do what that set needs. Each name takes the precision and the size
## of the matrix, as `Matrix[Complex[D], 3]` does, and optionally the
## representation, which is otherwise the fundamental one:
##
## ```nim
## var
##   u: SpecialUnitaryMatrix[D, 3]                 # SU(3)
##   p: SpecialUnitaryAlgebraMatrix[D, 3]          # su(3)
##   a: SpecialUnitaryMatrixIn[D, 8, Adjoint]        # SU(3), adjoint
##   o: SpecialOrthogonalMatrix[S, 4]              # SO(4), single precision
##   psi: SpecialUnitaryVector[D, 3]               # a color vector
## ```
##
## The size is that of the matrix, so SU(3) in the adjoint representation is
## 8 by 8. The numbers are complex for unitary and symplectic groups, and real
## for orthogonal ones; every representation keeps the numbers of its group.
##
## An element of a Lie algebra is the matrix X whose exponential is in the
## group, as in Lie theory: antisymmetric for orthogonal groups, antihermitian
## for unitary and symplectic ones, and traceless for special unitary ones. It
## is the "traceless antihermitian" matrix of lattice codes, and i times the
## Hermitian one of physics texts.
##
## A symplectic group is compact, Sp(2n) = U(2n) ∩ Sp(2n, C): the unitary U
## with Uᵀ Ω U = Ω, where Ω = [[0, 1], [-1, 0]] in n by n blocks, as in Grid
## (https://github.com/paboyle/Grid) and in Bennett et al., "Symplectic
## lattice gauge theories in the Grid framework", arXiv:2306.11649. Its size
## is 2n. Groups and representations as parameters of a type follow Grid's
## gauge groups; see ATTRIBUTION.md. Every symplectic matrix has determinant
## one, so SpecialSymplecticMatrix is a name for the same set as
## SymplecticMatrix, kept so that each group has its special form.
##
## A vector of a group is an ordinary `Vector` of its numbers, on which the
## group's matrices act: the names only say which.

import qremix/field/tensors

type
  Fundamental* = object
    ## The defining representation, by the matrices of the group themselves
  Adjoint* = object
    ## The action of the group on its Lie algebra, X → U X U⁻¹, in the basis
    ## of its generators
  TwoIndexSymmetric* = object
    ## The action on symmetric tensors of two indices, X → U X Uᵀ, traceless
    ## for orthogonal groups
  TwoIndexAntisymmetric* = object
    ## The action on antisymmetric tensors of two indices, X → U X Uᵀ,
    ## Ω-traceless for symplectic groups

  Orthogonal*[R] = object
    ## O(n), the real matrices with Oᵀ O = 1, in the representation R
  SpecialOrthogonal*[R] = object
    ## SO(n), the orthogonal matrices of determinant one
  Unitary*[R] = object
    ## U(n), the complex matrices with U† U = 1
  SpecialUnitary*[R] = object
    ## SU(n), the unitary matrices of determinant one
  Symplectic*[R] = object
    ## Sp(2n), the unitary matrices with Uᵀ Ω U = Ω
  SpecialSymplectic*[R] = object
    ## Sp(2n) again, whose matrices all have determinant one
  Algebra*[G] = object
    ## The Lie algebra of the group G: the matrices whose exponentials are
    ## in G

  LieGroup* = Orthogonal |
              SpecialOrthogonal |
              Unitary |
              SpecialUnitary |
              Symplectic |
              SpecialSymplectic
    ## The groups

  OrthogonalMatrixIn*[P, N: static[int]; R] =
    TaggedMatrix[Real[P], N, Orthogonal[R]]
  OrthogonalMatrix*[P, N: static[int]] = OrthogonalMatrixIn[P, N, Fundamental]
  SpecialOrthogonalMatrixIn*[P, N: static[int]; R] =
    TaggedMatrix[Real[P], N, SpecialOrthogonal[R]]
  SpecialOrthogonalMatrix*[P, N: static[int]] =
    SpecialOrthogonalMatrixIn[P, N, Fundamental]
  UnitaryMatrixIn*[P, N: static[int]; R] =
    TaggedMatrix[Complex[P], N, Unitary[R]]
  UnitaryMatrix*[P, N: static[int]] = UnitaryMatrixIn[P, N, Fundamental]
  SpecialUnitaryMatrixIn*[P, N: static[int]; R] =
    TaggedMatrix[Complex[P], N, SpecialUnitary[R]]
  SpecialUnitaryMatrix*[P, N: static[int]] =
    SpecialUnitaryMatrixIn[P, N, Fundamental]
  SymplecticMatrixIn*[P, N: static[int]; R] =
    TaggedMatrix[Complex[P], N, Symplectic[R]]
  SymplecticMatrix*[P, N: static[int]] = SymplecticMatrixIn[P, N, Fundamental]
  SpecialSymplecticMatrixIn*[P, N: static[int]; R] =
    TaggedMatrix[Complex[P], N, SpecialSymplectic[R]]
  SpecialSymplecticMatrix*[P, N: static[int]] =
    SpecialSymplecticMatrixIn[P, N, Fundamental]

  OrthogonalAlgebraMatrixIn*[P, N: static[int]; R] =
    TaggedMatrix[Real[P], N, Algebra[Orthogonal[R]]]
  OrthogonalAlgebraMatrix*[P, N: static[int]] =
    OrthogonalAlgebraMatrixIn[P, N, Fundamental]
  SpecialOrthogonalAlgebraMatrixIn*[P, N: static[int]; R] =
    TaggedMatrix[Real[P], N, Algebra[SpecialOrthogonal[R]]]
  SpecialOrthogonalAlgebraMatrix*[P, N: static[int]] =
    SpecialOrthogonalAlgebraMatrixIn[P, N, Fundamental]
  UnitaryAlgebraMatrixIn*[P, N: static[int]; R] =
    TaggedMatrix[Complex[P], N, Algebra[Unitary[R]]]
  UnitaryAlgebraMatrix*[P, N: static[int]] =
    UnitaryAlgebraMatrixIn[P, N, Fundamental]
  SpecialUnitaryAlgebraMatrixIn*[P, N: static[int]; R] =
    TaggedMatrix[Complex[P], N, Algebra[SpecialUnitary[R]]]
  SpecialUnitaryAlgebraMatrix*[P, N: static[int]] =
    SpecialUnitaryAlgebraMatrixIn[P, N, Fundamental]
  SymplecticAlgebraMatrixIn*[P, N: static[int]; R] =
    TaggedMatrix[Complex[P], N, Algebra[Symplectic[R]]]
  SymplecticAlgebraMatrix*[P, N: static[int]] =
    SymplecticAlgebraMatrixIn[P, N, Fundamental]
  SpecialSymplecticAlgebraMatrixIn*[P, N: static[int]; R] =
    TaggedMatrix[Complex[P], N, Algebra[SpecialSymplectic[R]]]
  SpecialSymplecticAlgebraMatrix*[P, N: static[int]] =
    SpecialSymplecticAlgebraMatrixIn[P, N, Fundamental]

  OrthogonalVector*[P, N: static[int]] = Vector[Real[P], N]
  SpecialOrthogonalVector*[P, N: static[int]] = Vector[Real[P], N]
  UnitaryVector*[P, N: static[int]] = Vector[Complex[P], N]
  SpecialUnitaryVector*[P, N: static[int]] = Vector[Complex[P], N]
  SymplecticVector*[P, N: static[int]] = Vector[Complex[P], N]
  SpecialSymplecticVector*[P, N: static[int]] = Vector[Complex[P], N]
