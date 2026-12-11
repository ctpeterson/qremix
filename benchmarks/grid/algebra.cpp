/*
file: benchmarks/grid/algebra.cpp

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
*/

// Arithmetic on whole fields.
//
// This program uses Grid (https://github.com/paboyle/Grid), which has its own
// license. See ATTRIBUTION.md.

#include "bench.h"

using namespace benchmarks;

typedef Lattice<iScalar<iScalar<iScalar<vRealD>>>> RealField;

int main(int argc, char **argv) {
  init(argc, argv);
  {
    GridCartesian *grid = cartesian();
    GridCartesian *reals = SpaceTimeGrid::makeFourDimGrid(
      GridDefaultLatt(), GridDefaultSimd(Nd, vRealD::Nsimd()),
      GridDefaultMpi());
    GridParallelRNG rng(grid), realRng(reals);
    rng.SeedFixedIntegers({1});
    realRng.SeedFixedIntegers({1});

    RealField x(reals), y(reals), z(reals);
    LatticeColourVectorD p(grid), q(grid), r(grid);
    LatticeColourMatrixD a(grid), b(grid), c(grid);
    gaussian(realRng, x);
    gaussian(realRng, y);
    gaussian(rng, p);
    gaussian(rng, q);
    gaussian(rng, a);
    gaussian(rng, b);

    double number = 0;
    ComplexD product = 0;
    bench("real axpy", [&] { z = 0.75*x + y; });
    bench("real norm", [&] { number = norm2(x); });
    bench("vector axpy", [&] { r = 0.75*p + q; });
    bench("vector norm", [&] { number = norm2(p); });
    bench("vector inner product", [&] { product = innerProduct(p, q); });
    bench("matrix product", [&] { c = a*b; });
    bench("matrix vector", [&] { r = a*p; });
    bench("adjoint matrix vector", [&] { r = adj(a)*p; });
    bench("matrix sum", [&] { auto total = sum(a); (void)total; });
    bench("time slices", [&] {
      std::vector<LatticeColourVectorD::scalar_object> slices;
      sliceSum(p, slices, 3);
    });
    bench("shift x", [&] { r = Cshift(p, 0, 1); });
    bench("shift t", [&] { r = Cshift(p, 3, 1); });
  }
  Grid_finalize();
}
