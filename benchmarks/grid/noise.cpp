/*
file: benchmarks/grid/noise.cpp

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

// Random numbers.
//
// This program uses Grid (https://github.com/paboyle/Grid), which has its own
// license. See ATTRIBUTION.md.

#include "bench.h"

using namespace benchmarks;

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

    Lattice<iScalar<iScalar<iScalar<vRealD>>>> x(reals);
    LatticeColourVectorD v(grid);
    LatticeColourMatrixD link(grid);
    LatticeGaugeFieldD p(grid);
    bench("real noise", [&] { gaussian(realRng, x); });
    bench("vector noise", [&] { gaussian(rng, v); });
    bench("momenta", [&] {
      for (int mu = 0; mu < Nd; ++mu) {
        SU3::GaussianFundamentalLieAlgebraMatrix(rng, link);
        PokeIndex<LorentzIndex>(p, link, mu);
      }
    });
  }
  Grid_finalize();
}
