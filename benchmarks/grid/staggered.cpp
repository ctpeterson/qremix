/*
file: benchmarks/grid/staggered.cpp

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

// Staggered fermions: the naive operator, the improved one with three-link
// hops, and an even-odd solver.
//
// This program uses Grid (https://github.com/paboyle/Grid), which has its own
// license. See ATTRIBUTION.md.

#include "bench.h"

using namespace benchmarks;

typedef NaiveStaggeredFermionD Naive;
typedef ImprovedStaggeredFermionD Improved;
typedef Naive::FermionField Field;

int main(int argc, char **argv) {
  init(argc, argv);
  {
    GridCartesian *grid = cartesian();
    GridRedBlackCartesian *half = SpaceTimeGrid::makeFourDimRedBlackGrid(grid);
    LatticeGaugeFieldD u(grid);
    FieldMetaData header;
    NerscIO::readConfiguration(u, header, configuration());

    Field x(grid), y(grid);
    fill(x, [](const Coordinate &at) {
      Field::scalar_object site;
      double sign = 1.0;
#ifdef GRID_MILC_PHASES
      // Change to the signs of the other libraries.
      if (at[3]*(at[0] + at[1] + at[2])%2) sign = -1.0;
#endif
      for (int c = 0; c < Nc; ++c) site()()(c) = sign*pattern(at, c);
      return site;
    });

    const double mass = 0.1;
#ifdef GRID_MILC_PHASES
    StaggeredImplParams periodic(std::vector<Complex>(Nd, 1.0));
#else
    StaggeredImplParams periodic;
#endif
    Naive naive(u, *grid, *half, mass, 1.0, 1.0, periodic);
    bench("staggered", [&] { naive.Dhop(x, y, DaggerNo); });
    report("staggered", norm2(y));

    Improved improved(u, u, *grid, *half, mass, 9.0/8.0, -1.0/24.0, 1.0,
                      periodic);
    bench("improved staggered", [&] { improved.Dhop(x, y, DaggerNo); });
    report("improved staggered", norm2(y));

    // (m² - D²) on even sites
    Field b(half), solution(half);
    pickCheckerboard(Even, b, x);
    SchurStaggeredOperator<Naive, Field> matrix(naive);
    ConjugateGradient<Field> solve(1.0e-8, 5000);
    bench("staggered solve", [&] {
      solution = Zero();
      solution.Checkerboard() = Even;
      solve(matrix, b, solution);
    });
    report("staggered iterations", solve.IterationsToComplete);
    report("staggered solve", norm2(solution));
  }
  Grid_finalize();
}
