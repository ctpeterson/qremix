/*
file: benchmarks/grid/wilson.cpp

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

// Wilson fermions: the operator and an even-odd solver.
//
// This program uses Grid (https://github.com/paboyle/Grid), which has its own
// license. See ATTRIBUTION.md.

#include "bench.h"

using namespace benchmarks;

typedef WilsonFermionD Wilson;
typedef Wilson::FermionField Field;

void source(Field &x, int spin) {
  fill(x, [=](const Coordinate &at) {
    Field::scalar_object site = Zero();
    for (int c = 0; c < Nc; ++c) site()(spin)(c) = pattern(at, c);
    return site;
  });
}

int main(int argc, char **argv) {
  init(argc, argv);
  {
    GridCartesian *grid = cartesian();
    GridRedBlackCartesian *half = SpaceTimeGrid::makeFourDimRedBlackGrid(grid);
    LatticeGaugeFieldD u(grid);
    FieldMetaData header;
    NerscIO::readConfiguration(u, header, configuration());

    Field x(grid), y(grid);
    Wilson wilson(u, *grid, *half, 0.1);
    source(x, 0);
    bench("wilson", [&] { wilson.M(x, y); });

    // The sum over the spins of the source is the same for any γ matrices.
    double total = 0;
    for (int spin = 0; spin < Ns; ++spin) {
      source(x, spin);
      wilson.M(x, y);
      total += norm2(y);
    }
    report("wilson", total);

    // M†M on even sites, where M is the Schur complement
    Field b(half), solution(half);
    pickCheckerboard(Even, b, x);
    SchurDiagMooeeOperator<Wilson, Field> matrix(wilson);
    ConjugateGradient<Field> solve(1.0e-8, 5000);
    bench("wilson solve", [&] {
      solution = Zero();
      solution.Checkerboard() = Even;
      solve(matrix, b, solution);
    });
    report("wilson iterations", solve.IterationsToComplete);
  }
  Grid_finalize();
}
