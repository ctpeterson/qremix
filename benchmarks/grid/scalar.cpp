/*
file: benchmarks/grid/scalar.cpp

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

// The φ⁴ theory on four dimensions.
//
// This program uses Grid (https://github.com/paboyle/Grid), which has its own
// license. See ATTRIBUTION.md.

#include "bench.h"

using namespace benchmarks;

typedef ScalarImplTypes<vRealD> Impl;
typedef Impl::Field Field;

int main(int argc, char **argv) {
  init(argc, argv);
  {
    GridCartesian *grid = SpaceTimeGrid::makeFourDimGrid(
      GridDefaultLatt(), GridDefaultSimd(Nd, vRealD::Nsimd()),
      GridDefaultMpi());
    Field start(grid), momentum(grid), phi(grid), p(grid), f(grid);
    typedef Field::scalar_object Site;
    fill(start, [](const Coordinate &at) {
      Site site;
      site()()() = 0.1*(benchmarks::number(at)%11) - 0.5;
      return site;
    });
    fill(momentum, [](const Coordinate &at) {
      Site site;
      int k = benchmarks::number(at);
      site()()() = 0.1*(k*k%13) - 0.6;
      return site;
    });

    ScalarAction<Impl> action(0.5, 1.0);
    double number = 0;
    bench("scalar action", [&] { number = action.S(start); });
    report("scalar action", number);

    bench("scalar force", [&] { action.deriv(start, f); });
    report("scalar force", norm2(f));

    const double time = 0.05;
    auto kick = [&](double time) {
      action.deriv(phi, f);
      p = p - time*f;
    };
    bench("scalar trajectory", [&] {
      phi = start;
      p = momentum;
      double before = 0.5*norm2(p) + action.S(phi);
      kick(0.5*time);
      for (int i = 1; i <= 10; ++i) {
        phi = phi + time*p;
        kick(i < 10 ? time : 0.5*time);
      }
      number = 0.5*norm2(p) + action.S(phi) - before;
    });
    report("scalar trajectory", number);
  }
  Grid_finalize();
}
