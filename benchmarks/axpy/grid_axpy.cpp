/*
file: benchmarks/axpy/grid_axpy.cpp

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

// This program uses Grid (https://github.com/paboyle/Grid), which has its own
// license. See ATTRIBUTION.md.
#include <Grid/Grid.h>
#include <cstdio>
#include <omp.h>

using namespace Grid;
int main(int argc,char** argv) {
  Grid_init(&argc,&argv);
  {
    GridCartesian grid(GridDefaultLatt(),GridDefaultSimd(4,vRealD::Nsimd()),GridDefaultMpi());
    LatticeRealD x(&grid), y(&grid), z(&grid);
    x=1.25; y=0.5;
    auto axpy=[&] { z=0.75*x+y; };
    axpy();
    int reps=1;
    while (true) {
      double begin=omp_get_wtime();
      for (int i=0;i<reps;++i) axpy();
      if (omp_get_wtime()-begin>=0.06) break;
      reps*=2;
    }
    for (int batch=0;batch<7;++batch) {
      double begin=omp_get_wtime();
      for (int i=0;i<reps;++i) axpy();
      std::printf("seconds %.12g\n",(omp_get_wtime()-begin)/reps);
    }
    double total=real(TensorRemove(sum(z)));
    if (total!=1.4375*grid.gSites()) std::abort();
  }
  Grid_finalize();
}
