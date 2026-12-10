/*
file: benchmarks/matmul/grid_matmul.cpp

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
#include <ctime>

using namespace Grid;
using Site = iMatrix<vComplexD,3>;

static double seconds() {
  if (omp_get_max_threads()!=1) return omp_get_wtime();
  timespec t;
  if (clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t)) std::abort();
  return double(t.tv_sec) + 1.e-9 * double(t.tv_nsec);
}

int main(int argc, char** argv) {
  Grid_init(&argc,&argv);
  {
    GridCartesian grid(GridDefaultLatt(),GridDefaultSimd(4,vComplexD::Nsimd()),GridDefaultMpi());
    Lattice<Site> a(&grid), b(&grid), c(&grid);
    Site::scalar_object left, right;
    for (int i=0; i<3; ++i) {
      for (int j=0; j<3; ++j) {
        left(i,j)=ComplexD(1+2*i-j,i+j);
        right(i,j)=ComplexD(j+1,1-i);
      }
    }
    a=left;
    b=right;
    auto multiply=[&] { c=a*b; };
    multiply();
    int reps=1;
    while (true) {
      double begin=seconds();
      for (int i=0; i<reps; ++i) multiply();
      if (seconds()-begin>=0.06) break;
      reps*=2;
    }
    for (int batch=0; batch<7; ++batch) {
      double begin=seconds();
      for (int i=0; i<reps; ++i) multiply();
      std::printf("seconds %.12g\n",(seconds()-begin)/reps);
    }
    auto total=sum(c);
    for (int i=0; i<3; ++i) {
      for (int j=0; j<3; ++j) {
        ComplexD expected(0,0);
        for (int k=0; k<3; ++k) expected+=left(i,k)*right(k,j);
        if (total(i,j)!=expected*double(grid.gSites())) std::abort();
      }
    }
  }
  Grid_finalize();
}
