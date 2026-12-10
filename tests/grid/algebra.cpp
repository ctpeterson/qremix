/*
file: tests/grid/algebra.cpp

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

// Exercise Grid's own tensor operations and collect each component in coordinate order.
// This program uses Grid (https://github.com/paboyle/Grid), which has its own
// license. See ATTRIBUTION.md.
#include <Grid/Grid.h>
#include <iomanip>
using namespace Grid;
using MatrixSite = iMatrix<vComplexD,2>;
using VectorSite = iVector<vComplexD,2>;
using ScalarSite = iScalar<vComplexD>;

static void append(std::vector<double> &components, ComplexD z) {
  components.push_back(z.real());
  components.push_back(z.imag());
}

int main(int argc, char **argv) {
  Grid_init(&argc, &argv);
  {
    int ranks;
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    GridCartesian grid(Coordinate(std::vector<int>{16,8}),
                       Coordinate(std::vector<int>{1,vComplexD::Nsimd()}),
                       Coordinate(std::vector<int>{ranks,1}));
    Lattice<MatrixSite> a(&grid), h(&grid), gram(&grid);
    Lattice<VectorSite> v(&grid), product(&grid);
    Lattice<ScalarSite> traces(&grid);
    for (int i=0; i<grid.lSites(); ++i) {
      Coordinate x(2);
      Lexicographic::CoorFromIndex(x, i, grid._ldimensions);
      const int g0=x[0]+grid._processor_coor[0]*grid._ldimensions[0];
      const int g1=x[1]+grid._processor_coor[1]*grid._ldimensions[1];
      MatrixSite::scalar_object m;
      VectorSite::scalar_object w;
      for (int r=0; r<2; ++r) {
        w(r)=ComplexD((2*g0+g1+r)%7-2, (g0+g1+3*r)%9-4);
        for (int c=0; c<2; ++c)
          m(r,c)=ComplexD((g0+2*g1+5*r+c)%13-6, (3*g0+g1+r+2*c)%11-5);
      }
      pokeLocalSite(m, a, x);
      pokeLocalSite(w, v, x);
    }
    h=adj(a);
    gram=h*a;
    product=h*v;
    traces=trace(a);
    std::vector<double> samples(14*grid.gSites());
    for (int i=0; i<grid.lSites(); ++i) {
      Coordinate x(2);
      Lexicographic::CoorFromIndex(x, i, grid._ldimensions);
      const int g0=x[0]+grid._processor_coor[0]*grid._ldimensions[0];
      const int g1=x[1]+grid._processor_coor[1]*grid._ldimensions[1];
      MatrixSite::scalar_object m;
      VectorSite::scalar_object w;
      ScalarSite::scalar_object t;
      peekLocalSite(m, h, x);
      peekLocalSite(w, product, x);
      peekLocalSite(t, traces, x);
      std::vector<double> site;
      for (int r=0; r<2; ++r)
        for (int c=0; c<2; ++c) append(site, m(r,c));
      for (int r=0; r<2; ++r) append(site, w(r));
      append(site, t());
      std::copy(site.begin(), site.end(), samples.begin()+14*(g0+16*g1));
    }
    grid.GlobalSumVector(samples.data(), samples.size());
    for (int axis=0; axis<2; ++axis)
      for (const auto &plane : sliceSum(gram, axis))
        for (int r=0; r<2; ++r)
          for (int c=0; c<2; ++c) append(samples, plane(r,c));
    if (grid.IsBoss()) {
      std::cout << std::setprecision(17);
      for (size_t i=0; i<samples.size(); ++i) std::cout << "sample " << i << " " << samples[i] << "\n";
    }
  }
  Grid_finalize();
}
