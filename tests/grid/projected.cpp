/*
file: tests/grid/projected.cpp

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
using namespace Grid;

int main(int argc, char** argv) {
  Grid_init(&argc, &argv);
  {
    int ranks;
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    GridCartesian grid(Coordinate(std::vector<int>{16,8}),
                       Coordinate(std::vector<int>{1,vComplexD::Nsimd()}),
                       Coordinate(std::vector<int>{ranks,1}));
    LatticeFermionD src(&grid);
    for (int i=0; i<grid.lSites(); ++i) {
      Coordinate x(2);
      Lexicographic::CoorFromIndex(x, i, grid._ldimensions);
      int g = x[0]+grid._lstart[0]+16*(x[1]+grid._lstart[1]);
      SpinColourVectorD site;
      for (int spin=0; spin<4; ++spin)
        for (int color=0; color<Nc; ++color)
          site()(spin)(color) = ComplexD((g+2*spin+3*color)%19, (3*g+spin-color+7)%11-5);
      pokeLocalSite(site, src, x);
    }
    std::vector<double> samples(24*grid.gSites());
    for (int leg=0; leg<2; ++leg) {
      LatticeFermionD shifted(&grid);
      shifted = Cshift(src, leg, leg==0 ? 1 : -1);
      for (int i=0; i<grid.lSites(); ++i) {
        Coordinate x(2);
        Lexicographic::CoorFromIndex(x, i, grid._ldimensions);
        int g = x[0]+grid._lstart[0]+16*(x[1]+grid._lstart[1]);
        SpinColourVectorD site;
        HalfSpinColourVectorD half;
        peekLocalSite(site, shifted, x);
        if (leg==0) spProjXp(half, site);
        else spProjYm(half, site);
        for (int spin=0; spin<2; ++spin) {
          for (int color=0; color<Nc; ++color) {
            int base = 24*g+12*leg+6*spin+2*color;
            samples[base] = half()(spin)(color).real();
            samples[base+1] = half()(spin)(color).imag();
          }
        }
      }
    }
    grid.GlobalSumVector(samples.data(), samples.size());
    if (grid.IsBoss())
      for (size_t i=0; i<samples.size(); ++i)
        std::cout << "sample " << i << " " << samples[i] << "\n";
  }
  Grid_finalize();
}
