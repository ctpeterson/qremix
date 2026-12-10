/*
file: tests/grid/geometry.cpp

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
    int ranks, rank;
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    int nx = ranks == 4 ? 2 : ranks;
    Coordinate procs(std::vector<int>{nx, ranks/nx});
    Coordinate lanes(std::vector<int>{2, 2});
    Coordinate shape(std::vector<int>{16, 16});
    Coordinate mask(std::vector<int>{1, 0});
    GridCartesian full(shape, lanes, procs);
    GridRedBlackCartesian half(&full, mask, 0);
    Lattice<iScalar<vRealD>> src(&full), shifted(&full);
    shifted = Zero();
    for (int i=0; i<full.lSites(); ++i) {
      Coordinate x(2);
      Lexicographic::CoorFromIndex(x, i, full._ldimensions);
      int gx = x[0] + full._lstart[0], gy = x[1] + full._lstart[1];
      iScalar<double> v;
      v() = gx+16*gy;
      pokeLocalSite(v, src, x);
    }
    // The pinned Grid aborts in Scatter_plane_merge for an odd red-black
    // shift on a direction split by both SIMD and MPI. Its full-field shift
    // provides an independent coordinate oracle for the two QrEmiX half fields.
    Lattice<iScalar<vRealD>> first(&full), second(&full);
    first = Cshift(src, 0, 3);
    second = Cshift(first, 1, -2);
    for (int p : {Even, Odd}) {
      Lattice<iScalar<vRealD>> field(&half);
      pickCheckerboard(p, field, second);
      setCheckerboard(shifted, field);
    }
    std::vector<double> samples(7*full.gSites());
    for (int i=0; i<full.lSites(); ++i) {
      Coordinate x(2), g(2);
      Lexicographic::CoorFromIndex(x, i, full._ldimensions);
      for (int d=0; d<2; ++d) g[d] = x[d]+full._lstart[d];
      iScalar<double> result;
      peekLocalSite(result, shifted, x);
      const int b = 7*(g[0]+16*g[1]);
      samples[b] = rank;
      samples[b+1] = full.oIndex(x);
      samples[b+2] = full.iIndex(x);
      int owner, outer, lane;
      half.GlobalCoorToRankIndex(owner, outer, lane, g);
      samples[b+3] = outer;
      samples[b+4] = lane;
      samples[b+5] = half.CheckerBoard(g);
      samples[b+6] = result();
    }
    full.GlobalSumVector(samples.data(), samples.size());
    if (full.IsBoss()) {
      for (size_t i=0; i<samples.size(); ++i)
        std::cout << "sample " << i << " " << samples[i] << "\n";
    }
  }
  Grid_finalize();
}
