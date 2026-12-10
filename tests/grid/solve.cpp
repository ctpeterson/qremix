/*
file: tests/grid/solve.cpp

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

// Independent Grid implementation of the two-component periodic Laplacian.
// This program uses Grid (https://github.com/paboyle/Grid), which has its own
// license. See ATTRIBUTION.md.
#include <Grid/Grid.h>
#include <iomanip>
using namespace Grid;
using Tensor = iVector<vComplexD,2>;
using Field = Lattice<Tensor>;
struct Laplacian : LinearOperatorBase<Field> {
  void OpDiag(const Field& x,Field& y) override { y = 6.0*x; }
  void OpDir(const Field& x,Field& y,int mu,int shift) override { y = -Cshift(x,mu,shift); }
  void OpDirAll(const Field& x,std::vector<Field>& y) override {
    for(int d=0;d<2;++d) for(int s=0;s<2;++s) OpDir(x,y[2*d+s],d,1-2*s);
  }
  void Op(const Field& x,Field& y) override {
    OpDiag(x,y);
    for(int d=0;d<2;++d) {
      y = y - Cshift(x,d,1);
      y = y - Cshift(x,d,-1);
    }
  }
  void AdjOp(const Field& x,Field& y) override { Op(x,y); }
  void HermOp(const Field& x,Field& y) override { Op(x,y); }
  void HermOpAndNorm(const Field& x,Field& y,RealD& d,RealD& n) override {
    Op(x,y); d=real(innerProduct(x,y)); n=norm2(y);
  }
};

int main(int argc,char** argv) {
  Grid_init(&argc,&argv);
  {
    int ranks;
    MPI_Comm_size(MPI_COMM_WORLD,&ranks);
    GridCartesian grid(Coordinate(std::vector<int>{16,8}),Coordinate(std::vector<int>{1,vComplexD::Nsimd()}),Coordinate(std::vector<int>{ranks,1}));
    Field exact(&grid),rhs(&grid),sol(&grid);
    for(int i=0;i<grid.lSites();++i) {
      Coordinate x(2),g(2);
      Lexicographic::CoorFromIndex(x,i,grid._ldimensions);
      for(int d=0;d<2;++d) g[d]=x[d]+grid._processor_coor[d]*grid._ldimensions[d];
      Tensor::scalar_object v;
      for(int c=0;c<2;++c) v(c)=ComplexD((3*g[0]+g[0]*g[1]+2*g[1]+c)%19-9,
                                          (2*g[0]+g[1]*g[1]+3*c)%13-6);
      pokeLocalSite(v,exact,x);
    }
    Laplacian op;
    op.Op(exact,rhs);
    sol=Zero();
    ConjugateGradient<Field> solve(1.0e-10,1000);
    solve(op,rhs,sol);
    std::vector<double> samples(8*grid.gSites());
    for(int i=0;i<grid.lSites();++i) {
      Coordinate x(2),g(2);
      Lexicographic::CoorFromIndex(x,i,grid._ldimensions);
      for(int d=0;d<2;++d) g[d]=x[d]+grid._processor_coor[d]*grid._ldimensions[d];
      Tensor::scalar_object b,z;
      peekLocalSite(b,rhs,x); peekLocalSite(z,sol,x);
      for(int c=0;c<2;++c) {
        int base=8*(g[0]+16*g[1])+4*c;
        samples[base]=b(c).real(); samples[base+1]=b(c).imag();
        samples[base+2]=z(c).real(); samples[base+3]=z(c).imag();
      }
    }
    grid.GlobalSumVector(samples.data(),samples.size());
    if(grid.IsBoss()) {
      std::cout << std::setprecision(17);
      for(size_t i=0;i<samples.size();++i) std::cout<<"sample "<<i<<" "<<samples[i]<<"\n";
      std::cout<<"iterations "<<solve.IterationsToComplete<<"\n";
    }
  }
  Grid_finalize();
}
