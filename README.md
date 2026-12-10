# QrEmiX

QrEmiX is a portable lattice field theory framework based on [https://github.com/jcosborn/qex](QEX) and [https://github.com/paboyle/Grid](Grid). 

QrEmiX ("remix" for short) is a Nimony library for computing on distributed Cartesian lattices. A field assigns a real number, complex number, vector or matrix to each site. The same numerical procedure can run on an OpenMP team or an accelerator. QrEmiX distributes the lattice over MPI ranks and folds sites into SIMD lanes.

```nim
import qremix
import std/syncio

proc main() =
  remixInit()
  
  let lattice = newLattice([16, 8])
  var x = lattice.newField(Complex[D])
  var y = lattice.newField(Complex[D])
  
  within Accelerator:
    var v = x.view(WriteDiscard)
    parallel for n in lattice.sites(All):
      v[n] = complex[D](float64(globalLinear(lattice, n, UnsetParity)))
  
  within Accelerator:
    y = 2.0*x + x
  
  let shifted = Cshift(y, 0, 1)
  let total = sum(shifted)
  
  if worldRank() == 0: echo total.re
  
  remixFinalize()

main()
```

Packed arithmetic, explicit site loops, checkerboard transfers and finite-displacement stencils share the same domain and storage. Each rank belongs to a job communicator and a node-local communicator. Local halo traffic uses shared memory or GPU peer copies where the hardware supports them. Off-node halo traffic uses the job communicator.

The existing `DiracFermion()` and `HalfFermion()` constructors produce fields of nested spin and color vectors. Their components use the same views, site loops and projected halo exchange as other tensors.

Build QrEmiX with Nimony. With the toolchain installed, run `make ex0` and `OMP_NUM_THREADS=2 mpiexec -n 2 ./bin/ex0`. The example sums an even/odd field after a periodic shift and prints 10240.

[Installation](INSTALL.md) · [Build and test commands](BUILD.md) · [Nimony API and runtime](docs/nimony.md)
