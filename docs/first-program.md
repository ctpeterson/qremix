<!-- Copyright (c) 2026 Curtis Taylor Peterson. MIT License; see LICENSE. -->

# Your first QrEmiX program

Save this as `laplacian.nim` in the QrEmiX checkout. It computes the second difference along the first axis of a periodic 8 × 8 lattice. [Prerequisites](install.md)

```nim
import qremix

proc main() =
  let
    lattice = newLattice([8, 8], mpi = [remix.worldSize, 1])
    stencil = lattice.newStencil(axialStencil(2))
  var
    ramp = lattice.newField(Real[D])
    laplacian = lattice.newField(Real[D])

  within Accelerator:
    var output = ramp.view(WriteDiscard)

    parallel for n in lattice.sites(Dense):
      let coords = lattice.globalCoords(n, UnsetParity)
      output[n] = makeReal[D](coords[0])

  sequester Halo(stencil):
    ramp.exchange()

    within Accelerator:
      let
        input = ramp.view(Read)
        near = stencil.view(Read)
      var output = laplacian.view(WriteDiscard)

      parallel for n in lattice.sites(Packed):
        output[n] = input[n -> near.forward[0]] +
          input[n -> near.backward[0]] - 2.0*input[n]

  print norm2(laplacian)

remix.init()
main()
remix.finalize()
```

Run from the checkout.

```sh
./remix run laplacian.nim -n 1 -t 2
./remix run laplacian.nim -n 2 -t 2
```

Both runs print `1024.0`. The stencil produces 8 and −8 in the two columns where the coordinate wraps, and zero elsewhere. With two ranks, `Halo` supplies the neighbours across the rank boundary. [Stencils](qremix.md#parity-and-neighbours) · [GPU targets](build.md#choosing-a-target)
