# QrEmiX

QrEmiX ("Remix" for short) is a portable lattice field theory framework that reworks the design of [https://github.com/jcosborn/qex](Quantum EXpressions) (QEX) around syntactic elegenance, performance, and portability. Its core structures combine ideas from both QEX and [https://github.com/paboyle/Grid](Grid). It is written entirely in (https://github.com/nim-lang/nimony)[Nimony], a modern implementation of the elegant (https://nim-lang.org)[Nim] programming language. 

Understanding that researchers these days deploy agentic workflows to write their code, Remix is intended to make writing software in this manner safe, inspectable, and performant. 

Remix is currently under development. 

Below is an example of Remix's basic idioms. 

```nim
import qremix
import std/syncio

proc main() =
  remixInit()
  
  let lattice = newLattice([16, 8]) # construct lattice

  # fields are constructed from lattice; double-precision complex scalar field here
  var x = lattice.newField(Complex[D])
  var y = lattice.newField(Complex[D])
  
  within Accelerator: # execution context for running on accelerator devices like GPUs
    var xv = x.view(WriteDiscard)

    # "parallel for" statements compile to GPU kernels in Accelerator context
    parallel for n in lattice.sites(Dense): # iterate over all sites
      xv[n] = complex[D](float64(globalLinear(lattice, n, UnsetParity)))
  
  within Accelerator:
    y = 2.0*x + x # classic (fused) whole-field operations
  
  within Accelerator:
    # this is a more verbose way of calculating y = 2.0*x + x
    var xv = x.view(Read)
    var yv = y.view(Write)

    parallel for n in lattice.sites(Packed): # iterate over packed lattice sites
      yv[n] = 2.0*xv[n] + xv[n] # yv[n] is coalesced write, xv[n] is coalesced read
  
  within Host: # execution context for running on host device
    # y = 2.0*x + x can also be calculated on the host
    var xv = x.view(Read)
    var yv = y.view(Write)

    # "parallel for" compiles to threaded OpenMP loop in Host context
    parallel for n in lattice.sites(Packed):
      yv[n] = 2.0*xv[n] + xv[n]

  let shifted = Cshift(y, 0, 1)
  let total = sum(shifted)
  
  if worldRank() == 0: echo total.re
  
  remixFinalize()

main()
```


