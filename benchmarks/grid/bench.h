/*
file: benchmarks/grid/bench.h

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

// Time pieces of code, and print what they computed to compare it with the
// other libraries.
//
// This program uses Grid (https://github.com/paboyle/Grid), which has its own
// license. See ATTRIBUTION.md.

#pragma once

#include <Grid/Grid.h>
#include <cstdio>
#include <string>
#include <vector>

namespace benchmarks {

using namespace Grid;

const double Warmup = 0.3; // Seconds. Processors speed up when they work.
const double Batch = 0.06;
const int Batches = 7;

inline bool root() { return CartesianCommunicator::RankWorld() == 0; }

inline double now() { return usecond()*1.0e-6; }

inline double together(double x) {
  CartesianCommunicator::BroadcastWorld(0, &x, sizeof(x));
  return x;
}

// Time the body. All ranks do this together.
template <class Body> void bench(const char *name, Body body) {
  int calls = 0, batch = -1, reps = 1;
  double begun = 0, start = 0;
  while (true) {
    CartesianCommunicator::BarrierWorld();
    double time = together(now());
    ++calls;
    if (batch < 0) {
      // The first call prepares what later ones reuse.
      if (calls == 2) start = time;
      if (calls > 2 && time - start > Warmup) {
        double each = (time - start)/(calls - 2);
        reps = std::max(1, int(Batch/each));
        batch = each > 0.5 ? Batches - 3 : 0;
      }
    } else {
      if (root()) printf("time %s %.17g\n", name, (time - begun)/reps);
      ++batch;
    }
    if (batch >= Batches) break;
    begun = together(now());
    for (int call = 0; call < reps; ++call) body();
  }
  if (root()) fflush(stdout);
}

// A number that every library should compute
inline void report(const char *name, double value) {
  if (root()) printf("value %s %.17g\n", name, value);
}

inline std::string directory, sides;

// PROGRAM LATTICE RANKS DIRECTORY [Grid options]
inline void init(int argc, char **argv) {
  if (argc < 4) {
    printf("usage: PROGRAM LATTICE RANKS DIRECTORY [Grid options]\n");
    exit(1);
  }
  sides = argv[1];
  directory = argv[3];
  static std::vector<std::string> words = {
    argv[0], "--grid", argv[1], "--mpi", argv[2], "--log", "NoMessage"
  };
  for (int i = 4; i < argc; ++i) words.push_back(argv[i]);
  static std::vector<char *> pointers;
  for (auto &word : words) pointers.push_back(&word[0]);
  int count = pointers.size();
  pointers.push_back(nullptr); // MPI expects that at the end.
  char **list = pointers.data();
  Grid_init(&count, &list);
}

inline std::string configuration() {
  return directory + "/links" + sides + ".nersc";
}

inline std::string path(const char *name) { return directory + "/" + name; }

inline GridCartesian *cartesian() {
  return SpaceTimeGrid::makeFourDimGrid(
    GridDefaultLatt(), GridDefaultSimd(Nd, vComplexD::Nsimd()),
    GridDefaultMpi());
}

// Set each site to what the function of its coordinates returns.
template <class Field, class Site> void fill(Field &field, Site site) {
  GridBase *grid = field.Grid();
  autoView(view, field, CpuWrite);
  thread_for(i, grid->lSites(), {
    Coordinate at(Nd), global(Nd);
    Lexicographic::CoorFromIndex(at, i, grid->LocalDimensions());
    for (int mu = 0; mu < Nd; ++mu) {
      global[mu] = at[mu] + grid->LocalStarts()[mu];
    }
    auto value = site(global);
    pokeLocalSite(value, view, at);
  });
}

// The number from which the test fields are made
inline int number(const Coordinate &at) {
  return at[0] + 3*at[1] + 5*at[2] + 7*at[3];
}

inline ComplexD pattern(const Coordinate &at, int color) {
  int k = number(at);
  return ComplexD(0.1*((k + color)%11) - 0.5, 0.1*((k*k + 2*color)%13) - 0.6);
}

}
