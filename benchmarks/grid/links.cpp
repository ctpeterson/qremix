/*
file: benchmarks/grid/links.cpp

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

// SU(3) gauge fields: plaquettes, forces, smearing, flow and a trajectory of
// molecular dynamics.
//
// This program uses Grid (https://github.com/paboyle/Grid), which has its own
// license. See ATTRIBUTION.md.

#include "bench.h"

using namespace benchmarks;

typedef WilsonLoops<PeriodicGimplD> Loops;

const double Beta = 6.0;

int main(int argc, char **argv) {
  init(argc, argv);
  {
    GridCartesian *grid = cartesian();
    LatticeGaugeFieldD u(grid), v(grid), f(grid), p(grid);
    FieldMetaData header;
    NerscIO::readConfiguration(u, header, configuration());

    double number = 0;
    bench("plaquette", [&] { number = Loops::avgPlaquette(u); });
    report("plaquette", number);

    // With this coupling, its force is that of the other libraries.
    WilsonGaugeActionD action(Beta);
    bench("force", [&] { action.deriv(u, f); });
    report("force", norm2(f));

    v = u;
    bench("link update", [&] { PeriodicGimplD::update_field(f, v, -0.1); });
    v = u;
    PeriodicGimplD::update_field(f, v, -0.1);
    report("link update", Loops::avgPlaquette(v));

    Smear_Stout<PeriodicGimplD> stout(0.1);
    bench("stout smearing", [&] { stout.smear(v, u); });
    report("stout smearing", Loops::avgPlaquette(v));

    WilsonFlow<PeriodicGimplD> flow(0.01, 1);
    flow.resetActions();
    flow.smear(v, u);
    report("flow step", Loops::avgPlaquette(v));
    bench("flow step", [&] { flow.smear(v, u); });

    WilsonFlow<PeriodicGimplD> longer(0.05, 20);
    longer.resetActions();
    longer.smear(v, u);
    bench("topological charge", [&] { number = Loops::TopologicalCharge(v); });
    report("topological charge", number);

    // Ten leapfrog steps, with a momentum that comes from the links
    const double time = 0.02;
    LatticeColourMatrixD link(grid);
    auto energy = [&] {
      return norm2(p) +
        Beta*6*grid->gSites()*(1.0 - Loops::avgPlaquette(v));
    };
    auto kick = [&](double time) {
      action.deriv(v, f);
      p = p - time*f;
    };
    bench("trajectory", [&] {
      v = u;
      for (int mu = 0; mu < Nd; ++mu) {
        link = Ta(PeekIndex<LorentzIndex>(u, mu));
        PokeIndex<LorentzIndex>(p, link, mu);
      }
      double before = energy();
      kick(0.5*time);
      for (int i = 1; i <= 10; ++i) {
        PeriodicGimplD::update_field(p, v, time);
        kick(i < 10 ? time : 0.5*time);
      }
      number = energy() - before;
    });
    report("trajectory", number);

    // The staples from a field with a halo, as in Grid's improved actions
    bench("force in a padded cell", [&] {
      static PaddedCell cell(1, grid);
      static Loops::StaplePaddedAllWorkspace space;
      std::vector<LatticeColourMatrixD> links(Nd, grid), staples(Nd, grid);
      std::vector<LatticeColourMatrixD> padded;
      for (int mu = 0; mu < Nd; ++mu) {
        links[mu] = PeekIndex<LorentzIndex>(u, mu);
        padded.push_back(cell.ExchangePeriodic(links[mu]));
      }
      Loops::StaplePaddedAll(staples, padded, cell, space.getStencil(cell));
      for (int mu = 0; mu < Nd; ++mu) {
        link = Ta(links[mu]*staples[mu]);
        PokeIndex<LorentzIndex>(f, link, mu);
      }
    });
    report("force in a padded cell", norm2(f));
  }
  Grid_finalize();
}
