/*
file: tests/rng/reference/grid_engines.cpp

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

// Generate the integer fixtures in tgridengines.nim independently with the
// C++ standard engines and Grid's MILC and SITMO engines. This program uses
// Grid (https://github.com/paboyle/Grid). See ATTRIBUTION.md.
#include <cstdint>
#include <cstdio>
#include <random>
#include <Grid/milc_rng/MilcRng.h>
#include <Grid/sitmo_rng/sitmo_prng_engine.hpp>

template<class Engine>
void samples(const char *name, Engine engine) {
    const auto a = engine();
    const auto b = engine();
    engine.discard(709);
    const auto c = engine();
    std::printf("%s %llu %llu %llu\n", name, (unsigned long long)a,
                (unsigned long long)b, (unsigned long long)c);
}

int main() {
    constexpr uint64_t seed = UINT64_C(0xfedcba9876543210);
    constexpr uint64_t index = UINT64_C(0x100000007);
    std::seed_seq pair{uint32_t(seed), uint32_t(seed >> 32)};
    std::seed_seq site{uint32_t(seed), uint32_t(seed >> 32),
                       uint32_t(index), uint32_t(index >> 32)};
    samples("mt-scalar", std::mt19937(1234));
    samples("mt-site", std::mt19937(site));
    samples("ranlux-scalar", std::ranlux48(1234));
    samples("ranlux-site", std::ranlux48(site));
    samples("sitmo-scalar", sitmo::prng_engine(1234U));
    sitmo::prng_engine parallel(pair);
    parallel.discardhi(index);
    samples("sitmo-site", parallel);
    using V7 = MilcRng::MilcRngEngine<MilcRng::MilcRngType::MilcRngV7>;
    samples("milc7-site", V7(uint32_t(seed), uint32_t(index)));
}
