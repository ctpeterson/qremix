/*
file: tests/rng/testu01/battery.c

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

/* TestU01 by Pierre L'Ecuyer and Richard Simard supplies the batteries.
 * The standalone and site-interleaved modes follow Peter Boyle's Grid driver
 * (https://github.com/paboyle/Grid). See ATTRIBUTION.md.
 */
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if __has_include(<testu01/bbattery.h>)
#include <testu01/bbattery.h>
#include <testu01/gofw.h>
#else
#include <bbattery.h>
#include <gofw.h>
#endif

_Static_assert(UINT_MAX == UINT32_MAX, "TestU01 requires 32-bit unsigned int");

static unsigned int next_word(void) {
    static uint32_t words[32768];
    static size_t pos, count;
    if (pos == count) {
        count = fread(words, sizeof(words[0]), 32768, stdin);
        if (count == 0) {
            fputs("RNG input stopped before the battery completed\n", stderr);
            exit(2);
        }
        pos = 0;
    }
    return words[pos++];
}

int main(int argc, char **argv) {
    if (argc != 3 && argc != 4) return 2;
    /* Test numbers used by TestU01 1.2.3 in its Repeat* interfaces. */
    static const struct {
        const char *name;
        int tests;
        void (*full)(unif01_Gen *);
        void (*repeat)(unif01_Gen *, int *);
    } batteries[] = {
        {"SmallCrush", 10, bbattery_SmallCrush, bbattery_RepeatSmallCrush},
        {"Crush", 96, bbattery_Crush, bbattery_RepeatCrush},
        {"BigCrush", 106, bbattery_BigCrush, bbattery_RepeatBigCrush}
    };
    size_t i = 0;
    while (i < sizeof(batteries)/sizeof(batteries[0]) &&
           strcmp(argv[1], batteries[i].name) != 0) ++i;
    if (i == sizeof(batteries)/sizeof(batteries[0])) return 2;

    unif01_Gen *gen = unif01_CreateExternGenBits(argv[2], next_word);
    if (argc == 4) {
        char *end;
        long number = strtol(argv[3], &end, 10);
        if (*end || number < 1 || number > batteries[i].tests) return 2;
        int repeats[107] = {0};
        repeats[number] = 1;
        batteries[i].repeat(gen, repeats);
    } else {
        batteries[i].full(gen);
    }
    unif01_DeleteExternGenBits(gen);

    int suspect = 0;
    for (int i = 0; i < bbattery_NTests; ++i) {
        double p = bbattery_pVal[i];
        if (p >= 0 && (p < gofw_Suspectp || p > 1 - gofw_Suspectp))
            ++suspect;
    }
    printf("TestU01 result: %d statistics, %d suspect\n", bbattery_NTests, suspect);
    /* Reserve a distinct status for a completed run. TestU01 can also call
     * exit(EXIT_FAILURE) itself if a numerical or setup error prevents a test. */
    return suspect ? 3 : 0;
}
