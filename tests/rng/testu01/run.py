#!/usr/bin/env python3
# file: tests/rng/testu01/run.py
#
# The MIT License (MIT)
#
# Copyright (c) 2026 Curtis Taylor Peterson
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Run TestU01 batteries on QrEmiX scalar streams and round-robin site streams."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shlex
import subprocess
import sys

here = Path(__file__).resolve().parent
root = here.parents[2]
engines = ('philox', 'threefry', 'milc6', 'fuel', 'milc7', 'mrg32k3a',
           'mt19937', 'ranlux48', 'sitmo', 'counted-milc', 'counted-mrg',
           'concat-milc', 'concat-mrg')
batteries = ('SmallCrush', 'Crush', 'BigCrush')


def build(output, prefix):
    cc = shlex.split(os.environ.get('CC', 'clang'))
    includes = []
    libraries = []
    libdirs = []
    if prefix:
        for path in [prefix/'include', prefix/'include/testu01']:
            includes.extend(['-I', str(path)])
        # Distribution packages can split headers and libraries by architecture.
        multi = subprocess.run(cc + ['-print-multiarch'], capture_output=True,
                               text=True).stdout.strip()
        if multi:
            includes.extend(['-I', str(prefix/'include'/multi)])
        for path in [prefix/'lib'/multi, prefix/'lib64', prefix/'lib']:
            if path.is_dir():
                libdirs.append(str(path))
                libraries.extend(['-L', str(path), '-Wl,-rpath,' + str(path)])
    errors = []
    for deps in (['-ltestu01probdist', '-ltestu01mylib'],
                 ['-lprobdist', '-lmylib']):
        cmd = cc + ['-std=c11', '-O2', *includes, str(here/'battery.c'),
                    '-o', str(output/'battery'), *libraries, '-ltestu01',
                    *deps, '-lm']
        attempt = subprocess.run(cmd, capture_output=True, text=True)
        if attempt.returncode == 0:
            break
        errors.append(attempt.stderr)
    else:
        raise RuntimeError('Install TestU01 or set TESTU01_PREFIX.\n'
                           + '\n'.join(errors))
    subprocess.run(['nimony', 'c', '-d:remixBackend=cpu',
                    '--nimcache:' + str(output/'nimcache'),
                    '-o:' + str(output/'words'), str(here/'words.nim')],
                   cwd=root, check=True)
    return libdirs


def run_case(case, output, seed, env, number):
    battery, engine, mode = case
    label = f'{battery}-{engine}-{mode}-{seed}'
    if number is not None:
        label += f'-test-{number}'
    driver = [output/'battery', battery, label]
    if number is not None:
        driver.append(str(number))
    report = output/(label + '.log')
    with report.open('w') as log:
        with subprocess.Popen([output/'words', engine, mode, str(seed)],
                              stdout=subprocess.PIPE, stderr=log, env=env) as rng:
            try:
                with subprocess.Popen(driver,
                                      stdin=rng.stdout, stdout=log, stderr=log, env=env) as test:
                    rng.stdout.close()
                    code = test.wait()
            finally:
                if rng.poll() is None:
                    rng.terminate()
                    try:
                        rng.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        rng.kill()
    status = {0: 'completed', 3: 'suspect statistics'}.get(code, 'run error')
    print(f'{label}: {status} ({report})', flush=True)
    return {0: 0, 3: 1}.get(code, 2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--engine', choices=('all', *engines), default='all')
    p.add_argument('--mode', choices=('both', 'scalar', 'sites'), default='both')
    p.add_argument('--battery', choices=('all', *batteries),
                   default=os.environ.get('BATTERY', 'SmallCrush'))
    p.add_argument('--test', type=int, metavar='NUMBER',
                   help='run only the numbered test of the selected battery')
    p.add_argument('--seed', type=int, default=17)
    p.add_argument('--jobs', type=int, default=1)
    p.add_argument('--prefix', type=Path, default=os.environ.get('TESTU01_PREFIX'))
    p.add_argument('--output', type=Path, default=root/'build/rng/testu01')
    args = p.parse_args()
    if args.jobs < 1 or not 0 <= args.seed < 2**64:
        p.error('jobs must be positive and the seed must fit in uint64')
    if args.battery not in ('all', *batteries):
        p.error('unknown BATTERY')
    if args.test is not None:
        limits = {'SmallCrush': 10, 'Crush': 96, 'BigCrush': 106}
        if args.battery not in limits or not 1 <= args.test <= limits[args.battery]:
            p.error('choose one battery and a test number within its range')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    libdirs = build(output, args.prefix.resolve() if args.prefix else None)
    env = {**os.environ, 'OMP_NUM_THREADS': '1'}
    if libdirs:
        key = 'DYLD_LIBRARY_PATH' if sys.platform == 'darwin' else 'LD_LIBRARY_PATH'
        env[key] = os.pathsep.join(libdirs + ([env[key]] if env.get(key) else []))
    cases = [(b, e, m)
             for b in (batteries if args.battery == 'all' else [args.battery])
             for e in (engines if args.engine == 'all' else [args.engine])
             for m in (['scalar', 'sites'] if args.mode == 'both' else [args.mode])]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(lambda c: run_case(c, output, args.seed, env, args.test), cases))
    return 2 if any(r not in (0, 1) for r in results) else int(any(results))


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        print(error, file=sys.stderr)
        sys.exit(2)
