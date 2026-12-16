#!/usr/bin/env python3
# file: tests/ci_run.py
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

"""Run a CI suite from the project root, sharing compiled modules within each worker."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from queue import Empty, SimpleQueue
import shutil
import subprocess
import tempfile
import time

from ci_join import group_tests, joined_source


MPI_AREAS = {'backend', 'comms', 'layout', 'io', 'solvers'}
MPI_EXTRA = {
    Path('tests/field/treductions.nim'),
    Path('tests/field/treduceloops.nim'),
    Path('tests/field/tslices.nim'),
    Path('tests/rng/tgridengines.nim'),
}


def plan(suite):
    if suite == 'variants':
        return ['lanes1', 'lanes8', 'diagnostics', 'eager', 'rebuilds']

    # Divide every test discovered by nimble test between core and linalg.
    # The second MPI implementation repeats a subset of core.
    sources = sorted(p for p in Path('tests').glob('*/t*.nim') if p.is_file())
    if suite == 'mpi':
        sources = [p for p in sources if p.parent.name in MPI_AREAS or p in MPI_EXTRA]
    else:
        sources = [p for p in sources if (p.parent.name == 'linalg') == (suite == 'linalg')]
    groups = group_tests(sources)
    if not groups or sorted(p for group in groups for p in group) != sources:
        raise SystemExit(f'Incomplete or duplicate test coverage for {suite}')

    # Start large programs early. Workers take the next group as they finish.
    return sorted(groups, key=lambda g: sum(p.stat().st_size for p in g), reverse=True)


def label(case):
    return case if isinstance(case, str) else ' '.join(map(str, case))


def toolchain():
    # Resolve this before assigning a private XDG_CACHE_HOME. Workers share
    # the pinned compiler but must never race to install it.
    cache = Path(os.environ.get('XDG_CACHE_HOME', Path.home() / '.cache'))
    root = Path(os.environ.get('NIMONY_ROOT', cache / 'qremix/nimony')).resolve()
    if not os.access(root / 'bin/nimony', os.X_OK):
        raise SystemExit(f'No Nimony in {root}. Run nimble toolchain or set NIMONY_ROOT.')
    return str(root)


def trim_cache(cache, variant):
    # A compile-time evaluation may add hundreds of MiB to the program's
    # cache. Reclaim whole caches only between builds. A variant has no
    # subsequent builds with the same flags.
    if not cache.is_dir():
        return
    if not variant:
        size = subprocess.check_output(['du', '-sk', cache]).split()[0]
        if int(size) < 4 * 1024 * 1024:
            return
        print(f'Resetting {cache} at 4 GiB', flush=True)
    shutil.rmtree(cache)


def run(cases, jobs, directory=Path('build/ci')):
    nimony = toolchain()
    queue = SimpleQueue()
    for case in cases:
        queue.put(case)
    directory.mkdir(parents=True, exist_ok=True)

    def worker(number):
        failed = []
        with tempfile.TemporaryDirectory(dir=directory, prefix='worker-') as tmp:
            work = Path(tmp).resolve().relative_to(Path.cwd())
            env = dict(os.environ, NIMONY_ROOT=nimony, REMIX_TEST_DIR=str(work),
                       XDG_CACHE_HOME=str(work.absolute() / 'cache'),
                       NIMBLE_DIR=str(work.absolute() / 'nimble'))
            while True:
                try:
                    case = queue.get_nowait()
                except Empty:
                    return failed
                variant = isinstance(case, str)
                source = case if variant else joined_source(case, work / 'join')
                env['REMIX_TEST_CASE'] = str(source)
                name = label(case)
                print(f'[{number}] Testing {name}', flush=True)
                start = time.monotonic()
                result = subprocess.run(['nimble', '-n', 'test'], env=env, text=True,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                seconds = time.monotonic() - start
                if result.returncode:
                    failed.append(name)
                    print(f'[{number}] FAILED {name} ({seconds:.1f}s)\n{result.stdout}', flush=True)
                else:
                    print(f'[{number}] Passed {name} ({seconds:.1f}s)', flush=True)
                trim_cache(work / 'nimcache', variant)

    count = min(jobs, len(cases))
    with ThreadPoolExecutor(max_workers=count) as pool:
        return [name for failures in pool.map(worker, range(count)) for name in failures]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('suite', choices=['core', 'linalg', 'variants', 'mpi'])
    parser.add_argument('--jobs', type=int, default=2, help='parallel workers (default 2)')
    parser.add_argument('--list', action='store_true', help='show the groups without building')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')

    cases = plan(args.suite)
    if args.list:
        for case in cases:
            print(label(case))
        return
    failures = run(cases, args.jobs)
    if failures:
        raise SystemExit('Failed: ' + '; '.join(failures))
    print(f'{args.suite}: all {len(cases)} groups passed')


if __name__ == '__main__':
    main()
