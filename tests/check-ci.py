#!/usr/bin/env python3
# file: tests/check-ci.py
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

"""Check CI coverage, joined programs and scheduling without a compiler."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from subprocess import CompletedProcess
import tempfile
from threading import Barrier
import unittest
from unittest.mock import patch

from ci_join import joined_source
from ci_run import plan, run, trim_cache


class CheckCI(unittest.TestCase):
    def test_coverage(self):
        def sources(suite):
            return [p for group in plan(suite) for p in group]

        programs = sorted(p for p in Path('tests').glob('*/t*.nim') if p.is_file())
        core = sources('core')
        linalg = sources('linalg')
        self.assertCountEqual(core + linalg, programs)
        self.assertCountEqual(linalg, [p for p in programs if p.parent.name == 'linalg'])
        mpi = [p for p in core if p.parent.name in {'backend', 'comms', 'layout',
                                                    'io', 'solvers'}]
        mpi.extend(Path('tests/field', name + '.nim')
                   for name in ('treductions', 'treduceloops', 'tslices'))
        mpi.append(Path('tests/rng/tgridengines.nim'))
        self.assertCountEqual(sources('mpi'), mpi)
        self.assertCountEqual(plan('variants'),
                              ['eager', 'lanes1', 'lanes8', 'diagnostics', 'rebuilds'])

    def test_drivers(self):
        special = {'trandom', 'ttensors', 'tneighbours', 'tstencil',
                   'tfieldio', 'tmemory'}
        for suite in ('core', 'linalg', 'mpi'):
            with tempfile.TemporaryDirectory() as tmp:
                for group in plan(suite):
                    source = joined_source(group, Path(tmp))
                    if len(group) == 1:
                        self.assertEqual(source, group[0])
                        continue
                    self.assertTrue(special.isdisjoint(p.stem for p in group))
                    lines = source.read_text().splitlines()
                    calls = [f'{p.stem}.joinedRun()' for p in group]
                    self.assertEqual([line for line in lines if line.endswith('()')],
                                     ['remix.init()', *calls, 'remix.finalize()'])

    def test_reject_changed_session(self):
        group = next(group for group in plan('core') if len(group) > 1)
        changed = group[0].read_text().replace('remix.init()', 'remix.init(options)')
        with tempfile.TemporaryDirectory() as tmp, patch.object(Path, 'read_text', return_value=changed):
            with self.assertRaisesRegex(ValueError, 'standalone'):
                joined_source(group, Path(tmp))

    @patch('ci_run.subprocess.check_output', side_effect=[b'1024', b'4194304'])
    def test_cache(self, usage):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            cache = Path(tmp) / 'nimcache'
            cache.mkdir()
            trim_cache(cache, variant=False)
            self.assertTrue(cache.is_dir())
            trim_cache(cache, variant=False)
            self.assertFalse(cache.exists())
            cache.mkdir()
            trim_cache(cache, variant=True)
            self.assertFalse(cache.exists())
            self.assertEqual(usage.call_count, 2)

    @patch('ci_run.toolchain', return_value='compiler')
    def test_workers(self, compiler):
        cases = plan('variants')
        started = Barrier(2, timeout=5)
        calls = []

        def nimble(command, *, env, **kwargs):
            self.assertEqual(command, ['nimble', '-n', 'test'])
            case = env['REMIX_TEST_CASE']
            self.assertEqual(env['NIMONY_ROOT'], 'compiler')
            root = Path(env['REMIX_TEST_DIR'])
            self.assertFalse(root.is_absolute())
            self.assertTrue(root.is_dir())
            for key in ('NIMBLE_DIR', 'XDG_CACHE_HOME'):
                self.assertIn(root.resolve(), Path(env[key]).parents)
            calls.append((case, root))
            if case in cases[:2]:
                started.wait()  # Both workers must be available at the same time.
            return CompletedProcess(command, int(case == 'lanes8'), 'test output')

        output = StringIO()
        with patch('ci_run.subprocess.run', nimble), redirect_stdout(output):
            self.assertEqual(run(cases, 2), ['lanes8'])
        compiler.assert_called_once()
        self.assertIn('test output', output.getvalue())
        self.assertCountEqual([case for case, _ in calls], cases)
        roots = {root for _, root in calls}
        self.assertEqual(len(roots), 2)
        self.assertFalse(any(root.exists() for root in roots))


if __name__ == '__main__':
    unittest.main()
