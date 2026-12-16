# file: tests/ci_join.py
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

"""Compile compatible CI tests as modules sharing a single MPI session."""

from pathlib import Path
from textwrap import indent


# Only combine reviewed programs with the standard one- and two-rank runs,
# no relative imports, and no dependence on a fresh process. Keep import,
# session, allocator and file tests separate. New tests start out standalone.
GROUPS = (
    ('backend', 'tdense texecution texecution_tensor tkernels'),
    ('comms', 'tshifts tstencilconstruction tstencilpatterns'),
    ('field', 'tcopies telementary tgroups tpackedproducts tprecisionfields treductions tslices'),
    ('field', 'tblocks tchoices texpressions treduceloops tupdates'),
    ('smooth', 'tsmooth ttypes'),
)


def group_tests(sources: list[Path]) -> list[tuple[Path, ...]]:
    """Group only the selected programs, including for partial MPI suites."""
    membership = {}
    for index, (area, names) in enumerate(GROUPS):
        for name in names.split():
            path = Path('tests', area, name + '.nim')
            if path in membership or not path.is_file():
                raise ValueError(f'Duplicate or missing member of ci_join.GROUPS: {path}')
            membership[path] = index

    groups = {}
    for source in sources:
        key = membership.get(source, source)
        groups.setdefault(key, []).append(source)
    return [tuple(group) for group in groups.values()]


def joined_source(group: tuple[Path, ...], work: Path) -> Path:
    """Give each test its own module scope and call its body from a driver."""
    if len(group) == 1:
        return group[0]
    # Nim ignores underscores and most differences in identifier case.
    names = {source.stem.replace('_', '').lower() for source in group}
    if len(names) != len(group) or group_tests(list(group)) != [group]:
        raise ValueError(f'Invalid or conflicting joined tests: {group}')

    work.mkdir(parents=True, exist_ok=True)
    imports = ['import qremix']
    calls = ['remix.init()']
    for source in group:
        text = source.read_text()
        # Preserve each module's imports and declarations. Only the statements
        # inside the standard session become a procedure on the generated copy.
        declarations, sep, body = text.partition('\nremix.init()\n')
        end = 'remix.finalize()\n'
        if (not sep or not body.endswith('\n' + end) or 'isMainModule' in text
                or text.count('remix.init(') != 1 or text.count('remix.finalize(') != 1):
            raise ValueError(f'{source} needs a standalone run. Remove it from ci_join.GROUPS.')

        module = declarations + '\nproc joinedRun*() =\n' + indent(body.removesuffix(end), '  ')
        (work / source.name).write_text(module)
        imports.append(f'import {source.stem}')
        calls.extend([f'print "Testing {source}"', f'{source.stem}.joinedRun()'])

    driver = work / f'joined{group[0].stem}.nim'
    driver.write_text('\n'.join([*imports, *calls, 'remix.finalize()', '']))
    return driver
