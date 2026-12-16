#!/usr/bin/env python3
# file: tests/check-source.py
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

"""Check the project's source headers, attribution and Nimony formatting."""

from pathlib import Path
import re
import sys


root = Path(__file__).resolve().parents[1]
license_lines = (root / 'LICENSE').read_text().splitlines()
qex_notice = next(line for line in license_lines
                  if line.endswith('James C. Osborn'))
upstream_licenses = {
    Path('src/qremix/rng/generators/milc.nim'): 'MILC.txt',
    Path('src/qremix/rng/generators/sitmo.nim'): 'SITMO.txt',
}
design_sources = {
    'Grid': 'https://github.com/paboyle/Grid',
    'QUDA': 'https://github.com/lattice/quda',
    'PETSc': 'https://petsc.org/',
}
source_types = {
    '.nim', '.nims', '.nimble', '.py', '.c', '.cpp', '.h', '.hpp', '.inc',
    '.yml', '.yaml',
}


def attribution():
    """Read the paths for design credits and QEX copyright notices."""
    credits = {name: set() for name in design_sources}
    qex = set()
    section = ''
    for line in (root / 'ATTRIBUTION.md').read_text().splitlines():
        if line.startswith('## '):
            section = line[3:]
        if not line.startswith('| '):
            continue
        cells = line.strip('|').split('|')
        names = re.findall(r'`([^`]+)`', cells[-1])
        project = cells[0].strip() if section == 'Axial stencils' else section
        if project in credits:
            for name in names:
                path = Path(name)
                if path.parts[0] != 'tests':
                    path = Path('src/qremix') / path
                credits[project].add(path)
        elif section == 'QEX' and names:
            directory = cells[0].strip(' `')
            qex.update(Path(directory, name) for name in names)
    return credits, qex


def check_header(path, lines, includes_qex):
    notice = [line for line in license_lines
              if includes_qex or line != qex_notice]
    if path in upstream_licenses:
        license_file = root / 'licenses' / upstream_licenses[path]
        holder = license_file.read_text().splitlines()[0]
        notice.insert(notice.index('', 2), holder)
    body = [f'file: {path.as_posix()}', '', *notice]
    if path.suffix == '.nim':
        expected = ['#[', *body, ']#']
    elif path.suffix in {'.c', '.cpp', '.h', '.hpp', '.inc'}:
        expected = ['/*', *body, '*/']
    else:
        expected = ['# ' + line if line else '#' for line in body]

    start = int(bool(lines) and lines[0].startswith('#!'))
    end = start + len(expected)
    if lines[start:end] != expected:
        yield f'{path}: expected the project header and listed copyright holders'
    elif path.suffix == '.nim':
        docs = lines[end:end + 2]
        if len(docs) != 2 or docs[0] or not docs[1].startswith('## '):
            yield f'{path}: follow the header with a blank line and module docs'


def main():
    credits, qex = attribution()
    paths = {Path('qremix.nimble')}
    for directory in ['src', 'benchmarks', 'tests', '.github/workflows']:
        paths.update(p.relative_to(root) for p in (root / directory).rglob('*')
                     if p.suffix in source_types and p.is_file())

    errors = []
    for project, files in credits.items():
        if not files:
            errors.append(f'ATTRIBUTION.md: no paths credited to {project}')
    for path in sorted(qex.union(*credits.values()) - paths):
        errors.append(f'{path}: file listed in ATTRIBUTION.md is missing')
    for path in sorted(paths):
        source = (root / path).read_text()
        lines = source.splitlines()
        errors.extend(check_header(path, lines, path in qex))
        uses_grid = path.suffix == '.cpp' and '#include <Grid/' in source
        for project, files in credits.items():
            if path in files or (project == 'Grid' and uses_grid):
                if design_sources[project] not in source or 'ATTRIBUTION.md' not in source:
                    errors.append(f'{path}: missing the {project} attribution reference')
        if path.suffix == '.nim':
            for number, line in enumerate(lines, 1):
                location = f'{path}:{number}'
                if len(line) > 80 or '\t' in line or line.rstrip() != line:
                    errors.append(f'{location}: check width, tabs and spaces')
                code = line.partition('#')[0]
                if re.match(r'^\s*import\s+.*[\[,]', code):
                    errors.append(f'{location}: import one module per line')
                if re.search(r'\.newField\(\s*float(?:32|64)\s*[,)]', code):
                    errors.append(f'{location}: use Real[S] or Real[D] sites')
    if errors:
        sys.exit('\n'.join(errors))


if __name__ == '__main__':
    main()
