#!/usr/bin/env python3
# file: tests/linalg/exponentialcases.py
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

"""Write exponentialcases.nim: matrices of each algebra and general matrices,
with their exponentials and principal logarithms, for texponentials.nim and
tlogarithms.nim. The references are computed by mpmath in 34 digits
(mpmath.expm and mpmath.logm) and checked against scipy.linalg.expm and
scipy.linalg.logm, which this script reports where they differ.

Run it with numpy 2.3, scipy 1.18 and mpmath 1.3 (or later) from this
directory: python3 exponentialcases.py > exponentialcases.nim
"""

import sys
import warnings
from pathlib import Path

import mpmath as mp
import numpy as np
import scipy.linalg as sl

mp.mp.dps = 34

rng = np.random.default_rng(20261212)
norms = [1e-12, 1e-5, 0.1, 0.5, 0.779, 1.0, 1.41, 1.5, 2.0, 3.0, 6.0, 15.0,
         40.0]
large_norms = [1e-12, 0.1, 0.779, 1.5, 6.0, 40.0]


def scaled(x, norm):
    size = np.linalg.norm(x)
    return x if size == 0 else norm*x/size


def complex_matrix(n):
    return rng.normal(size=(n, n)) + 1j*rng.normal(size=(n, n))


def unitary_algebra(n):
    a = complex_matrix(n)
    return 0.5*(a - a.conj().T)


def special_unitary_algebra(n):
    x = unitary_algebra(n)
    return x - np.trace(x)/n*np.eye(n)


def orthogonal_algebra(n):
    a = rng.normal(size=(n, n))
    return (0.5*(a - a.T)).astype(complex)


def symplectic_algebra(n):
    h = n//2
    a = unitary_algebra(h)
    b = complex_matrix(h)
    b = 0.5*(b + b.T)
    return np.block([[a, b], [-b.conj(), a.conj()]])


def adjoint_su3(x):
    """The 8 by 8 matrix of ad x on the Gell-Mann basis, real"""
    lam = np.zeros((8, 3, 3), complex)
    lam[0][0, 1] = lam[0][1, 0] = 1
    lam[1][0, 1], lam[1][1, 0] = -1j, 1j
    lam[2][0, 0], lam[2][1, 1] = 1, -1
    lam[3][0, 2] = lam[3][2, 0] = 1
    lam[4][0, 2], lam[4][2, 0] = -1j, 1j
    lam[5][1, 2] = lam[5][2, 1] = 1
    lam[6][1, 2], lam[6][2, 1] = -1j, 1j
    lam[7] = np.diag([1, 1, -2])/np.sqrt(3)
    t = lam/2
    m = np.zeros((8, 8))
    for b in range(8):
        c = x@t[b] - t[b]@x
        for a in range(8):
            m[a, b] = (2*np.trace(t[a]@c)).real
    return m.astype(complex)


def special_cases(kind, n):
    """Hard cases: degenerate spectra, the cut of the logarithm, and so on"""
    cases = []
    if kind == 'su' and n == 2:
        for theta in [np.pi, 2*np.pi, np.pi - 1e-7, 1e-9]:
            cases.append(1j*theta*np.array([[1, 0], [0, -1]]))
    if kind == 'su' and n == 3:
        for a in [0.4, 1.3, 2.5]:
            cases.append(1j*np.diag([a, a, -2*a]))       # degenerate
            cases.append(1j*np.diag([-a, -a, 2*a]))      # c0 < 0
        cases.append(1j*np.diag([0.5, -0.5, 0.0]))       # c0 = 0
        cases.append(1j*np.diag([2*np.pi/3, 2*np.pi/3, -4*np.pi/3]))
    if kind == 'so' and n == 3:
        for theta in [np.pi, 2*np.pi, 1e-9]:
            cases.append(theta*np.array([[0, -1, 0], [1, 0, 0], [0, 0, 0]],
                                        complex))
    if kind == 'so' and n == 4:
        z = np.zeros((4, 4), complex)
        z[0, 1], z[1, 0], z[2, 3], z[3, 2] = -1.2, 1.2, -1.2, 1.2
        cases.append(z)                                    # x_ = 0
        cases.append(z*np.array([1, 1, -1, -1])[:, None])  # x+ = 0
    if kind == 'sp' and n == 4:
        for a, b in [(0.7, 0.7), (3.0, 3.0 + 1e-9), (3.0, 0.0), (2.0, 1e-8)]:
            d = 1j*np.diag([a, b])
            z = np.zeros((2, 2))
            cases.append(np.block([[d, z], [z, d.conj()]]))
    if kind == 'u':
        cases.append(1j*np.pi*0.9*np.eye(n))
        cases.append(1j*np.diag(np.linspace(-2.5, 2.5, n)))
    if kind == 'general':
        j = np.diag(np.ones(n - 1), 1).astype(complex)
        cases.append(j)                                  # nilpotent
        cases.append(np.eye(n) + 100*j)                  # non-normal
        cases.append(np.diag(np.linspace(-30, 30, n)).astype(complex))
        cases.append(-0.5*np.eye(n) + 1j*np.diag(np.linspace(-3, 3, n)))
    return cases


def cases(kind, n):
    make = {
        'su': special_unitary_algebra, 'u': unitary_algebra,
        'so': orthogonal_algebra, 'sp': symplectic_algebra,
        'su2adjoint': orthogonal_algebra,
        'su3adjoint': lambda n: adjoint_su3(special_unitary_algebra(3)),
        'general': complex_matrix,
        'real': lambda n: rng.normal(size=(n, n)).astype(complex),
    }[kind]
    result = [np.zeros((n, n), complex)]
    for norm in (norms if n <= 4 else large_norms):
        if kind in ('general', 'real') and norm > 15:
            continue
        result.append(scaled(make(n), norm))
    return result + special_cases(kind, n)


def wrapped(m, indent):
    """The entries as Nim floats, in lines of at most 80 columns"""
    numbers = []
    for z in m.flatten():
        numbers += [repr(float(z.real)), repr(float(z.imag))]
    lines, line = [], indent + '['
    for k, x in enumerate(numbers):
        x += ']' if k == len(numbers) - 1 else ','
        if len(line) + 1 + len(x) > 78:
            lines.append(line)
            line = indent + ' ' + x
        else:
            line += ('' if line.endswith('[') else ' ') + x
    return '\n'.join(lines + [line])


def exact(f, m):
    r = f(mp.matrix(m.tolist()))
    n = m.shape[0]
    return np.array([[complex(r[i, j]) for j in range(n)] for i in range(n)])


def differ(a, b):
    return np.linalg.norm(a - b)/max(np.linalg.norm(b), 1e-300)


def exponential(m):
    e = exact(mp.expm, m)
    if differ(sl.expm(m), e) > 1e-12:
        print(f'scipy expm differs by {differ(sl.expm(m), e):.1e}'
              f' at |x| = {np.linalg.norm(m):.1e}', file=sys.stderr)
    return e


def logarithm(m):
    """The principal logarithm, or zeros where it is not defined. Normal
    matrices and those with distinct eigenvalues take it from their
    eigenvalues; 1 + u with u nilpotent its series; others mpmath.logm,
    which must give eigenvalues in the principal strip"""
    values = np.linalg.eigvals(m)
    if np.any(np.abs(values) < 1e-300):
        return np.zeros_like(m)
    if np.any((np.abs(np.angle(values)) > np.pi - 1e-6)):
        return np.zeros_like(m)
    gaps = np.abs(values[:, None] - values[None, :]) + np.eye(len(values))
    distinct = gaps.min() > 1e-3*np.abs(values).max()
    if not np.linalg.matrix_power(m - np.eye(len(m)), len(m)).any():
        # 1 + u with u nilpotent: the series of log(1 + u) ends
        u = m - np.eye(len(m))
        return sum((-1)**(k + 1)*np.linalg.matrix_power(u, k)/k
                   for k in range(1, len(m))) + np.zeros_like(m)
    elif differ(m@m.conj().T, m.conj().T@m) < 1e-14 or distinct:
        e, v = mp.eig(mp.matrix(m.tolist()))
        d = mp.diag([mp.log(z) for z in e])
        g = exact(lambda a: v*d*mp.inverse(v), m)
    else:
        g = exact(mp.logm, m)
    if np.abs(np.linalg.eigvals(g).imag).max() > np.pi:
        raise ValueError('not the principal logarithm')
    if differ(exact(mp.expm, g), m) > 1e-13:
        raise ValueError('not a logarithm')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if differ(sl.logm(m), g) > 1e-10:
            print(f'scipy logm differs by {differ(sl.logm(m), g):.1e}'
                  f' at |log| = {np.linalg.norm(g):.1e}', file=sys.stderr)
    return g


groups = [
    ('su', [2, 3, 4, 8]), ('u', [1, 2, 3, 4, 8]), ('so', [2, 3, 4, 8]),
    ('sp', [2, 4, 8]), ('su2adjoint', [3]), ('su3adjoint', [8]),
    ('general', [1, 2, 3, 4, 8]), ('real', [3, 4]),
]

header = Path(__file__).read_text().split('"""')[0]
lines = ['#[']
for line in header.splitlines()[1:]:
    lines.append(line[2:] if line.startswith('# ') else line[1:])
lines = lines[:-1] + [']#', '']
lines[1] = 'file: tests/linalg/exponentialcases.nim'
print('\n'.join(lines))
print("""## Matrices with their exponentials and principal logarithms from scipy
## (scipy.linalg.expm and logm), written by exponentialcases.py. Each
## matrix is its entries row by row, the real part of each before its
## imaginary part. A logarithm of zeros means none is principal. Cases are
## the zero matrix, then norms from 1e-12 to 40 in random directions, then
## hard cases: degenerate spectra, the cut of the logarithm, and so on.
""")
for kind, sizes in groups:
    for n in sizes:
        inputs = cases(kind, n)
        name = kind.capitalize() + str(n)
        print(f'const {name}* = [')
        for m in inputs:
            e = exponential(m)
            g = logarithm(e) if kind != 'general' and kind != 'real' \
                else logarithm(m)
            print('  (')
            print(wrapped(m, '    ') + ',')
            print(wrapped(e, '    ') + ',')
            print(wrapped(g, '    '))
            print('  ),')
        print(']\n')
