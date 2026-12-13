#!/usr/bin/env python3
# file: tests/linalg/decompositioncases.py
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

"""Write decompositioncases.nim: matrices with reference values of their
determinants, eigenvalues, singular values, polar factors, projections on
groups, pseudo-inverses, norms and functions of Hermitian matrices, for the
tests of the decompositions (tinverses.nim, tfactorizations.nim,
teigensystems.nim, tpolar.nim, tgroupprojections.nim, thermitian.nim and
tnorms.nim). References come from numpy.linalg and scipy.linalg in double
precision, and determinants and filtered cotangents from mpmath in 60 and
40 digits.

Run it with numpy 2.3, scipy 1.18 and mpmath 1.3 (or later) from this
directory:
python3 decompositioncases.py > decompositioncases.nim
"""

from pathlib import Path

import mpmath
import numpy as np
import scipy.linalg as sl

rng = np.random.default_rng(20261213)
sizes = [1, 2, 3, 4, 8]
cutoff = 5e-5
eps = np.finfo(float).eps



def exact_determinant(a):
    """det a in 60 digits, rounded once: numpy's det goes through the
    logarithm and loses digits for large or small determinants"""
    with mpmath.workdps(60):
        m = mpmath.matrix([[mpmath.mpc(complex(x)) for x in r] for r in a])
        d = mpmath.det(m)
        size = abs(d)
        representable = size == 0 or 1e-290 < size < 1e290
        return complex(float(d.real), float(d.imag)), representable

def complex_matrix(n):
    return rng.normal(size=(n, n)) + 1j*rng.normal(size=(n, n))


def unitary(n):
    q, r = np.linalg.qr(complex_matrix(n))
    return q*(np.diag(r)/abs(np.diag(r)))


def general_cases(n):
    """The matrices of every test, and what each is for"""
    q = unitary(n)
    cases = [
        ('identity', np.eye(n, dtype=complex)),
        ('minus identity', -np.eye(n, dtype=complex)),
        ('zero', np.zeros((n, n), complex)),
    ]
    for k in range(5):
        cases.append(('random', complex_matrix(n)))
    cases.append(('tiny', 1e-150*complex_matrix(n)))
    cases.append(('huge', 1e150*complex_matrix(n)))
    a = complex_matrix(n)
    a[:, -1] = a[:, 0] if n > 1 else 0
    cases.append(('singular', a))
    s = np.ones(n)
    s[-1] = 1e-10
    cases.append(('nearly singular', unitary(n)@np.diag(s)@unitary(n)))
    cases.append(('nearly unitary', unitary(n) + 1e-9*complex_matrix(n)))
    phases = np.exp(1j*np.array([0.7, 0.7, -1.1, 2.0, 2.0, 0.7, -3.0, 1.5]
                                [:n]))
    cases.append(('degenerate unitary', q@np.diag(phases)@q.conj().T))
    e = np.array([1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 1.0, 0.5][:n])
    cases.append(('degenerate Hermitian', q@np.diag(e)@q.conj().T))
    g = 10.0**(-12.0*np.arange(n)/max(n - 1, 1))
    cases.append(('graded', q@np.diag(g)@unitary(n)))
    r = rng.normal(size=(n, n))
    if np.linalg.det(r) > 0:
        r[0] = -r[0]
    cases.append(('real, det < 0', r.astype(complex)))
    d = np.ones(n, complex)
    d[0] = np.exp(1j*(np.pi - 1e-12))
    cases.append(('det near the cut', q@np.diag(d)@q.conj().T))
    return cases


def polar_factor(a):
    u, s, vh = np.linalg.svd(a)
    return u@vh, s


def kabsch(r):
    u, s, vh = np.linalg.svd(r)
    d = np.ones(len(s))
    d[-1] = np.sign(np.linalg.det(u@vh))
    return u@np.diag(d)@vh, s


def quaternionic(m):
    n = len(m)//2
    omega = np.block([[np.zeros((n, n)), np.eye(n)],
                      [-np.eye(n), np.zeros((n, n))]])
    return 0.5*(m + omega@m.conj()@omega.T)


def eigenphases(w):
    return np.sort(np.angle(np.linalg.eigvals(w)))


def special_phases(theta):
    """The shortest logarithm in su(n): phases moved by 2π to add to zero"""
    theta = np.sort(theta)
    m = int(np.rint(theta.sum()/(2*np.pi)))
    if m > 0:
        theta[len(theta) - m:] -= 2*np.pi
    elif m < 0:
        theta[:-m] += 2*np.pi
    return theta


def sylvester_solution(h, c):
    return sl.solve_sylvester(h, h, c)


def filtered_cotangent(a, g):
    """The cotangent of the polar factor with the HISQ force filter, in 40
    digits: f = g z - a x with z = (a†a + δ)^(-1/2) and h x + x h =
    z (a†g + g†a) z for h = (a†a + δ)^(1/2), δ the cutoff where the smallest
    eigenvalue of a†a is below it and 0 elsewhere"""
    n = a.shape[0]
    with mpmath.workdps(40):
        m = mpmath.matrix(a.tolist())
        d = mpmath.matrix(g.tolist())
        e, v = mpmath.eighe(m.H*m)
        e = [e[i] for i in range(n)]
        if min(e) < cutoff:
            e = [x + cutoff for x in e]
        root = [mpmath.sqrt(x) for x in e]
        z = v*mpmath.diag([1/r for r in root])*v.H
        y = v.H*(z*(m.H*d + d.H*m)*z)*v
        for i in range(n):
            for j in range(n):
                y[i, j] = y[i, j]/(root[i] + root[j])
        f = d*z - m*(v*y*v.H)
        return np.array([[complex(f[i, j]) for j in range(n)]
                         for i in range(n)])


def hermitian_cases(n):
    q = unitary(n)
    def spectrum(e):
        return q@np.diag(np.array(e, float)[:n])@q.conj().T
    b = complex_matrix(n)
    cases = [
        ('identity', np.eye(n, dtype=complex)),
        ('two', 2*np.eye(n, dtype=complex)),
        ('random', b.conj().T@b + 0.5*np.eye(n)),
        ('condition 1e4', spectrum(np.geomspace(1, 1e-4, n))),
        ('degenerate', spectrum([1, 1, 1, 3, 3, 0.5, 1, 1])),
        ('clustered', spectrum([1, 1 + 1e-12, 2, 2 + 1e-9, 3, 1, 4, 5])),
        ('graded', spectrum(10.0**(-12.0*np.arange(n)/max(n - 1, 1)))),
        ('nearly singular', spectrum([1e-14, 1, 2, 0.5, 1, 3, 2, 1])),
        ('singular', spectrum([0, 1, 2, 0.5, 1, 3, 2, 1])),
        ('tiny', 1e-100*spectrum([1, 2, 3, 4, 5, 6, 7, 8])),
        ('huge', 1e100*spectrum([1, 2, 3, 4, 5, 6, 7, 8])),
        ('zero', np.zeros((n, n), complex)),
        ('diagonal', np.diag(np.arange(1, n + 1)*0.75).astype(complex)),
    ]
    return [(name, 0.5*(h + h.conj().T)) for name, h in cases]


def function_of(h, f):
    e, v = np.linalg.eigh(h)
    return v@np.diag(f(np.maximum(e, 0) if f is not np.exp else e))@v.conj().T


def flat(m):
    out = []
    for x in np.asarray(m, complex).ravel():
        out += [x.real, x.imag]
    return out


def real_flat(m):
    return list(np.asarray(m).real.ravel())


def number(x):
    x = float(x)
    if not np.isfinite(x):
        return '0.0'
    return repr(x) if 'e' in repr(x) or '.' in repr(x) else repr(x) + '.0'


def table(name, rows):
    print(f'const {name}* = [')
    for row in rows:
        items = [number(x) for x in row]
        text = '  [' + ', '.join(items) + '],'
        while len(text) > 80:
            cut = text.rfind(', ', 0, 79)
            print(text[:cut + 1])
            text = '    ' + text[cut + 2:]
        print(text)
    print(']')
    print()


def names(name, cases):
    print(f'const {name}* = [')
    for case in cases:
        print(f'  "{case[0]}",')
    print(']')
    print()


header = Path(__file__).read_text().split('"""')[0]
lines = ['#[']
for line in header.splitlines()[1:]:
    lines.append(line[2:] if line.startswith('# ') else line[1:])
lines = lines[:-1] + [']#', '']
lines[1] = 'file: tests/linalg/decompositioncases.nim'
print('\n'.join(lines))
print('''## Matrices and reference values from numpy and scipy, written by
## decompositioncases.py: each matrix is its entries row by row, the real
## part of each before its imaginary part. Flags: 1, nonsingular (condition
## below 1e8); 2, a unique polar factor; 4, a unique nearest rotation of the
## real part; 8, a unique nearest symplectic matrix; 16, a principal
## logarithm of the determinant exists; 32, a determinant that double
## precision represents; 64, the determinant of the polar factor at least
## 10⁻² from -1 in phase, where the projection on SU(N) is unique and
## smooth. Hermitian flags: 1, positive definite; 2, an exponential that
## fits in double precision.
''')

for n in sizes:
    cases = general_cases(n)
    rows = {key: [] for key in [
        'Input', 'Scale', 'Flags', 'Determinant', 'LogDeterminant',
        'Condition', 'Eigenvalues', 'SingularValues', 'Polar',
        'SpecialUnitary', 'SpecialOrthogonal', 'Symplectic', 'Eigenphases',
        'GeneralEigenvalues', 'PseudoInverse', 'Characteristic', 'Norms',
        'GroupNorms', 'FilterG', 'Filtered']}
    for name, a in cases:
        u, s, vh = np.linalg.svd(a)
        size = abs(a).max()
        flags = 0
        condition = s[0]/s[-1] if s[-1] > 0 else np.inf
        if condition < 1e8:
            flags |= 1
        if s[-1] > 1e-8*s[0]:
            flags |= 2
        w, _ = polar_factor(a)
        rot, rs = kabsch(a.real)
        if rs[-1] > 1e-8*rs[0] and (n == 1 or rs[-1] < (1 - 1e-6)*rs[-2]
                                    or np.linalg.det(a.real) > 0):
            flags |= 4
        sp = np.zeros((n, n), complex)
        if n % 2 == 0:
            sym = quaternionic(a)
            sp, ss = polar_factor(sym)
            if ss[-1] > 1e-8*ss[0]:
                flags |= 8
        det, representable = exact_determinant(a)
        sign, logabs = np.linalg.slogdet(a)
        if abs(det) > 0 or (size > 0 and np.isfinite(logabs)):
            flags |= 16
        if representable:
            flags |= 32
        logdet = logabs + 1j*np.angle(sign) if np.isfinite(logabs) else 0
        dw = np.linalg.det(w)
        if abs(np.angle(dw)) < np.pi - 1e-2:
            flags |= 64
        su = w*np.exp(-1j*np.angle(dw)/n)
        theta = eigenphases(w)
        u_norm = 2*np.sum(theta**2)
        su_norm = 2*np.sum(special_phases(eigenphases(su))**2)
        rot_theta = eigenphases(rot.astype(complex))
        so_norm = 2*np.sum(rot_theta**2)
        g = complex_matrix(n)
        filtered = filtered_cotangent(a, g) if size < 1e100 and size > 1e-100 \
            else np.zeros((n, n))
        rows['Input'].append(flat(a))
        rows['Scale'].append([np.log10(size) if size > 0 else 0.0])
        rows['Flags'].append([flags])
        rows['Determinant'].append(flat(det if np.isfinite(det) else 0))
        rows['LogDeterminant'].append(flat(logdet))
        rows['Condition'].append([min(condition, 1e300)])
        rows['Eigenvalues'].append(list(np.linalg.eigvalsh(
            0.5*(a + a.conj().T))))
        rows['SingularValues'].append(list(s))
        rows['Polar'].append(flat(w))
        rows['SpecialUnitary'].append(flat(su))
        rows['SpecialOrthogonal'].append(real_flat(rot))
        rows['Symplectic'].append(flat(sp))
        rows['Eigenphases'].append(list(theta))
        rows['GeneralEigenvalues'].append(flat(np.linalg.eigvals(a)))
        rows['PseudoInverse'].append(flat(np.linalg.pinv(a, rcond=n*eps)))
        rows['Characteristic'].append(flat(np.poly(a)[::-1]))
        rows['Norms'].append([abs(a).max(), np.linalg.norm(a, 1),
                              np.linalg.norm(a, np.inf), s[0],
                              np.linalg.norm(a)])
        rows['GroupNorms'].append([u_norm, su_norm, so_norm])
        rows['FilterG'].append(flat(g))
        rows['Filtered'].append(flat(filtered))
    names(f'CaseNames{n}', cases)
    for key, value in rows.items():
        table(f'{key}{n}', value)

    hcases = hermitian_cases(n)
    hrows = {key: [] for key in [
        'HermitianInput', 'HermitianFlags', 'Sqrt', 'InverseSqrt', 'Log',
        'Exp', 'Power', 'SylvesterC', 'SylvesterX']}
    for name, h in hcases:
        e = np.linalg.eigvalsh(h)
        flags = 0
        if e[0] > 1e-13*e[-1]:
            flags |= 1
        if e[-1] < 30:
            flags |= 2
        c = complex_matrix(n)
        hrows['HermitianInput'].append(flat(h))
        hrows['HermitianFlags'].append([flags])
        hrows['Sqrt'].append(flat(function_of(h, np.sqrt)))
        positive = flags & 1
        hrows['InverseSqrt'].append(flat(
            function_of(h, lambda x: 1/np.sqrt(x)) if positive else h*0))
        hrows['Log'].append(flat(function_of(h, np.log) if positive
                                 else h*0))
        hrows['Exp'].append(flat(function_of(h, np.exp) if flags & 2
                                 else h*0))
        hrows['Power'].append(flat(function_of(h, lambda x: x**0.3)))
        hrows['SylvesterC'].append(flat(c))
        hrows['SylvesterX'].append(flat(sylvester_solution(h, c)
                                        if positive else h*0))
    names(f'HermitianNames{n}', hcases)
    for key, value in hrows.items():
        table(f'{key}{n}', value)

general_keys = ['Input', 'Scale', 'Flags', 'Determinant', 'LogDeterminant',
                'Condition', 'Eigenvalues', 'SingularValues', 'Polar',
                'SpecialUnitary', 'SpecialOrthogonal', 'Symplectic',
                'Eigenphases', 'GeneralEigenvalues', 'PseudoInverse',
                'Characteristic', 'Norms', 'GroupNorms', 'FilterG', 'Filtered',
                'HermitianInput', 'HermitianFlags', 'Sqrt', 'InverseSqrt',
                'Log', 'Exp', 'Power', 'SylvesterC', 'SylvesterX']
print("""# The table of each kind for a size: casesInput(Size[3]) is Input3

type Size*[N: static[int]] = object
  ## A size, to choose tables by
""")
for key in general_keys:
    for n in sizes:
        text = (f'template cases{key}*(s: typedesc[Size[{n}]]): untyped = '
                f'{key}{n}')
        if len(text) > 80:
            text = (f'template cases{key}*(s: typedesc[Size[{n}]]): untyped =\n'
                    f'  {key}{n}')
        print(text)
    print()
