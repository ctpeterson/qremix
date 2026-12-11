#!/usr/bin/env python3
# file: tests/io/check-files.py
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

"""Check a compiled tfieldio program against files made and read by Python.

The formats are written here from their definitions, with struct and zlib. The
program reads these files, and this script reads the program's.
"""
import argparse
import ast
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import zlib

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("executable", type=Path)
parser.add_argument("--ranks", type=int, default=4)
args = parser.parse_args()
if args.ranks <= 0:
    parser.error("--ranks must be positive")

FOUR = (4, 4, 4, 8)
SITES = 512
WIDTH = {code: struct.calcsize("=" + code) for code in "efdbBhHiIqQ?"}


class Type:
    """A site's numbers in order: a list of (struct code, count).

    The stored numbers have the code `narrow`, if given, in place of `code`.
    """

    def __init__(self, runs, shape=(), complex=False, dims=FOUR, narrow=None,
                 datatype=None):
        self.runs, self.shape, self.complex = runs, shape, complex
        self.dims, self.narrow, self.datatype = dims, narrow, datatype
        self.sites = 1
        for n in dims:
            self.sites *= n

    def codes(self, stored, single=False):
        result = []
        for code, count in self.runs:
            if stored and self.narrow:
                code = self.narrow
            if single and code == "e":
                code = "f"  # SciDAC files have no half precision.
            result += [code] * count
        return result

    def payload(self, order, stored, single=False, milc=False):
        """The values of all sites, dimension 0 fastest."""
        values = []
        for site in range(self.sites):
            numbers = []
            for k, (code, _) in enumerate(self.walk()):
                if code in "efd":
                    x = float((7*site + 3*k) % 61) + (k % 16)/16
                elif code == "?":
                    x = (site + k) % 2
                else:
                    x = (7*site + 3*k) % 100
                numbers.append(x)
            if milc:
                # Nine words, the flag, and the spare with its low word first
                low, high = struct.unpack("<II", struct.pack("<d", numbers[10]))
                numbers = numbers[:10] + [low, high]
                values.append(struct.pack(order + "12I", *numbers))
            else:
                codes = self.codes(stored, single)
                values.append(struct.pack(order + "".join(codes), *numbers))
        return b"".join(values)

    def walk(self):
        for code, count in self.runs:
            for _ in range(count):
                yield code, count

    def numpy_dtype(self):
        def name(code):
            kind = "f" if code in "efd" else "u" if code in "BHIQ?" else "i"
            return ("|" if WIDTH[code] == 1 else "<") + kind + str(WIDTH[code])
        if len(self.runs) > 1:
            return [("f%d" % i, name(code)) + (((n,),) if n > 1 else ())
                    for i, (code, n) in enumerate(self.runs)]
        code = self.codes(True)[0]
        if self.complex and code != "e":
            return "<c%d" % (2*WIDTH[code])
        return name(code)

    def numpy_shape(self):
        split = self.complex and self.codes(True)[0] == "e"
        return self.dims + self.shape + ((2,) if split else ())


def tensor(code, shape=(), complex=False, **more):
    count = 2 if complex else 1
    for n in shape:
        count *= n
    return Type([(code, count)], shape, complex, **more)


MIXED = [("h", 1), ("d", 1), ("?", 1), ("f", 2)]
TYPES = {
    "real": tensor("d", datatype="QDP_D_Real"),
    "single": tensor("f", datatype="QDP_F_Real"),
    "half": tensor("e", datatype="QDP_F_Real"),
    "complex": tensor("f", (), True, datatype="QDP_F_Complex"),
    "halfcomplex": tensor("e", (), True, datatype="QDP_F_Complex"),
    "colorvector": tensor("d", (3,), True, datatype="QDP_D3_ColorVector"),
    "colormatrix": tensor("d", (3, 3), True, datatype="QDP_D3_ColorMatrix"),
    "diracfermion": tensor("f", (4, 3), True, datatype="QDP_F3_DiracFermion"),
    "halffermion": tensor("d", (2, 3), True, datatype="QDP_D3_HalfFermion"),
    "propagator": tensor(
        "f", (4, 4, 3, 3), True, datatype="QDP_F3_DiracPropagator"),
    "gauge": tensor("d", (4, 3, 3), True, datatype="QDP_D3_ColorMatrix"),
    "gaugesingle": tensor("f", (4, 3, 3), True, datatype="QDP_F3_ColorMatrix"),
    "realvector": tensor("f", (5,)),
    "realmatrix": tensor("d", (2, 2)),
    "array": tensor("f", (3,)),
    "float64": tensor("d"),
    "bool": tensor("?"),
    "int8": tensor("b"),
    "uint8": tensor("B"),
    "int16": tensor("h"),
    "int32": tensor("i"),
    "uint32": tensor("I"),
    "int64": tensor("q"),
    "uint64": tensor("Q"),
    "intvector": tensor("i", (3,)),
    "tuple": Type([("f", 1), ("B", 1)]),
    "mixed": Type(MIXED),
    "mixedvector": Type(MIXED + MIXED),
    "milc": Type([("I", 9), ("?", 1), ("d", 1)], datatype="QDP_MilcRngv6"),
    "narrowed": tensor("d", (4, 3, 3), True, narrow="f"),
    "widened": tensor("f", (4, 3), True, narrow="d"),
    "fromhalf": tensor("e", narrow="d"),
    "tohalf": tensor("d", narrow="e"),
    "dims1": tensor("d", (), True, dims=(32,)),
    "dims2": tensor("d", (), True, dims=(16, 8)),
    "dims3": tensor("d", (), True, dims=(3, 8, 8)),
    "gauge3": tensor("d", (3, 3, 3), True, dims=(3, 8, 8),
                     datatype="QDP_D3_ColorMatrix"),
    "dims5": tensor("d", (), True, dims=(2, 4, 4, 2, 8)),
    "parity0": tensor("d", (3,), True),
    "parity1": tensor("d", (3,), True),
}


def check(ok, message):
    if not ok:
        raise SystemExit("check-files: " + message)


# NumPy: the first lattice dimension is the slowest in the file.

def c_order(payload, dims):
    size = 1
    for n in dims:
        size *= n
    step = len(payload)//size
    stride, strides = 1, []
    for n in dims:
        strides.append(stride)
        stride *= n
    places = [0]
    for n, stride in zip(dims, strides):
        places = [place + stride*x for place in places for x in range(n)]
    return b"".join(payload[step*p:step*(p + 1)] for p in places)


def write_npy(dtype, shape, data):
    text = repr({"descr": dtype, "fortran_order": False, "shape": shape})
    text += " "*(63 - (10 + len(text)) % 64) + "\n"
    return (b"\x93NUMPY\x01\x00" + struct.pack("<H", len(text))
            + text.encode() + data)


def read_npy(data):
    check(data[:8] == b"\x93NUMPY\x01\x00", "NumPy magic")
    size, = struct.unpack("<H", data[8:10])
    check((10 + size) % 64 == 0, "NumPy header is not aligned")
    header = ast.literal_eval(data[10:10 + size].decode())
    check(header["fortran_order"] is False, "NumPy order")
    return header["descr"], header["shape"], data[10 + size:]


# LIME, SciDAC and ILDG

def lime(records):
    result = b""
    for i, (name, data) in enumerate(records):
        flags = (0x8000 if i == 0 else 0) | (0x4000*(i == len(records) - 1))
        result += struct.pack(">IHHQ128s", 0x456789ab, 1, flags, len(data),
                              name.encode())
        result += data + b"\0"*(-len(data) % 8)
    return result


def read_lime(data):
    records, at, starts, ends = [], 0, [], []
    while at < len(data):
        magic, version, flags, size, name = struct.unpack(
            ">IHHQ128s", data[at:at + 144])
        check(magic == 0x456789ab and version == 1, "LIME magic")
        starts.append(bool(flags & 0x8000))
        ends.append(bool(flags & 0x4000))
        check(at + 144 + size <= len(data), "LIME record ends early")
        records.append((name.split(b"\0")[0].decode(),
                        data[at + 144:at + 144 + size]))
        at += 144 + size + -size % 8
    check(at == len(data), "LIME padding")
    # Every message has a start and an end, and they alternate.
    for i in range(len(records)):
        check(starts[i] == (i == 0 or ends[i - 1]), "LIME message flags")
    check(ends[-1], "the last LIME message has no end")
    return records


def scidac_sums(payload, sites):
    step, a, b = len(payload)//sites, 0, 0
    for site in range(sites):
        crc = zlib.crc32(payload[step*site:step*(site + 1)])
        for shift, part in ((site % 29, "a"), (site % 31, "b")):
            turned = (crc << shift | crc >> (32 - shift)) & 0xffffffff
            if part == "a":
                a ^= turned
            else:
                b ^= turned
    return a, b


def checksum_xml(payload, sites):
    return ('<?xml version="1.0"?><scidacChecksum><version>1.0</version>'
            "<suma>%x</suma><sumb>%x</sumb></scidacChecksum>"
            % scidac_sums(payload, sites)).encode()


def record_xml(kind=0):
    return ('<?xml version="1.0"?><scidacRecord><version>1.1</version>'
            "<date>today</date><recordtype>%d</recordtype>"
            "<datatype>TYPE</datatype></scidacRecord>" % kind).encode()


def write_scidac(dims, payload, sites):
    file = ('<?xml version="1.0"?><scidacFile><version>1.1</version>'
            "<spacetime>%d</spacetime><dims>%s</dims><volfmt>0</volfmt>"
            "</scidacFile>" % (len(dims), " ".join(map(str, dims)))).encode()
    one = b"\0\0\0\1"
    return lime([
        ("scidac-private-file-xml", file), ("scidac-file-xml", b"about"),
        # A record that is not a lattice field, which readers pass over
        ("scidac-private-record-xml", record_xml(1)),
        ("scidac-record-xml", b"no field"), ("scidac-binary-data", one),
        ("scidac-checksum", checksum_xml(one, 1)),
        ("scidac-private-record-xml", record_xml()),
        ("scidac-record-xml", b""), ("scidac-binary-data", payload),
        ("scidac-checksum", checksum_xml(payload, sites)),
    ])


def read_scidac(data, sites, kind="scidac-binary-data"):
    """The payloads and the XML texts of all records."""
    payloads, texts = [], []
    for name, content in read_lime(data):
        if name == kind:
            payloads.append(content)
        else:
            check(content.endswith(b"\0"), "XML without a final null byte")
            texts.append((name, content[:-1].decode()))
    names = [name for name, _ in texts]
    sums = [text for name, text in texts if name == "scidac-checksum"]
    check(len(sums) == len(payloads), "SciDAC checksum missing")
    for payload, text in zip(payloads, sums):
        found = re.findall(r"<sum[ab]>([0-9a-f]+)</sum", text)
        check(tuple(int(x, 16) for x in found) == scidac_sums(payload, sites),
              "SciDAC checksum")
    count = 0
    for name, text in texts:
        if name != "scidac-private-record-xml":
            continue
        fields = dict(re.findall(r"<(\w+)>([^<]*)</", text))
        for key in ("version", "recordtype", "datatype", "precision",
                    "typesize", "datacount"):
            check(key in fields, "QIO needs " + key)
        check(int(fields["typesize"])*int(fields["datacount"])*sites
              == len(payloads[count]), "SciDAC record size")
        count += 1
    check(names[:2] == ["scidac-private-file-xml", "scidac-file-xml"],
          "SciDAC file header")
    return payloads, texts


# The SU(3) gauge field of tfieldio.nim: links[site][mu] is a list of rows.

def rotation(i, j, k):
    c = (0.6, 0.28, 0.8, -0.6, 0.96)
    s = (0.8, 0.96, -0.6, 0.8, 0.28)
    n, m = k % 5, k//5 % 5
    result = [[complex(a == b) for b in range(3)] for a in range(3)]
    result[i][i] = result[j][j] = complex(c[n])
    result[i][j] = complex(s[n]*c[m], s[n]*s[m])
    result[j][i] = complex(-s[n]*c[m], s[n]*s[m])
    return result


def times(a, b):
    return [[sum(a[i][k]*b[k][j] for k in range(3)) for j in range(3)]
            for i in range(3)]


def adjoint(a):
    return [[a[j][i].conjugate() for j in range(3)] for i in range(3)]


def trace(a):
    return sum(a[i][i] for i in range(3)).real


def unitary(k):
    return times(times(rotation(0, 1, k), rotation(1, 2, k + 7)),
                 rotation(0, 2, 2*k + 3))


def coordinates(site):
    result = []
    for n in FOUR:
        result.append(site % n)
        site //= n
    return result


def index(x):
    result, stride = 0, 1
    for a, n in zip(x, FOUR):
        result += stride*(a % n)
        stride *= n
    return result


def step(site, mu, by):
    x = coordinates(site)
    x[mu] += by
    return index(x)


LINKS = [[unitary(4*site + mu) for mu in range(4)] for site in range(SITES)]


def mean_plaquette():
    total = 0
    for site in range(SITES):
        for mu in range(4):
            for nu in range(mu):
                path = times(LINKS[site][mu], LINKS[step(site, mu, 1)][nu])
                back = times(LINKS[site][nu], LINKS[step(site, nu, 1)][mu])
                total += trace(times(path, adjoint(back)))
    return total/(18*SITES)


def mean_link():
    return sum(trace(u) for site in LINKS for u in site)/(12*SITES)


PLAQUETTE = mean_plaquette()


def numbers(matrix, rows=3):
    return [part for row in matrix[:rows] for z in row
            for part in (z.real, z.imag)]


def gauge_numbers(rows=3):
    return [x for site in LINKS for u in site for x in numbers(u, rows)]


def open_qcd_numbers():
    result = []
    nx, ny, nz, nt = FOUR
    for t in range(nt):
        for x in range(nx):
            for y in range(ny):
                for z in range(nz):
                    if (x + y + z + t) % 2 == 0:
                        continue
                    site = index((x, y, z, t))
                    for mu in (3, 0, 1, 2):
                        result += numbers(LINKS[site][mu])
                        result += numbers(LINKS[step(site, mu, -1)][mu])
    return result


def word_sum(data, order):
    words = struct.unpack("%s%dI" % (order, len(data)//4), data)
    return sum(words) & 0xffffffff


def milc_sums(data, order):
    a = b = 0
    for i, word in enumerate(
            struct.unpack("%s%dI" % (order, len(data)//4), data)):
        p, q = i % 29, i % 31
        a ^= (word << p | word >> (32 - p)) & 0xffffffff
        b ^= (word << q | word >> (32 - q)) & 0xffffffff
    return a, b


def write_nersc(order, code, rows):
    data = struct.pack("%s%d%s" % (order, SITES*4*rows*6, code),
                       *gauge_numbers(rows))
    text = "BEGIN_HEADER\nHDR_VERSION = 1.0\nDATATYPE = 4D_SU3_GAUGE%s\n" % (
        "_3x3" if rows == 3 else "")
    for d, n in enumerate(FOUR):
        text += "DIMENSION_%d = %d\n" % (d + 1, n)
    text += "LINK_TRACE = %.12g\nPLAQUETTE = %.12g\n" % (mean_link(), PLAQUETTE)
    text += "CHECKSUM = %x\n" % word_sum(data, order)
    text += "FLOATING_POINT = IEEE%d%s\nEND_HEADER\n" % (
        8*WIDTH[code], "BIG" if order == ">" else "LITTLE")
    return text.encode() + data


def write_milc(order):
    data = struct.pack("%s%df" % (order, SITES*72), *gauge_numbers())
    head = struct.pack(order + "5i64siII", 0x4e87, *FOUR, b"today", 0,
                       *milc_sums(data, order))
    return head + data


def write_ildg():
    data = struct.pack(">%dd" % (SITES*72), *gauge_numbers())
    form = ('<?xml version="1.0"?><ildgFormat xmlns="http://www.lqcd.org/ildg">'
            "<version>1.0</version><field>su3gauge</field>"
            "<precision>64</precision><lx>4</lx><ly>4</ly><lz>4</lz>"
            "<lt>8</lt></ildgFormat>").encode()
    # ILDG asks for no more than the format and the data.
    return lime([("ildg-format", form), ("ildg-binary-data", data),
                 ("ildg-data-lfn", b"lfn://somewhere")])


def write_open_qcd():
    values = open_qcd_numbers()
    nx, ny, nz, nt = FOUR
    return struct.pack("<4id", nt, nx, ny, nz, 3*PLAQUETTE) + struct.pack(
        "<%dd" % len(values), *values)


def close(found, expected, tolerance, what):
    check(len(found) == len(expected), what + ": number of values")
    worst = max(abs(a - b) for a, b in zip(found, expected))
    check(worst <= tolerance, "%s: values differ by %g" % (what, worst))


def check_gauge_files(directory):
    for ending in ("", ".links"):
        data = (directory/("su3.ildg" + ending)).read_bytes()
        payloads, texts = read_scidac(data, SITES, "ildg-binary-data")
        close(struct.unpack(">%dd" % (SITES*72), payloads[0]), gauge_numbers(),
              1e-15, "our ILDG file")
        form = dict(texts)["ildg-format"]
        for part in ("<field>su3gauge</field>", "<precision>64</precision>",
                     "<lx>4</lx>", "<ly>4</ly>", "<lz>4</lz>", "<lt>8</lt>"):
            check(part in form, "our ILDG file lacks " + part)

        for name, code in (("su3.nersc", "d"), ("su3.nersc32", "f")):
            if ending and code == "f":
                continue
            data = (directory/(name + ending)).read_bytes()
            head, mark, body = data.partition(b"END_HEADER\n")
            fields = dict(line.split(" = ", 1)
                          for line in head.decode().splitlines()[1:])
            check(fields["DATATYPE"] == "4D_SU3_GAUGE_3x3", "NERSC type")
            check(fields["FLOATING_POINT"] == "IEEE%dBIG" % (8*WIDTH[code]),
                  "NERSC precision")
            check([fields["DIMENSION_%d" % (d + 1)] for d in range(4)]
                  == [str(n) for n in FOUR], "NERSC dimensions")
            check(abs(float(fields["PLAQUETTE"]) - PLAQUETTE) < 1e-14,
                  "NERSC plaquette")
            check(abs(float(fields["LINK_TRACE"]) - mean_link()) < 1e-14,
                  "NERSC link trace")
            check(int(fields["CHECKSUM"], 16) == word_sum(body, ">"),
                  "NERSC checksum")
            close(struct.unpack(">%d%s" % (SITES*72, code), body),
                  gauge_numbers(), 1e-15 if code == "d" else 1e-7,
                  "our NERSC file")

        data = (directory/("su3.milc" + ending)).read_bytes()
        head = struct.unpack("<5i64siII", data[:96])
        check(head[:5] == (0x4e87,) + FOUR and head[6] == 0, "MILC header")
        check(head[7:] == milc_sums(data[96:], "<"), "MILC checksum")
        close(struct.unpack("<%df" % (SITES*72), data[96:]), gauge_numbers(),
              1e-7, "our MILC file")

        data = (directory/("su3.openqcd" + ending)).read_bytes()
        nx, ny, nz, nt = FOUR
        head = struct.unpack("<4id", data[:24])
        check(head[:4] == (nt, nx, ny, nz), "openQCD lattice")
        check(abs(head[4] - 3*PLAQUETTE) < 1e-13, "openQCD plaquette")
        close(struct.unpack("<%dd" % (SITES*72), data[24:]),
              open_qcd_numbers(), 1e-15, "our openQCD file")

    payloads, _ = read_scidac(
        (directory/"su3.ildg32").read_bytes(), SITES, "ildg-binary-data")
    close(struct.unpack(">%df" % (SITES*72), payloads[0]), gauge_numbers(),
          1e-6, "our single-precision ILDG file")


def check_fields(directory):
    for name, t in TYPES.items():
        milc = name == "milc"
        big = t.payload(">", True, single=True, milc=milc)
        payloads, texts = read_scidac(
            (directory/(name + ".lime")).read_bytes(), t.sites)
        check(payloads == [big], name + ".lime differs")
        if t.datatype:
            check("<datatype>%s</datatype>" % t.datatype in dict(texts)[
                "scidac-private-record-xml"], name + ".lime datatype")

        little = t.payload("<", True)
        dtype, shape, data = read_npy((directory/(name + ".npy")).read_bytes())
        check(dtype == t.numpy_dtype(), "%s.npy type %r" % (name, dtype))
        check(shape == t.numpy_shape(), "%s.npy shape %r" % (name, shape))
        check(data == c_order(little, t.dims), name + ".npy differs")
        check((directory/(name + ".bin")).read_bytes() == little,
              name + ".bin differs")


def check_several(directory):
    gauge = TYPES["gauge"]
    payloads, _ = read_scidac((directory/"links.lime").read_bytes(), SITES)
    check(payloads == [gauge.payload(">", True)], "links.lime differs")
    little = gauge.payload("<", True)
    check((directory/"links.bin").read_bytes() == little, "links.bin differs")
    dtype, shape, data = read_npy((directory/"links.npy").read_bytes())
    check((dtype, shape) == ("<c16", (4,) + FOUR + (3, 3)), "links.npy shape")
    size = len(little)//SITES//4
    for mu in range(4):
        link = b"".join(little[size*(4*site + mu):size*(4*site + mu + 1)]
                        for site in range(SITES))
        check(data[SITES*size*mu:SITES*size*(mu + 1)] == c_order(link, FOUR),
              "links.npy differs")

    payloads, texts = read_scidac((directory/"several.lime").read_bytes(), SITES)
    check(payloads == [TYPES[name].payload(">", True) for name in
                       ("gauge", "complex", "uint8")], "several.lime differs")
    texts = [text for name, text in texts
             if name in ("scidac-file-xml", "scidac-record-xml")]
    check(texts == ["<ensemble>7</ensemble>", "<id>links</id>",
                    "<id>phase</id>", ""], "several.lime metadata")


with tempfile.TemporaryDirectory(prefix="field-files-") as directory:
    directory = Path(directory)
    reference = directory/"reference"
    reference.mkdir()
    for name, t in TYPES.items():
        big = t.payload(">", True, single=True, milc=name == "milc")
        little = t.payload("<", True)
        (reference/(name + ".lime")).write_bytes(
            write_scidac(t.dims, big, t.sites))
        (reference/(name + ".npy")).write_bytes(write_npy(
            t.numpy_dtype(), t.numpy_shape(), c_order(little, t.dims)))
        (reference/(name + ".bin")).write_bytes(t.payload("<", False))
    (reference/"su3.ildg").write_bytes(write_ildg())
    (reference/"su3.nersc").write_bytes(write_nersc(">", "d", 3))
    (reference/"su3.nersc32").write_bytes(write_nersc(">", "f", 3))
    (reference/"su3.rows").write_bytes(write_nersc(">", "f", 2))
    (reference/"su3.little").write_bytes(write_nersc("<", "d", 3))
    (reference/"su3.openqcd").write_bytes(write_open_qcd())
    (reference/"su3.milc").write_bytes(write_milc("<"))
    (reference/"su3.milcbig").write_bytes(write_milc(">"))

    subprocess.run(
        [os.environ.get("MPIEXEC", "mpiexec"), "-n", str(args.ranks),
         args.executable.resolve(), directory],
        env={**os.environ, "REMIX_EXPECT_RANKS": str(args.ranks)},
        check=True, timeout=300)
    check_fields(directory)
    check_several(directory)
    check_gauge_files(directory)
