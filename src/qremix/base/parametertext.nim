#[
file: src/qremix/base/parametertext.nim

The MIT License (MIT)

Copyright (c) 2026 Curtis Taylor Peterson
Copyright (c) 2017 James C. Osborn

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
]#

## Text codecs shared by QrEmiX option files, the command line, and XML input.

import std/parseutils
import std/strutils

func parameterText*[T](v: T): string {.untyped.} = $v

func parameterText*[T](values: seq[T]): string {.untyped.} =
  result = ""
  for i in 0..<values.len:
    if i != 0: result.add(',')
    result.add(parameterText(values[i]))

func parseParameter*(text: string; defaultValue: string): string = text

func parseParameter*(text: string; defaultValue: bool): bool {.raises.} =
  case text.strip.toLowerAscii
  of "", "true", "yes", "y", "on", "t", "1": true
  of "false", "no", "n", "off", "f", "0": false
  else: raise ValueError

func parseParameter*[T: SomeSignedInt](
  text: string;
  defaultValue: T
): T {.raises, untyped.} =
  let s = text.strip
  var value: int64 = 0
  if s.len == 0 or parseBiggestInt(s, value) != s.len or
      value < int64(low(T)) or value > int64(high(T)):
    raise ValueError
  T(value)

func parseParameter*[T: SomeUnsignedInt](
  text: string;
  defaultValue: T
): T {.raises, untyped.} =
  let s = text.strip
  var value: uint64 = 0
  if s.len == 0 or parseBiggestUInt(s, value) != s.len or
      value > uint64(high(T)):
    raise ValueError
  T(value)

func parseParameter*[T: SomeFloat](
  text: string;
  defaultValue: T
): T {.raises, untyped.} =
  let s = text.strip
  var value = T(0)
  if s.len == 0 or parseFloat(s, value) != s.len: raise ValueError
  value

func parseParameter*[T: enum](
  text: string;
  defaultValue: T
): T {.raises, untyped.} =
  for v in T:
    if $v == text.strip: return v
  raise ValueError

func parseParameter*[T](
  text: string;
  defaultValue: seq[T]
): seq[T] {.raises, untyped.} =
  result = @[]
  for entry in text.split({' ', ',', '\t', '\r', '\n'}):
    if entry.len > 0: result.add(parseParameter(entry, default(T)))
