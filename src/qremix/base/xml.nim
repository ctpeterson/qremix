#[
file: src/qremix/base/xml.nim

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

## Read typed settings from element text or attributes. Paths start below the
## document element, and the first matching child is selected at each step.

import qremix/backend/session
import qremix/base/parametertext

import std/parsexml
import std/streams
import std/strutils
import std/syncio

type
  Attribute = object
    name, value: string
  Element = object
    name: string
    parent, first, past: int
    attributes: seq[Attribute]
  XmlInput* = object
    ## A parsed XML document
    elements: seq[Element]
    text: string

proc parseXmlInput*(text: string; filename = "<string>"): XmlInput {.raises.} =
  ## Keep each element's range of decoded inner text in a shared string.
  var
    parser = default(XmlParser)
    active = -1
  result = default(XmlInput)
  parser.open(newStringStream(text), filename, {reportWhitespace})
  defer: parser.close()
  while true:
    parser.next()
    case parser.kind
    of xmlElementOpen, xmlElementStart:
      if active < 0 and result.elements.len > 0: raise ValueError
      result.elements.add(Element(name: parser.elementName, parent: active,
                                  first: result.text.len))
      active = result.elements.len - 1
    of xmlAttribute:
      if active < 0: raise ValueError
      for a in result.elements[active].attributes:
        if a.name == parser.attrKey: raise ValueError
      result.elements[active].attributes.add(
        Attribute(name: parser.attrKey, value: parser.attrValue)
      )
    of xmlElementEnd:
      if active < 0 or result.elements[active].name != parser.elementName:
        raise ValueError
      result.elements[active].past = result.text.len
      active = result.elements[active].parent
    of xmlCharData, xmlCData, xmlWhitespace:
      let value = parser.charData
      if active >= 0: result.text.add(value)
      elif value.strip.len > 0: raise ValueError
    of xmlError, xmlEntity: raise ValueError
    of xmlEof: break
    else: discard
  if active >= 0 or result.elements.len == 0: raise ValueError

proc loadXml*(filename: string): XmlInput {.raises.} =
  ## Read and parse an XML file.
  parseXmlInput(readFile(filename), filename)

func rootName*(xml: XmlInput): string =
  ## The name of the document element
  if xml.elements.len == 0: "" else: xml.elements[0].name

func locate(xml: XmlInput; path: openArray[string]): int =
  if xml.elements.len == 0: return -1
  result = 0
  for part in path:
    var child = -1
    for i in result + 1..<xml.elements.len:
      if xml.elements[i].parent == result and xml.elements[i].name == part:
        child = i
        break
    if child < 0: return -1
    result = child

proc xmlParam*[T](
  xml: XmlInput;
  path: openArray[string];
  defaultValue: T
): T {.untyped, raises.} =
  ## The text of the element at the path as a T, or the default if there is
  ## no such element
  let i = xml.locate(path)
  if i < 0: return defaultValue
  let value = xml.text[xml.elements[i].first..<xml.elements[i].past].strip
  parseParameter(value, defaultValue)

proc xmlAttr*[T](
  xml: XmlInput;
  path: openArray[string];
  name: string;
  defaultValue: T
): T {.untyped, raises.} =
  ## An attribute of the element at the path as a T, or the default if there
  ## is no such attribute
  let i = xml.locate(path)
  if i >= 0:
    for a in xml.elements[i].attributes:
      if a.name == name: return parseParameter(a.value, defaultValue)
  defaultValue

# What letXml has read, by path, for printXml
var observed {.threadvar.}: seq[Attribute]

proc note[T](path: string; value: T): T {.untyped.} =
  let text = parameterText(value)
  for i in 0..<observed.len:
    if observed[i].name == path:
      observed[i].value = text
      return value
  observed.add(Attribute(name: path, value: text))
  value

proc readInput(filename: string): XmlInput =
  try: result = loadXml(filename)
  except: quit("Cannot read QrEmiX XML input '" & filename & "'", 1)

proc readElement[T](
  xml: XmlInput;
  path: openArray[string];
  d: T
): T {.untyped.} =
  let name = path.join("/")
  try: result = note(name, xml.xmlParam(path, d))
  except: quit("Invalid XML parameter '" & name & "'", 1)

proc readAttribute[T](
  xml: XmlInput;
  path: openArray[string];
  name: string;
  d: T
): T {.untyped.} =
  let key = path.join("/") & "/@" & name
  try: result = note(key, xml.xmlAttr(path, name, d))
  except: quit("Invalid XML attribute '" & key & "'", 1)

template xmlBindings(
  library: typedesc;
  file: untyped,
  body: untyped
) {.plugin: "deps/parambindings".}

template letXml*(filename, body: untyped) {.untyped.} =
  ## Bind names in the block, including nested sections and attr(name, default).
  xmlBindings(XmlInput, filename, body)

proc printXml*() =
  ## Print what letXml has read on the master rank.
  print "XML parameters:"
  for a in observed: print "  ", a.name, ": ", a.value
