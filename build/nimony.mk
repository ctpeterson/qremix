# file: build/nimony.mk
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

# REMIX_ROOT is supplied by configure when building outside the source tree.
REMIX_ROOT ?= $(CURDIR)
BACKEND ?= cpu
RANKS ?= 2
REMIX_BIN ?= $(CURDIR)/bin
EXTRA_FLAGS ?=
.DEFAULT_GOAL := ex0
.PHONY: ex0 test tests check-grid check-transport

ex0:
	"$(REMIX_ROOT)/tools/remix-build" --backend "$(BACKEND)" $(EXTRA_FLAGS) -o "$(REMIX_BIN)/ex0" "$(REMIX_ROOT)/src/qremix/examples/ex0.nim"

test tests:
	python3 "$(REMIX_ROOT)/tests/nimony/run.py" --backend "$(BACKEND)" --ranks "$(RANKS)"

check-grid:
	python3 "$(REMIX_ROOT)/tests/grid/compare.py" --case solve --backend "$(BACKEND)" --ranks "$(RANKS)"
	python3 "$(REMIX_ROOT)/tests/grid/compare.py" --case algebra --backend "$(BACKEND)" --ranks "$(RANKS)"
	python3 "$(REMIX_ROOT)/tests/grid/compare.py" --case geometry --backend "$(BACKEND)" --ranks "$(RANKS)"
	python3 "$(REMIX_ROOT)/tests/grid/compare.py" --case projected --backend "$(BACKEND)" --ranks "$(RANKS)"

check-transport:
	python3 "$(REMIX_ROOT)/tests/nimony/test_transport.py" --backend "$(BACKEND)" $(EXTRA_FLAGS)
