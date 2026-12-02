# Batched Engram row reads

The cache-probe/read-hint algorithm in `row_store.cpp` is adapted from
`GNmac-lab/deepseek-v41-flash-1017-cmp170hx`, commit
`bbaf3672914eb1bbbca11de685be5f0c150f577a`,
`patches/patch_row_store_overlap.py` (MIT).
The port is default off, bounds hints to the current 64-row job, and omits the
original whole-scale-region prefetch. The surrounding vLLM code retains its
Apache-2.0 terms and the existing0xSero MIT attribution in the source header.

MIT License

Copyright (c) 2026 GNmac-lab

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
