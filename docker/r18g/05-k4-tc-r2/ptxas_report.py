"""ptxas register and spill report of the two prefill libraries (REVIEW P2-5, P3-2).

Input: the `-Xptxas=-v` build log of each library. Every entry function is recorded
(registers, stack frame, spill stores/loads, barriers). Every `gemm<Shape<...>>`
instance must be present exactly once, with its numbers, for K2, K3 and K4: a
missing, unexpected or unparsed instance is FAIL. A K4 gemm whose spill stores or
loads exceed its K3 twin (same K, N, projections, first, TPW) is a FLAG only: the
image is still tagged, no group split is applied (a split is a new template and a
new review), and the rung-1 timing decides.

    python3 ptxas_report.py tc_prefill=build-tc_prefill.log prefill_7b=build-prefill_7b.log
"""
import json
import re
import shutil
import subprocess
import sys

import tile

SCHEMA = "k4-tc-ptxas/1"
ENTRY = re.compile(r"ptxas info\s*: Compiling entry function '([^']+)' for '(sm_\d+)'")
PROPS = re.compile(r"ptxas info\s*: Function properties for (\S+)")
FRAME = re.compile(r"^\s*(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads")
USED = re.compile(r"ptxas info\s*: Used (\d+) registers")
BARRIERS = re.compile(r"used (\d+) barriers")
SMEM = re.compile(r"(\d+) bytes smem")
DIAGNOSTIC = re.compile(r"ptxas (warning|error)\s*: (.*)")
SHAPE = re.compile(r"5ShapeILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)EE")
# Itanium length-prefixed namespace of each library's gemm (exl3::<ns>::{anon}::gemm);
# recorded per instance as a check on the parse, not required to match.
NAMESPACE = {"tc_prefill": "11moe_prefill", "prefill_7b": "15moe_prefill_try"}
GEMM = "4gemmI"
STATS = ("registers", "stack", "spill_stores", "spill_loads")


def parse(text):
    """{name: record} of every function ptxas described, plus its diagnostics."""
    functions, diagnostics = {}, []
    entry = props = None

    def record(name):
        return functions.setdefault(name, dict(entry=False, arch=None, registers=None, barriers=None,
                                               smem=None, stack=None, spill_stores=None,
                                               spill_loads=None, blocks=0))

    for line in text.splitlines():
        m = ENTRY.search(line)
        if m:
            entry = m[1]
            r = record(entry)
            r["entry"], r["arch"] = True, m[2]
            r["blocks"] += 1
            continue
        m = PROPS.search(line)
        if m:
            props = m[1]
            record(props)
            continue
        m = FRAME.search(line)
        if m and props is not None:
            r = functions[props]
            r["stack"], r["spill_stores"], r["spill_loads"] = map(int, m.groups())
            props = None
            continue
        m = USED.search(line)
        if m and entry is not None:
            r = functions[entry]
            r["registers"] = int(m[1])
            b = BARRIERS.search(line)
            s = SMEM.search(line)
            r["barriers"] = int(b[1]) if b else 0
            r["smem"] = int(s[1]) if s else 0
            entry = None
            continue
        m = DIAGNOSTIC.search(line)
        if m:
            diagnostics.append(dict(level=m[1], text=m[2].strip()))
    return functions, diagnostics


def gemms(functions, library):
    """({shape key: (name, record)}, [unparsed gemm names], [duplicate keys])."""
    found, unparsed, duplicates = {}, [], []
    for name, rec in functions.items():
        # Each library has its own log, so any gemm in it is that library's; the
        # namespace token is not required (anonymous-namespace mangling varies).
        if GEMM not in name:
            continue
        m = SHAPE.search(name.split(GEMM, 1)[1])
        if not m:
            unparsed.append(name)
            continue
        key = tuple(map(int, m.groups()))
        if key in found:
            duplicates.append(list(key))
        found[key] = (name, rec)
    return found, unparsed, duplicates


def library_report(library, text, demangle=None):
    functions, diagnostics = parse(text)
    found, unparsed, duplicates = gemms(functions, library)
    expected = tile.gemm_instances(library)
    cap = tile.register_cap(library)
    errors, flags = [], []
    if len(set(expected)) != len(expected):
        raise ValueError(f"{library}: duplicate expected gemm instance")
    missing = [list(k) for k in expected if k not in found]
    unexpected = [list(k) for k in found if k not in expected]
    incomplete = [list(k) for k, (_, r) in found.items() if any(r[s] is None for s in STATS)]
    for what, items in (("missing gemm instances", missing), ("unexpected gemm instances", unexpected),
                        ("gemm instances without full ptxas stats", incomplete),
                        ("unparsed gemm names", unparsed), ("duplicate gemm instances", duplicates)):
        if items:
            errors.append(f"{library}: {what}: {items}")
    if any(r["blocks"] > 1 for r in functions.values()):
        errors.append(f"{library}: an entry function was compiled more than once (one sm_80 pass expected)")
    rows = []
    for key in expected:
        if key not in found:
            continue
        name, rec = found[key]
        shape = tile.Shape(*key)
        rows.append(dict(shape=list(key), bits_x2=key[5], k=key[5] // 2, name=name,
                         namespace=NAMESPACE[library] in name,
                         demangled=demangle(name) if demangle else None,
                         smem_dynamic=shape.smem_bytes, register_cap=cap,
                         two_pass=tile.two_pass(library, shape),
                         **{s: rec[s] for s in STATS + ("barriers",)}))
    twins = []
    for key in expected:
        if key[5] != tile.K4_BITS:
            continue
        twin = key[:5] + (6,)
        if key not in found or twin not in found:
            errors.append(f"{library}: K4 gemm {list(key)} has no K3 twin {list(twin)} in the log")
            continue
        k4, k3 = found[key][1], found[twin][1]
        if any(r[s] is None for r in (k4, k3) for s in STATS):
            continue  # already an error ("without full ptxas stats"); never compare None
        above = k4["spill_stores"] > k3["spill_stores"] or k4["spill_loads"] > k3["spill_loads"]
        twins.append(dict(k4=list(key), k3=list(twin), k4_registers=k4["registers"],
                          k3_registers=k3["registers"], k4_spill=[k4["spill_stores"], k4["spill_loads"]],
                          k3_spill=[k3["spill_stores"], k3["spill_loads"]], flag=above))
        if above:
            flags.append(f"{library}: K4 gemm {list(key)} spills {k4['spill_stores']}/{k4['spill_loads']} "
                         f"bytes (stores/loads) above its K3 twin {k3['spill_stores']}/{k3['spill_loads']}; "
                         "no group split applied (new template + new review, REVIEW P2-5)")
    gemm_names = {found[k][0] for k in found}
    others = [dict(name=n, demangled=demangle(n) if demangle else None,
                   **{s: r[s] for s in ("entry",) + STATS + ("barriers",)})
              for n, r in sorted(functions.items()) if n not in gemm_names]
    return dict(library=library, register_cap=cap, gemms=rows, k4_vs_k3=twins, other_functions=others,
                diagnostics=diagnostics, missing=missing, unexpected=unexpected, unparsed=unparsed,
                errors=errors, flags=flags,
                counts=dict(k2=sum(r["bits_x2"] == 4 for r in rows), k3=sum(r["bits_x2"] == 6 for r in rows),
                            k4=sum(r["bits_x2"] == 8 for r in rows), functions=len(functions)))


def report(logs, demangle=None):
    """{library: log text} -> the full report with an overall status."""
    libraries = {lib: library_report(lib, text, demangle) for lib, text in logs.items()}
    if set(libraries) != set(tile.SHAPES):
        raise ValueError(f"need logs for {sorted(tile.SHAPES)}")
    errors = [e for r in libraries.values() for e in r["errors"]]
    flags = [f for r in libraries.values() for f in r["flags"]]
    status = "FAIL" if errors else "FLAG" if flags else "OK"
    return dict(schema=SCHEMA, status=status, errors=errors, flags=flags, libraries=libraries)


def cxxfilt():
    """A demangler backed by c++filt, or None when the tool is absent."""
    tool = shutil.which("c++filt")
    if tool is None:
        return None

    def demangle(name):
        try:
            out = subprocess.run([tool, name], capture_output=True, text=True, timeout=10, check=True)
        except (OSError, subprocess.SubprocessError):
            return None
        text = out.stdout.strip()
        return text if text and text != name else None
    return demangle


def _v(value):
    return "-" if value is None else value


def _spill(row):
    return "-" if row["spill_stores"] is None else f"{row['spill_stores']}/{_v(row['spill_loads'])}"


def text(rep):
    lines = [f"K4TC_PTXAS status={rep['status']} errors={len(rep['errors'])} flags={len(rep['flags'])}"]
    for lib, r in rep["libraries"].items():
        c = r["counts"]
        lines.append("")
        lines.append(f"[{lib}] register cap {r['register_cap']}; gemm instances K2={c['k2']} K3={c['k3']} "
                     f"K4={c['k4']}; entry/device functions recorded: {c['functions']}")
        lines.append(f"{'K':>2} {'shape (K,N,proj,first,TPW,bits)':<34} {'regs':>4} {'stack':>5} "
                     f"{'spill st/ld':>11} {'smem':>6} pass")
        for row in r["gemms"]:
            lines.append(f"{row['k']:>2} {str(tuple(row['shape'])):<34} {_v(row['registers']):>4} {_v(row['stack']):>5} "
                         f"{_spill(row):>11} {row['smem_dynamic']:>6} {'two' if row['two_pass'] else 'one'}")
        lines.append("K4 vs K3 twin (registers, spill stores/loads):")
        for t in r["k4_vs_k3"]:
            lines.append(f"  {str(tuple(t['k4'])):<34} K4 {t['k4_registers']:>3} regs {t['k4_spill'][0]}/"
                         f"{t['k4_spill'][1]}  K3 {t['k3_registers']:>3} regs {t['k3_spill'][0]}/"
                         f"{t['k3_spill'][1]}  {'FLAG' if t['flag'] else 'ok'}")
        lines.append("other functions (registers, stack, spill st/ld):")
        for f in r["other_functions"]:
            lines.append(f"  {_v(f['registers']):>4} {_v(f['stack']):>5} {_spill(f):>9}  "
                         f"{f['demangled'] or f['name']}")
        for d in r["diagnostics"]:
            lines.append(f"  ptxas {d['level']}: {d['text']}")
    for e in rep["errors"]:
        lines.append("ERROR " + e)
    for f in rep["flags"]:
        lines.append("FLAG " + f)
    return "\n".join(lines) + "\n"


def main(argv):
    logs = {}
    for arg in argv[1:]:
        lib, path = arg.split("=", 1)
        with open(path, errors="replace") as f:
            logs[lib] = f.read()
    rep = report(logs, cxxfilt())
    sys.stdout.write(text(rep))
    return 1 if rep["status"] == "FAIL" else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
