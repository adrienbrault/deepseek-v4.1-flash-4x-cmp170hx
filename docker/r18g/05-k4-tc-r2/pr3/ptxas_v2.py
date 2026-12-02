"""ptxas register and spill report of the rebuilt TC library `_dsv41_tc_moe_C` (PR 3 + 3b).

Input: the `-Xptxas=-v` build log of `build_standalone.py`, which compiles TC-v2
(`moe_v2.cu`) and TC prefill (`moe_prefill.cu`, PR 2's bytes) into one library.

- TC prefill: PR 2's `ptxas_report.library_report("tc_prefill", ...)`, unchanged rules
  (all 18 gemm instances present, K4 above its K3 twin is a FLAG).
- TC-v2: every instance of the five TC-v2 function templates (lane kernel, out-of-line
  unaligned lane tiles, route + gate/up input, down activation, combine) for the seven
  dispatch arms (`lanes.py`) must appear exactly once with full stats; a missing,
  unexpected, unparsed, duplicate or incomplete instance is FAIL.
- A new instance (K4, or the I384 route/activation shapes) whose spill stores or loads
  exceed its K3 twin (same template arguments at bits 6) is a FLAG; a new instance with
  no twin (kKT 12 and 24, the I384 route and activation kernels) is a FLAG on any spill.
- With PR 2's report: any served K2/K3 TC-v2 instance or TC prefill gemm whose
  registers, stack or spills differ from PR 2's build is a FLAG (same source, same
  toolchain: a difference means the compiler treated served code differently).

A FLAG never stops the build and never triggers a restructure: the image is tagged and
the rung-1 timing decides. Only FAIL stops.

    python3 ptxas_v2.py build-tc_moe.log [PR 2 ptxas-report.json]
"""
import json
import re
import sys

import ptxas_report  # PR 2 (round directory)
import lanes

SCHEMA = "k4-tc-v2-ptxas/1"
LIBRARY = "tc_prefill"          # PR 2's key for the TC library (holds TC prefill and TC-v2)
NAMESPACE = "6moe_v2"           # exl3::moe_v2 in the Itanium mangling
PATTERNS = {
    "moe_lane_kernel": re.compile(r"15moe_lane_kernelILi(\d+)ELi(\d+)ELi(\d+)EE"),
    "lane_tiles_unaligned": re.compile(r"20lane_tiles_unalignedILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)EE"),
    "route_and_gate_up_input": re.compile(r"23route_and_gate_up_inputILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)EE"),
    "activate_down_row": re.compile(r"17activate_down_rowILi(\d+)ELi(\d+)EE"),
    "combine_routes": re.compile(r"14combine_routesILi(\d+)EE"),
}
TOKENS = {kind: f"{len(kind)}{kind}" for kind in PATTERNS}
DEVICE_STATS = ("stack", "spill_stores", "spill_loads")
ENTRY_STATS = ("registers",) + DEVICE_STATS
BITS_INDEX = {"moe_lane_kernel": 2, "lane_tiles_unaligned": 3, "route_and_gate_up_input": 3}


def stats_for(kind):
    return ENTRY_STATS if kind in lanes.ENTRY_KINDS else DEVICE_STATS


def classify(functions):
    """({kind: {key: (name, record)}}, unparsed names, duplicate (kind, key), other moe_v2 names)."""
    found = {kind: {} for kind in PATTERNS}
    unparsed, duplicates, other = [], [], []
    for name, rec in functions.items():
        if NAMESPACE not in name:
            continue
        kinds = [kind for kind, token in TOKENS.items() if token in name]
        if not kinds:
            other.append(name)
            continue
        if len(kinds) > 1:
            unparsed.append(name)
            continue
        kind = kinds[0]
        m = PATTERNS[kind].search(name)
        if not m:
            unparsed.append(name)
            continue
        key = tuple(map(int, m.groups()))
        if key in found[kind]:
            duplicates.append([kind, list(key)])
        found[kind][key] = (name, rec)
    return found, unparsed, duplicates, other


def previous_v2(previous):
    """{(kind, key): stats} of the TC-v2 functions in PR 2's report (its tc_prefill other_functions)."""
    if previous is None:
        return None
    out = {}
    for f in previous["libraries"][LIBRARY]["other_functions"]:
        for kind, pattern in PATTERNS.items():
            if NAMESPACE in f["name"] and TOKENS[kind] in f["name"]:
                m = pattern.search(f["name"])
                if m:
                    out[(kind, tuple(map(int, m.groups())))] = {s: f[s] for s in stats_for(kind)}
    return out


def previous_gemms(previous):
    if previous is None:
        return None
    return {tuple(r["shape"]): {s: r[s] for s in ptxas_report.STATS}
            for r in previous["libraries"][LIBRARY]["gemms"]}


def v2_report(text, demangle=None, previous=None):
    functions, diagnostics = ptxas_report.parse(text)
    found, unparsed, duplicates, other = classify(functions)
    expected = lanes.instances()
    new = lanes.new_instances()
    errors, flags, rows, twins = [], [], [], []
    for kind, keys in expected.items():
        missing = [list(k) for k in keys if k not in found[kind]]
        unexpected = [list(k) for k in found[kind] if k not in keys]
        incomplete = [list(k) for k, (_, r) in found[kind].items()
                      if any(r[s] is None for s in stats_for(kind))]
        for what, items in (("missing", missing), ("unexpected", unexpected),
                            ("without full ptxas stats", incomplete)):
            if items:
                errors.append(f"tc_v2: {what} {kind} instances: {items}")
    for what, items in (("unparsed TC-v2 names", unparsed), ("duplicate TC-v2 instances", duplicates)):
        if items:
            errors.append(f"tc_v2: {what}: {items}")
    for name in other:
        flags.append(f"tc_v2: moe_v2 function outside the five expected templates (recorded, not gated): {name}")
    if any(r["blocks"] > 1 for r in functions.values()):
        errors.append("tc_v2: an entry function was compiled more than once (one sm_80 pass expected)")
    old = previous_v2(previous)
    drift = []
    for kind, keys in expected.items():
        for key in keys:
            if key not in found[kind]:
                continue
            name, rec = found[kind][key]
            stats = {s: rec[s] for s in stats_for(kind)}
            bits = key[BITS_INDEX[kind]] if kind in BITS_INDEX else None
            is_new = key in new[kind]
            rows.append(dict(kind=kind, key=list(key), bits_x2=bits, new=is_new, name=name,
                             demangled=demangle(name) if demangle else None, **stats))
            if any(v is None for v in stats.values()):
                continue  # already an error; never compare None
            if is_new:
                twin = lanes.twin(kind, key)
                twin_stats = None
                if twin is not None and twin in found[kind]:
                    twin_stats = {s: found[kind][twin][1][s] for s in stats_for(kind)}
                if twin is not None and (twin_stats is None or any(v is None for v in twin_stats.values())):
                    errors.append(f"tc_v2: {kind} {list(key)} has no complete K3 twin {list(twin)} in the log")
                    continue
                if twin_stats is None:
                    above = stats["spill_stores"] > 0 or stats["spill_loads"] > 0
                    basis = "no K3 twin; any spill"
                else:
                    above = (stats["spill_stores"] > twin_stats["spill_stores"]
                             or stats["spill_loads"] > twin_stats["spill_loads"])
                    basis = f"K3 twin {list(twin)}"
                twins.append(dict(kind=kind, key=list(key), twin=None if twin is None else list(twin),
                                  stats=stats, twin_stats=twin_stats, flag=above))
                if above:
                    flags.append(f"tc_v2: {kind} {list(key)} spills {stats['spill_stores']}/{stats['spill_loads']} "
                                 f"bytes (stores/loads), {basis}"
                                 + ("" if twin_stats is None else
                                    f" {twin_stats['spill_stores']}/{twin_stats['spill_loads']}")
                                 + "; recorded, no restructure")
            elif old is not None:
                before = old.get((kind, key))
                if before != stats:
                    drift.append(dict(kind=kind, key=list(key), pr2=before, now=stats))
                    flags.append(f"tc_v2: served {kind} {list(key)} compiled to {stats}, PR 2's build {before}")
    counts = {kind: len(found[kind]) for kind in PATTERNS}
    counts["lane_k"] = {k: sum(1 for key in found["moe_lane_kernel"] if key[2] == 2 * k) for k in (2, 3, 4)}
    return dict(register_cap=lanes.REGISTER_CAP, rows=rows, twins=twins, drift=drift,
                compared_with_pr2=old is not None, other=other, diagnostics=diagnostics,
                errors=errors, flags=flags, counts=counts, live_lanes={f"{i},{b}": kkt for (i, b), kkt
                                                                        in lanes.live_lanes().items()})


def gemm_drift(prefill, previous):
    """TC prefill gemm stats against PR 2's build (same moe_prefill.cu bytes): FLAGs."""
    old = previous_gemms(previous)
    if old is None:
        return [], []
    drift, flags = [], []
    for row in prefill["gemms"]:
        key = tuple(row["shape"])
        now = {s: row[s] for s in ptxas_report.STATS}
        if old.get(key) != now:
            drift.append(dict(shape=list(key), pr2=old.get(key), now=now))
            flags.append(f"tc_prefill: gemm {list(key)} compiled to {now}, PR 2's build {old.get(key)}")
    return drift, flags


def report(text, demangle=None, previous=None):
    """The TC library log (and optionally PR 2's report) -> the full report with a status."""
    prefill = ptxas_report.library_report(LIBRARY, text, demangle)
    v2 = v2_report(text, demangle, previous)
    drift, drift_flags = gemm_drift(prefill, previous)
    prefill = dict(prefill, drift_vs_pr2=drift)
    errors = prefill["errors"] + v2["errors"]
    flags = prefill["flags"] + drift_flags + v2["flags"]
    status = "FAIL" if errors else "FLAG" if flags else "OK"
    return dict(schema=SCHEMA, status=status, errors=errors, flags=flags, tc_prefill=prefill, tc_v2=v2)


def _v(value):
    return "-" if value is None else value


def text(rep):
    v2 = rep["tc_v2"]
    c = v2["counts"]
    lines = [f"K4TC_V2_PTXAS status={rep['status']} errors={len(rep['errors'])} flags={len(rep['flags'])}",
             "",
             f"[tc_v2] register cap {v2['register_cap']}; moe_lane_kernel K2={c['lane_k'][2]} K3={c['lane_k'][3]} "
             f"K4={c['lane_k'][4]}; lane_tiles_unaligned {c['lane_tiles_unaligned']}; route_and_gate_up_input "
             f"{c['route_and_gate_up_input']}; activate_down_row {c['activate_down_row']}; combine_routes "
             f"{c['combine_routes']}; compared with PR 2's build: {'yes' if v2['compared_with_pr2'] else 'no'}",
             f"{'kind':<24} {'template args':<22} {'regs':>4} {'stack':>5} {'spill st/ld':>11} new"]
    for r in v2["rows"]:
        spill = "-" if r["spill_stores"] is None else f"{r['spill_stores']}/{_v(r['spill_loads'])}"
        lines.append(f"{r['kind']:<24} {str(tuple(r['key'])):<22} {_v(r.get('registers')):>4} "
                     f"{_v(r['stack']):>5} {spill:>11} {'new' if r['new'] else ''}")
    lines.append("new instances vs twin (spill stores/loads):")
    for t in v2["twins"]:
        twin = "none (any spill flags)" if t["twin"] is None else (
            f"{tuple(t['twin'])} {t['twin_stats']['spill_stores']}/{t['twin_stats']['spill_loads']}")
        lines.append(f"  {t['kind']:<24} {str(tuple(t['key'])):<22} {t['stats']['spill_stores']}/"
                     f"{t['stats']['spill_loads']}  twin {twin}  {'FLAG' if t['flag'] else 'ok'}")
    lines.append("live at 43..64 rows (long path), kKT per (I, bits_x2): "
                 + "; ".join(f"({k}) {v}" for k, v in v2["live_lanes"].items()))
    drift = v2["drift"] + rep["tc_prefill"].get("drift_vs_pr2", [])
    lines.append(f"served instances that differ from PR 2's build: {len(drift)}"
                 + ("" if v2["compared_with_pr2"] else " (PR 2 report not given)"))
    for d in v2["diagnostics"]:
        lines.append(f"  ptxas {d['level']}: {d['text']}")
    prefill_text = ptxas_report.text(dict(status=rep["status"], errors=[], flags=[],
                                          libraries={LIBRARY: rep["tc_prefill"]}))
    lines.append("")
    lines.extend(prefill_text.splitlines()[1:])
    for e in rep["errors"]:
        lines.append("ERROR " + e)
    for f in rep["flags"]:
        lines.append("FLAG " + f)
    return "\n".join(lines) + "\n"


def main(argv):
    with open(argv[1], errors="replace") as f:
        log = f.read()
    previous = None
    if len(argv) > 2:
        with open(argv[2]) as f:
            previous = json.load(f)
    rep = report(log, ptxas_report.cxxfilt(), previous)
    sys.stdout.write(text(rep))
    return 1 if rep["status"] == "FAIL" else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
