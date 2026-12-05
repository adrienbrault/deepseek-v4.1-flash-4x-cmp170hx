#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib>=3.9"]
# ///
# SPDX-License-Identifier: MIT
"""Draw README and history SVGs from published summaries: uv run bench/plot.py.

Style, palette and SVG text follow the GLM-5.3-Flash and Flash-Next recipes.
Historical qualifications stay dated; only same-chain controls support a causal
comparison. Missing stream metrics and memory categories are never inferred.
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "bench/results"
OUT = ROOT / "docs/img"
CURRENT = RESULTS / "2026-11-15-current-r7d-qualification/summary.json"
PREVIOUS = RESULTS / "2026-11-15-current-r7c-qualification/summary.json"
EARLIER = RESULTS / "2026-11-14-current-r7b-qualification/summary.json"
DECODE, AGG, PREFILL, AGG_ONE = "#0969da", "#cf222e", "#8250df", "#f0a8ad"
ORANGE, BLUE, TEAL, AMBER, SLATE = "#ea580c", "#2563eb", "#0d9488", "#d97706", "#64748b"
plt.rcParams.update({
    "figure.dpi": 110,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial", "sans-serif"],
    "font.size": 10,
    "axes.edgecolor": "#cbd5e1",
    "axes.labelcolor": "#475569",
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.titlecolor": "#0f172a",
    "xtick.color": "#475569",
    "ytick.color": "#64748b",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "svg.fonttype": "none",
    "svg.hashsalt": "deepseek-recipe",
})


def read(path):
    rec = json.loads(path.read_text())
    assert {c["concurrency"] for c in rec["decode"]["cells"]} == {1, 4, 8}
    assert not rec["prefill"]["cells"] or {(c["prompt_tokens"], c["concurrency"]) for c in rec["prefill"]["cells"]} == {
        (n, c) for n in (2048, 8192) for c in (1, 4, 8)
    }
    return rec


def save(fig, name, caption):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / name, format="svg", bbox_inches="tight", metadata={"Title": caption, "Date": None})
    # Matplotlib emits trailing spaces inside SVG path data; normalize for review.
    path = OUT / name
    path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    plt.close(fig)


def style(ax):
    ax.grid(axis="y", color="#eaeef2")
    ax.set_axisbelow(True)


def annotate(ax, xs, ys, color, fmt="{:.1f}", dy=7):
    for x, y in zip(xs, ys):
        ax.annotate(fmt.format(y), (x, y), textcoords="offset points", xytext=(0, dy),
                    ha="center", fontsize=8.5, color=color)


def decode(current, previous):
    cells = {c["concurrency"]: c for c in current["decode"]["cells"]}
    xs = sorted(cells)
    fig, ax = plt.subplots(figsize=(10.4, 4.4))
    ys = [cells[c]["mean_tok_s"] for c in xs]
    ax.plot(xs, ys, marker="o", color=AGG, linewidth=2, label="current-r7d · 2026-11-15 · one ON boot")
    annotate(ax, xs, ys, AGG)
    refs = [cells[c]["reference_tok_s"] for c in xs]
    ax.plot(xs, refs, marker="o", color=DECODE, linestyle="--", linewidth=1.8,
            label="current-r7c · 2026-11-15 · stored same-day reference")
    annotate(ax, xs, refs, DECODE, dy=-16)
    ax.set(title="Decode aggregate against concurrency, dated qualifications", xlabel="concurrent requests",
           ylabel="decode tokens per second, sum of measured stream rates", ylim=(0, max(ys) * 1.4))
    ax.set_xticks(xs)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    style(ax)
    fig.suptitle("Frozen chat · 400 tokens/request · temperature 0, seed 15 · TP4, four Gen2 x16, 175 W/GPU\n"
                 "c1/c4 ordered, c8 burst · r7d ordered c8: 419.7 tok/s (not deciding) · stored cross-boot reference", fontsize=10)
    print("decode:", {c: {"r7d": cells[c]["mean_tok_s"], "protocol": cells[c]["protocol"],
                          "r7c_reference": cells[c]["reference_tok_s"]} for c in xs})
    save(fig, "decode-concurrency.svg", "Current-r7d decode and same-day current-r7c reference, c1/c4 ordered, c8 burst")


def prefill(current):
    cells = {(c["prompt_tokens"], c["concurrency"]): c for c in current["prefill"]["cells"]}
    xs = [1, 4, 8]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2))
    for ax, field, title, ylabel, fmt in (
        (axes[0], "ttft_s", "Time to first token", "seconds, median of scored batches", "{:.2f}"),
        (axes[1], "input_tok_s", "Aggregate input rate", "input tokens per second, batch aggregate", "{:,.0f}"),
    ):
        for n, color in ((2048, DECODE), (8192, PREFILL)):
            ys = [cells[n, c][field] for c in xs]
            ax.plot(xs, ys, marker="o", color=color, linewidth=2, label=f"{n:,} nominal tokens/request")
            annotate(ax, xs, ys, color, fmt=fmt, dy=7 if n == 8192 else -16)
        ax.set(title=title, xlabel="concurrent requests", ylabel=ylabel, ylim=(0, max(c[field] for c in cells.values()) * 1.3))
        ax.set_xticks(xs)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        style(ax)
    fig.suptitle("Cold prefill · current-r7c · 2026-11-15 · one ON boot, median of three scored batches\n"
                 "Temperature 0 · thinking off · one output token · zero prompt-cache hits · host cache warm-steady", fontsize=10)
    print("prefill:", current["prefill"]["cells"])
    save(fig, "prefill.svg", "Current-r7c cold prefill TTFT and aggregate input rate at 2K and 8K, c1/c4/c8")


def history(current, previous, earlier):
    records = [earlier, previous, current]
    # docs/HISTORY.md is the promotion index; only entries with numeric summaries appear.
    index = (ROOT / "docs/HISTORY.md").read_text()
    fig, ax = plt.subplots(figsize=(10.4, 4.2))
    for c, color in ((1, DECODE), (4, AGG), (8, PREFILL)):
        ys = []
        for rec in records:
            assert f'| {rec["configuration"]} |' in index
            ys.append(next(cell["mean_tok_s"] for cell in rec["decode"]["cells"] if cell["concurrency"] == c))
        ax.plot(range(len(records)), ys, marker="o", color=color, linewidth=2, label=f"c{c} aggregate")
        annotate(ax, range(len(records)), ys, color)
    ax.set_xticks(range(len(records)), [f'{r["configuration"]}\n{r["date_utc"]}' for r in records])
    ax.set(xlim=(-.25, len(records) - .75), ylim=(0, 530), ylabel="decode tokens per second, sum of measured stream rates",
           title="Daily definitions over promotions (docs/HISTORY.md)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    style(ax)
    fig.suptitle("Frozen chat prompts · 400 output tokens/request · temperature 0, seed 15 · four Gen2 x16, 175 W/GPU\n"
                 "r7b: two-boot mean; r7c/r7d: one boot · c8 burst; 11-15 c1/c4 ordered · cross-boot drift limits attribution.", fontsize=10)
    print("history:", [(r["configuration"], r["date_utc"], {c["concurrency"]: c["mean_tok_s"] for c in r["decode"]["cells"]}) for r in records])
    save(fig, "history.svg", "Daily promotion history with dated c1/c4/c8 suite decode aggregates")


def save_card(fig, name, caption):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.savefig(path, format="svg", facecolor="none", edgecolor="none",
                metadata={"Title": caption, "Date": None})
    svg = path.read_text()
    m = re.search(r'viewBox="0 0 ([0-9.]+) ([0-9.]+)"', svg)
    if m:
        w, h = float(m.group(1)), float(m.group(2))
        rect = (f'  <rect x="0.75" y="0.75" width="{w - 1.5:.2f}" height="{h - 1.5:.2f}" '
                f'rx="10" ry="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.1"/>\n')
        svg = svg.replace('<g id="figure_1">\n', f'<g id="figure_1">\n{rect}', 1)
    path.write_text("\n".join(line.rstrip() for line in svg.splitlines()) + "\n")
    plt.close(fig)


def vram(memory):
    """Show the TP-limited KV upper bound alongside measured model and graph sizes."""
    ranks = memory["ranks"]
    capacities = [row["nominal_gib"] for row in ranks]
    shared_kv = memory["shared_kv_budget_gib_per_rank"]
    weights = [row["model_load_gib"] for row in ranks]
    graphs = [row["graph_bytes"] / 2**30 for row in ranks]
    remaining = [capacity - weight - shared_kv - graph
                 for capacity, weight, graph in zip(capacities, weights, graphs)]
    segments = (("Model + buffers", weights, BLUE),
                ("Shared KV budget", [shared_kv] * len(ranks), TEAL),
                ("CUDA graphs", graphs, AMBER),
                ("Other + headroom", remaining, "#cbd5e1"))
    fig, ax = plt.subplots(figsize=(11.6, 3.8))
    fig.subplots_adjust(left=0.075, right=0.965, top=0.71, bottom=0.23)
    xs = range(len(ranks))
    left = [0.0] * len(ranks)
    for label, widths, color in segments:
        ax.barh(xs, widths, left=left, height=0.56, color=color,
                label=f"{label}  {sum(widths):.1f} GiB")
        left = [a + b for a, b in zip(left, widths)]
    ax.set_yticks(xs, [f'tp{row["rank"]}' for row in ranks])
    ax.invert_yaxis()
    ax.set_xlim(0, max(capacities) + 2)
    ax.set_xlabel("Nominal GPU capacity (GiB)")
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.03, -0.29), ncol=4,
              frameon=False, fontsize=9, handlelength=1.1, columnspacing=1.5)
    fig.text(0.032, 0.905, "GPU memory by tensor-parallel rank",
             fontsize=13, fontweight="bold", color="#0f172a")
    fig.text(0.032, 0.823, "Base-only public image · 304 GiB nominal HBM · KV budget limited by the smallest rank budget",
             fontsize=9.2, color=SLATE)
    save_card(fig, "vram-breakdown.svg", "Public base-only model, KV budget, graphs and remaining nominal capacity")


def headline(summary):
    """Only allowlisted headline summaries; incomplete cells remain gaps."""
    assert summary["schema"] in ("headline-summary/1", "headline-summary/2")
    streamlined = summary["schema"] == "headline-summary/2"
    cells = summary["cells"]
    xs = [1, 4, 8] + ([16] if "specbench-subset-c16" in cells else [])
    x_pos = list(range(len(xs)))
    x_labels = [f"c{c}" for c in xs]
    extra = len(xs) - 3
    hw = f'{summary["date_utc"]} UTC · TP4'
    if summary.get("hardware"):
        hw += f' · {summary["hardware"]["pcie"]} · {summary["hardware"]["power_cap_w_per_gpu"]} W/GPU'
    hw += " · T=0"
    if summary.get("profile_label"):
        hw += f' · {summary["profile_label"]}'
    if not summary["publication_ready"]:
        hw += " · INCOMPLETE DRAFT"

    def values(keys, field, scale=1.0):
        out = []
        for k in keys:
            v = cells.get(k, {}).get(field, float("nan"))
            out.append(v * scale if v == v else float("nan"))
        return out

    def style_panel(ax, title, ymax, x_right=2.35):
        ax.set_title(title, loc="left", pad=12, fontsize=10.5, fontweight="bold", color="#0f172a")
        ax.set_xticks(x_pos, x_labels)
        ax.set_xlim(-0.32, x_right + extra)
        ax.set_ylim(0, ymax)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color("#cbd5e1")
        ax.tick_params(axis="y", length=0, pad=6, labelsize=9)
        ax.tick_params(axis="x", length=0, pad=7, labelsize=9.5)
        ax.grid(axis="y", color="#f1f5f9", linewidth=1.0)
        ax.set_axisbelow(True)

    def plot_single(ax, ys, color, title, fmt="{:.1f}"):
        ymax = max(v for v in ys if v == v) * 1.24
        ax.fill_between(x_pos, 0, ys, color=color, alpha=0.09, zorder=1)
        ax.plot(x_pos, ys, color=color, linewidth=2.4, marker="o", markersize=7.5,
                markerfacecolor=color, markeredgecolor="#ffffff", markeredgewidth=1.8, zorder=3)
        for x, y in zip(x_pos, ys):
            if y == y:
                ax.annotate(fmt.format(y), (x, y), textcoords="offset points", xytext=(0, 10),
                            ha="center", va="bottom", fontsize=9, fontweight="bold", color=color)
        style_panel(ax, title, ymax, x_right=2.32)

    def plot_ttft(ax, p50, p99, title, fmt="{:.0f}"):
        ymax = max(v for v in (p50 + p99) if v == v) * 1.24
        ax.plot(x_pos, p99, color=AMBER, linewidth=2.1, linestyle="--", marker="o", markersize=6.5,
                markerfacecolor=AMBER, markeredgecolor="#ffffff", markeredgewidth=1.6, zorder=3)
        ax.plot(x_pos, p50, color=TEAL, linewidth=2.4, marker="o", markersize=7.5,
                markerfacecolor=TEAL, markeredgecolor="#ffffff", markeredgewidth=1.8, zorder=4)
        for x, y50, y99 in zip(x_pos, p50, p99):
            distinct_p99 = y99 == y99 and (y50 != y50 or abs(y99 - y50) > ymax * 0.04)
            if distinct_p99:
                ax.annotate(fmt.format(y99), (x, y99), textcoords="offset points", xytext=(0, 9),
                            ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=AMBER)
            if y50 == y50:
                room_below = y50 > ymax * 0.16
                dy = -16 if distinct_p99 and room_below and abs(y99 - y50) < ymax * 0.22 else 10
                va = "top" if dy < 0 else "bottom"
                ax.annotate(fmt.format(y50), (x, y50), textcoords="offset points", xytext=(0, dy),
                            ha="center", va=va, fontsize=8.8, fontweight="bold", color=TEAL)
        if p99[-1] == p99[-1]:
            ax.annotate("p99", (x_pos[-1], p99[-1]), textcoords="offset points", xytext=(10, 0),
                        ha="left", va="center", fontsize=8.8, fontweight="bold", color=AMBER)
        if p50[-1] == p50[-1]:
            ax.annotate("p50", (x_pos[-1], p50[-1]), textcoords="offset points", xytext=(10, 0),
                        ha="left", va="center", fontsize=8.8, fontweight="bold", color=TEAL)
        style_panel(ax, title, ymax, x_right=2.55)

    # 1. Spec-Bench card
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.1))
    fig.subplots_adjust(left=0.055, right=0.97, top=0.72, bottom=0.14, wspace=0.28)
    keys = ["specbench-c1_36-c1" if c == 1 and streamlined else f"specbench-subset-c{c}" for c in xs]
    plot_single(axes[0], values(keys, "output_tok_s"), ORANGE, "Wall output tok/s")
    plot_single(axes[1], values(keys, "per_stream_tok_s"), BLUE, "Per-stream decode tok/s")
    plot_ttft(axes[2], values(keys, "ttft_p50_ms"), values(keys, "ttft_p99_ms"), "TTFT, ms", fmt="{:.0f}")
    geometry = " / ".join(["36"] + ["120"] * (len(xs) - 1)) + " prompts" if streamlined else "120 prompts"
    fig.text(0.032, 0.905, "Spec-Bench — mixed prefill & decode", fontsize=13, fontweight="bold", color="#0f172a")
    fig.text(0.032, 0.842, f"{hw} · {geometry} · 256 forced tokens · wall output includes prefill",
             fontsize=9.2, color=SLATE)
    save_card(fig, "headline-agent.svg", f"{hw}; Spec-Bench wall output, per-stream rate and TTFT")

    # 2. Cached code card
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.1))
    fig.subplots_adjust(left=0.055, right=0.97, top=0.72, bottom=0.14, wspace=0.28)
    if streamlined:
        keys = [f"code-shared-t65536-a8192-c{c}" for c in xs]
        plot_single(axes[0], values(keys, "aggregate_tok_s"), BLUE, "Aggregate decode tok/s")
        plot_single(axes[1], values(keys, "per_stream_tok_s"), BLUE, "Per-stream decode tok/s")
        plot_ttft(axes[2], values(keys, "ttft_p50_ms", 1e-3), values(keys, "ttft_p99_ms", 1e-3),
                  "Append TTFT, s", fmt="{:.1f}s")
        fig.text(0.032, 0.905, "Cached code (64K + 8K) — steady-state decode", fontsize=13, fontweight="bold", color="#0f172a")
        c16_tokens = cells.get("code-shared-t65536-a8192-c16", {}).get("output_tokens_per_stream")
        tokens = f"400 forced tokens ({c16_tokens:,} at c16)" if c16_tokens else "400 forced tokens"
        fig.text(0.032, 0.842, f"{hw} · 64K cached prefix + 8K append · {tokens} · seed 15",
                 fontsize=9.2, color=SLATE)
    else:
        contexts = ((1024, 2048, BLUE), (32768, 2048, ORANGE), (65536, 8192, TEAL))
        for p, a, color in contexts:
            keys = [f"code-shared-t{p}-a{a}-c{c}" for c in xs]
            for ax, field, scale in zip(axes, ("aggregate_tok_s", "per_stream_tok_s", "ttft_p50_ms"), (1.0, 1.0, 1e-3)):
                ax.plot(x_pos, values(keys, field, scale), marker="o", linewidth=2.1, color=color, label=f"{p//1024}K + {a//1024}K")
        for ax, label in zip(axes, ("Aggregate decode tok/s", "Per-stream decode tok/s", "Append TTFT p50, s")):
            style_panel(ax, label, ax.get_ylim()[1] * 1.18, x_right=2.32)
            ax.legend(frameon=False, fontsize=8.5)
        fig.text(0.032, 0.905, "Cached code — steady-state decode", fontsize=13, fontweight="bold", color="#0f172a")
        fig.text(0.032, 0.842, f"{hw} · 400 forced tokens · seed 15 · shared cached prefix",
                 fontsize=9.2, color=SLATE)
    save_card(fig, "headline-code.svg", f"{hw}; cached-code decode and append TTFT")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--headline", type=Path, help="sanitized headline summary; otherwise draw dated suite history")
    parser.add_argument("--vram", type=Path, help="per-rank GPU memory receipt to plot with the headline")
    parser.add_argument("--output-dir", type=Path, help="stage generated figures in a local directory")
    args = parser.parse_args()
    if args.output_dir:
        OUT = args.output_dir
    if args.headline:
        headline(json.loads(args.headline.read_text()))
        if args.vram:
            vram(json.loads(args.vram.read_text()))
        raise SystemExit(0)
    if args.vram:
        parser.error("--vram requires --headline")
    current, previous, earlier = read(CURRENT), read(PREVIOUS), read(EARLIER)
    decode(current, previous)
    # Retain the explicitly dated r7c historical figure; no absolute r7d prefill.
    prefill(previous)
    history(current, previous, earlier)
    print("memory: omitted; no current-r7d category measurements in the retained summaries")
    print("wrote decode-concurrency.svg, prefill.svg, history.svg")
