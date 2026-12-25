"""Draws the two figures of the project page from results/verdicts.json.

Run:  python3 make_figures.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "results/verdicts.json")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "figures")
ENC = ["rate", "latency", "delta", "learned"]
NAME = {"rate": "Rate", "latency": "Latency", "delta": "Delta", "learned": "Learned"}
COL = {"rate": "#0B6B66", "latency": "#A9660F", "delta": "#5B4B8A", "learned": "#B23A48"}
MARK = {"rate": "o", "latency": "s", "delta": "^", "learned": "D"}
DASH = {"rate": "-", "latency": "--", "delta": "-.", "learned": ":"}
NETS = ["wide", "deep", "recurrent"]
NMARK = {"wide": "o", "deep": "s", "recurrent": "^"}
INK, GREY = "#15232D", "#5F6B73"
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "axes.titlesize": 9.5, "axes.titlelocation": "left", "legend.fontsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY,
                     "text.color": INK, "axes.labelcolor": INK, "legend.frameon": False,
                     "savefig.dpi": 220, "font.family": "sans-serif"})

V = json.loads(SRC.read_text())
C = V["cells"]
BUD = V["plan"]["budgets"]
OUT.mkdir(parents=True, exist_ok=True)


def person(e, n, b):
    return np.array(C[f"{e}|{n}|{b}"]["person_accuracy"])


def fig_swap():
    P = np.array([[person(e, n, 240) for n in NETS] for e in ENC])      # [encoder, network, person]
    ip = np.random.default_rng(1).integers(0, P.shape[2], (10000, P.shape[2]))
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.1), layout="constrained", width_ratios=[1, 1.15])
    for i, e in enumerate(ENC):
        m = P[i].mean(1)
        a.plot([m.min(), m.max()], [i, i], color=COL[e], lw=1.2, alpha=0.5, zorder=1)
        for j, n in enumerate(NETS):
            a.plot(m[j], i + (j - 1) * 0.16, NMARK[n], ms=6, color=COL[e], mec="white", mew=0.6)
    for n in NETS:
        a.plot([], [], NMARK[n], ms=6, color=GREY, label=n.capitalize() + (" (main)" if n == "wide" else ""))
    a.set_yticks(range(4), [NAME[e] for e in ENC])
    a.set_ylim(3.6, -0.6)
    a.set_xlim(58.5, 68.5)
    a.set_xlabel("Accuracy on session 3 (%)")
    a.set_title("Four encoders, three networks")
    a.grid(axis="x", color="#E3E8E6", lw=0.7)
    a.set_axisbelow(True)
    a.legend(title="Network", loc="upper left", title_fontsize=8, handletextpad=0.2, borderaxespad=0.1)
    A, W = P.mean(1), P.mean(0)
    rows = [("Rate to latency", A[1] - A[0], COL["latency"]), ("Rate to delta", A[2] - A[0], COL["delta"]),
            ("Rate to learned", A[3] - A[0], COL["learned"]), None,
            ("Wide to recurrent", W[2] - W[0], GREY), ("Wide to deep", W[1] - W[0], GREY)]
    b.axvline(0, color=INK, lw=0.8)
    ticks, labels = [], []
    for i, r in enumerate(rows):
        if r is None:
            continue
        lo, hi = np.percentile(r[1][ip].mean(1), [2.5, 97.5])
        b.plot([lo, hi], [i, i], color=r[2], lw=2)
        b.plot(r[1].mean(), i, "o", ms=6.5, color=r[2])
        print(f"{r[0]}: {r[1].mean():+.1f} ({lo:+.1f} to {hi:+.1f})")
        ticks.append(i)
        labels.append(r[0])
    b.set_yticks(ticks, labels)
    b.set_ylim(5.6, -1.0)
    b.set_xlim(-9.5, 3)
    b.text(-9.3, -0.62, "Swap the encoder", color=GREY, fontsize=8, va="center")
    b.text(-9.3, 3.3, "Swap the network", color=GREY, fontsize=8, va="center")
    b.set_xlabel("Change in accuracy (points)")
    b.set_title("What one swap costs")
    b.grid(axis="x", color="#E3E8E6", lw=0.7)
    b.set_axisbelow(True)
    fig.savefig(OUT / "fig_swap.png")
    return fig


def fig_budget():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.3), layout="constrained")
    base, ana = V["baseline"]["accuracy"], C["analog|wide|0"]["accuracy"]
    a.axhline(base, color=INK, lw=0.9, ls=(0, (1, 2)))
    a.text(30, base + 0.25, f"Simple non-spiking classifier, {base:.1f}%", fontsize=8, va="bottom")
    k = (len(ENC) - 1) / 2
    for i, e in enumerate(ENC):
        c = [C[f"{e}|wide|{x}"] for x in BUD]
        style = dict(color=COL[e], marker=MARK[e], ls=DASH[e], ms=5, lw=1.5, mec="white", mew=0.5)
        a.plot([q["spikes"] for q in c], [q["accuracy"] for q in c], label=NAME[e], **style)
        t = np.array([q["time_samples"] for q in c])
        ci = np.array([q["time_ci"] for q in c]).T
        x = np.array([q["spikes"] for q in c]) * 1.035 ** (i - k)
        b.errorbar(x, t, yerr=[t - ci[0], ci[1] - t], elinewidth=0.9, capsize=0, **style)
    for ax in (a, b):
        ax.set_xscale("log")
        ax.set_xticks([30, 60, 120, 240, 480], ["30", "60", "120", "240", "480"])
        ax.minorticks_off()
        ax.set_xlabel("Input spikes used per trial")
        ax.grid(axis="y", color="#E3E8E6", lw=0.7)
        ax.set_axisbelow(True)
    a.set_ylim(54, 70)
    a.set_ylabel("Accuracy on session 3 (%)")
    a.set_title("More spikes help little after about 120")
    b.set_ylim(60, 255)
    b.set_ylabel("Median time to a confident\ndecision (samples of 240)")
    b.set_title("Delta coding is usually the slowest")
    fig.legend(*a.get_legend_handles_labels(), loc="outside lower center", ncols=4, handlelength=2.6)
    fig.savefig(OUT / "fig_budget.png")
    return fig


if __name__ == "__main__":
    fig_swap()
    fig_budget()
