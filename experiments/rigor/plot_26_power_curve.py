#!/usr/bin/env python3
"""
plot_26_power_curve.py — figure for run_26: effect flat, detection tracks n.

Two panels sharing an x-axis (test-set size n, log scale):
  top:    mean mBERT-GPT Joint-F1 gap per n  (flat line = effect size stable)
  bottom: P(individually significant) per n  (rising line = detection is what n buys)

The visual argument of C2's reframe: the gap does not grow with n, only its
detectability does — so Table 4's significant/n.s. split is a power artifact, and
the mBERT advantage generalizes to held-out languages within AND across families.

Reads results/run_26_frde_downsample_power.json. No recompute.
"""
import json
from pathlib import Path

RES = Path(__file__).with_name("results") / "run_26_frde_downsample_power.json"
OUT = Path(__file__).with_name("results") / "run_26_power_curve.png"


def main():
    data = json.load(open(RES))
    results = data["results"]
    alpha = data["alpha"]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"French": "#1a7f37", "German": "#8250df", "Indonesian": "#cf222e"}
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.5, 6), sharex=True)

    for lang, r in results.items():
        ns = [c["n"] for c in r["curve"]]
        diffs = [c["mean_diff"] for c in r["curve"]]
        sigs = [c["sig_rate"] for c in r["curve"]]
        col = colors.get(lang, "#57606a")
        ax1.plot(ns, diffs, "o-", color=col, label=f"{lang} (N={r['N']})")
        ax2.plot(ns, sigs, "o-", color=col, label=lang)

    ax1.axhline(0, color="#c00", lw=0.8, ls="--")
    ax1.set_ylabel("mean Joint-F1 gap\n(mBERT − GPT-4o)")
    ax1.set_title("Effect size is flat; only detection tracks n", fontsize=11)
    ax1.legend(fontsize=8, loc="lower right")
    ax1.margins(y=0.3)

    ax2.axhline(0.8, color="#888", lw=0.8, ls=":")
    ax2.axvline(62, color="#888", lw=0.8, ls=":")
    ax2.annotate("HI/TE n=62", (62, 0.05), fontsize=8, color="#888",
                 rotation=90, va="bottom", ha="right")
    ax2.set_ylabel(f"P(significant)\nat α={alpha}")
    ax2.set_xlabel("test-set size n (log scale)")
    ax2.set_xscale("log")
    ax2.set_ylim(-0.03, 1.05)
    ax2.legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    fig.savefig(OUT, dpi=150)
    print(f"figure -> {OUT}")


if __name__ == "__main__":
    main()
