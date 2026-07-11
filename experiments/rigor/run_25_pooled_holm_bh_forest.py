#!/usr/bin/env python3
"""
run_25_pooled_holm_bh_forest.py

Honest single-family Holm-Bonferroni over EVERY language cell ever tested for the
3-seed-majority mBERT vs GPT-4o zero-shot comparison, plus a forest plot.

WHY: significance was originally corrected in four SEPARATE families
(run_14b_5lang m=5, _indonesian m=1, _frde m=3, _seed_majority m=4). Reporting
"3/3 held-out significant" from the m=3 frde family while HI/TE lived in a
different m=5 family is garden-of-forking-paths / uncontrolled family-wise error.
This pools all unique language cells into ONE m=N Holm-BH and reports survivors.

No new data / no bootstrap re-run: reuses the per-language p_raw already in the
run_14b_*_holm_bh.json files (Holm-BH is just a re-ranking of existing p-values).

FRAMING (see key_numbers.md N2 POOLED block): the surviving effect is a consistent
~+0.1 Joint-F1 mBERT>GPT gap across all mid/low-resource languages, significant
wherever test-n is adequate. Do NOT claim significance is *specific to* held-out
cross-family languages — that contrast is confounded with n (sig cells n=325-800,
n.s. cells n=62; Hindi diff +0.1009 > German +0.0916 yet only German is sig).
The forest plot is the honest presentation: effect + CI over all cells, n stated.
"""
import json
import glob
import os

RIGOR_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(RIGOR_DIR, "results")
ALPHA = 0.05

# Which condition each language is, for annotation only (NOT used in the test).
CONDITION = {
    "English": "high-res / in-sweep",
    "Spanish": "high-res / not-in-sweep (HP-confounded)",
    "Hindi": "low-res / in-sweep",
    "Telugu": "low-res / in-sweep",
    "Indonesian": "held-out / cross-family",
    "French": "held-out / cross-family",
    "German": "held-out / cross-family",
}


def load_cells():
    """Collect unique per-language rows from every run_14b_*_holm_bh.json.
    Dedup by language; assert consistency where a language appears in >1 file."""
    cells = {}
    for path in sorted(glob.glob(os.path.join(RESULTS_DIR, "run_14b_*_holm_bh.json"))):
        with open(path) as f:
            data = json.load(f)
        n_boot = data.get("n_bootstrap", 10000)
        for row in data["rows"]:
            lang = row["lang"]
            # bootstrap p=0.0 means p < 1/n_bootstrap; use a conservative floor.
            p = row["p_raw"]
            p_floor = 1.0 / (n_boot + 1)
            p_eff = max(p, p_floor) if p == 0.0 else p
            rec = {
                "lang": lang,
                "n": row["n"],
                "diff": row["diff"],
                "ci": row["ci"],
                "p_raw": p_eff,
                "p_reported": p,
                "src": os.path.basename(path),
            }
            if lang in cells:
                prev = cells[lang]
                if abs(prev["diff"] - rec["diff"]) > 1e-6:
                    print(f"  ! WARN {lang}: diff mismatch "
                          f"{prev['diff']} ({prev['src']}) vs {rec['diff']} ({rec['src']})")
                continue  # keep first occurrence
            cells[lang] = rec
    return list(cells.values())


def holm_bonferroni(cells, alpha=ALPHA):
    """Standard step-down Holm-Bonferroni. Returns cells (sorted asc by p) with
    'thresh' and 'sig' set. Once a hypothesis fails, all later ones fail too."""
    ordered = sorted(cells, key=lambda c: c["p_raw"])
    m = len(ordered)
    still_rejecting = True
    for i, c in enumerate(ordered, start=1):
        thresh = alpha / (m - i + 1)
        c["thresh"] = thresh
        if still_rejecting and c["p_raw"] <= thresh:
            c["sig"] = True
        else:
            still_rejecting = False
            c["sig"] = False
    return ordered, m


def print_table(ordered, m):
    print(f"\nPooled Holm-Bonferroni, single family m={m}, alpha={ALPHA}\n")
    hdr = f"{'rank':<5}{'lang':<12}{'n':>5}{'diff':>9}{'95% CI':>20}{'p_raw':>10}{'Holm thr':>10}  sig"
    print(hdr)
    print("-" * len(hdr))
    for i, c in enumerate(ordered, start=1):
        ci = f"[{c['ci'][0]:+.3f},{c['ci'][1]:+.3f}]"
        p = "<1e-4" if c["p_reported"] == 0.0 else f"{c['p_raw']:.4f}"
        print(f"{i:<5}{c['lang']:<12}{c['n']:>5}{c['diff']:>+9.4f}{ci:>20}"
              f"{p:>10}{c['thresh']:>10.5f}  {'SIG' if c['sig'] else 'n.s.'}")
    n_sig = sum(c["sig"] for c in ordered)
    print(f"\n{n_sig}/{m} significant under one honest joint correction: "
          f"{', '.join(c['lang'] for c in ordered if c['sig'])}")
    print("Reframe: consistent ~+0.1 mBERT>GPT gap across mid/low-res langs, sig where powered.")
    print("Do NOT claim significance is specific-to-held-out — confounded with n (see docstring).")


def forest_plot(ordered, m, out_png):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n(matplotlib not available — skipping forest plot; table above is the artifact.)")
        return
    # plot sorted by effect size (descending) for readability
    rows = sorted(ordered, key=lambda c: c["diff"])
    ys = range(len(rows))
    fig, ax = plt.subplots(figsize=(8, 0.7 * len(rows) + 1.5))
    for y, c in zip(ys, rows):
        lo, hi = c["ci"]
        color = "#1a7f37" if c["sig"] else "#8a8a8a"
        ax.plot([lo, hi], [y, y], color=color, lw=2, zorder=2)
        ax.scatter([c["diff"]], [y], color=color, s=60, zorder=3,
                   marker="o" if c["sig"] else "s")
        ax.annotate(f"n={c['n']}", (hi, y), textcoords="offset points",
                    xytext=(6, 0), va="center", fontsize=8, color="#444")
    ax.axvline(0, color="#c00", lw=1, ls="--", zorder=1)
    ax.set_yticks(list(ys))
    ax.set_yticklabels([f"{c['lang']}\n({CONDITION.get(c['lang'],'')})" for c in rows],
                       fontsize=8)
    ax.set_xlabel("Joint F1  (mBERT − GPT-4o zero-shot)")
    ax.set_title(f"mBERT vs GPT-4o, pooled Holm-BH m={m}\n"
                 "filled circle = significant  ·  square = n.s. (power-limited)",
                 fontsize=10)
    ax.margins(x=0.15, y=0.1)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    print(f"\nForest plot -> {out_png}")


def main():
    cells = load_cells()
    ordered, m = holm_bonferroni(cells)
    print_table(ordered, m)
    out_json = os.path.join(RESULTS_DIR, "run_25_pooled_holm_bh.json")
    with open(out_json, "w") as f:
        json.dump({"alpha": ALPHA, "family_size": m,
                   "n_sig": sum(c["sig"] for c in ordered),
                   "rows": ordered}, f, indent=2)
    print(f"JSON      -> {out_json}")
    forest_plot(ordered, m, os.path.join(RESULTS_DIR, "run_25_pooled_holm_bh_forest.png"))

    # --- self-check: the load-bearing claim must survive the pooled correction ---
    sig = {c["lang"] for c in ordered if c["sig"]}
    assert {"Indonesian", "French", "German"} <= sig, \
        f"held-out cells must survive pooled Holm-BH; got sig={sig}"
    assert "Hindi" not in sig and "Telugu" not in sig, \
        "HI/TE are n=62 and must NOT be claimed significant"
    print("\nself-check OK: ID/FR/DE survive pooled m={}; HI/TE correctly n.s.".format(m))


if __name__ == "__main__":
    main()
