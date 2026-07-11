"""
run_29_pooled_llm_comparators.py

Pools the 5-lang + FR/DE run_14b_*_holm_bh.json files into ONE honest
single-family Holm-Bonferroni per LLM comparator (m=7 each: EN/ES/HI/TE/ID +
FR/DE), then prints a combined comparator-by-language table.

Why a separate family PER comparator, not one m=21 pool
----------------------------------------------------------
GPT-4o, Llama-3.3-70B, and Kimi are three genuinely distinct hypotheses
(mBERT vs each specific model), not three looks at the same hypothesis
split across sessions -- that's what run_25's m=7 pooling was for (the
garden-of-forking-paths problem across separately-corrected language
subsets FOR THE SAME comparator). Pooling across different comparator
MODELS into one family would either over-correct (treating independent
questions as if they compete for the same alpha budget) or, if done
carelessly by naively globbing all run_14b_*.json files together and
deduping by language alone, silently drop one comparator's row per
language in favor of whichever file happens to load first. Neither is
right. This script keeps GPT-4o's existing run_25 pooled family untouched
and adds two new, equally-sized (m=7) families for Llama and Kimi.

Usage
-----
    .venv/bin/python3 experiments/rigor/run_29_pooled_llm_comparators.py
"""

import json
import os
import glob

RIGOR_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(RIGOR_DIR, "results")
ALPHA = 0.05

CONDITION = {
    "English": "high-res / in-sweep",
    "Spanish": "high-res / not-in-sweep (HP-confounded)",
    "Hindi": "low-res / in-sweep",
    "Telugu": "low-res / in-sweep",
    "Indonesian": "held-out / cross-family",
    "French": "held-out / cross-family",
    "German": "held-out / cross-family",
}

# Each comparator's family = the union of its 5-lang + FR/DE run_14b files.
COMPARATORS = {
    "GPT-4o": [
        os.path.join(RESULTS_DIR, "run_14b_5lang_holm_bh.json"),
        os.path.join(RESULTS_DIR, "run_14b_indonesian_holm_bh.json"),
        os.path.join(RESULTS_DIR, "run_14b_frde_holm_bh.json"),
    ],
    "Llama-3.3-70B": [
        os.path.join(RESULTS_DIR, "run_14b_llama_5lang_holm_bh.json"),
        os.path.join(RESULTS_DIR, "run_14b_llama_frde_holm_bh.json"),
    ],
    "Kimi-k2.5": [
        os.path.join(RESULTS_DIR, "run_14b_kimi_5lang_holm_bh.json"),
        os.path.join(RESULTS_DIR, "run_14b_kimi_frde_holm_bh.json"),
    ],
}


def load_cells(paths):
    """Collect unique per-language rows from the given files for ONE comparator.
    Dedup by language; assert consistency where a language appears in >1 file."""
    cells = {}
    for path in paths:
        if not os.path.exists(path):
            print(f"  [skip] {path} not found")
            continue
        with open(path) as f:
            data = json.load(f)
        n_boot = data.get("n_bootstrap", 10000)
        for row in data["rows"]:
            lang = row["lang"]
            p = row["p_raw"]
            p_floor = 1.0 / (n_boot + 1)
            p_eff = max(p, p_floor) if p == 0.0 else p
            rec = {
                "lang": lang, "n": row["n"], "diff": row["diff"],
                "ci": row["ci"], "p_raw": p_eff, "p_reported": p,
                "src": os.path.basename(path),
            }
            if lang in cells:
                prev = cells[lang]
                if abs(prev["diff"] - rec["diff"]) > 1e-6:
                    print(f"  ! WARN {lang}: diff mismatch "
                          f"{prev['diff']} ({prev['src']}) vs {rec['diff']} ({rec['src']})")
                continue
            cells[lang] = rec
    return list(cells.values())


def holm_bonferroni(cells, alpha=ALPHA):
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


def print_table(comparator, ordered, m):
    print(f"\n{comparator}: pooled Holm-Bonferroni, single family m={m}, alpha={ALPHA}\n")
    hdr = f"  {'rank':<5}{'lang':<12}{'n':>5}{'diff':>9}{'95% CI':>20}{'p_raw':>10}{'Holm thr':>10}  sig"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for i, c in enumerate(ordered, start=1):
        ci = f"[{c['ci'][0]:+.3f},{c['ci'][1]:+.3f}]"
        p = "<1e-4" if c["p_reported"] == 0.0 else f"{c['p_raw']:.4f}"
        print(f"  {i:<5}{c['lang']:<12}{c['n']:>5}{c['diff']:>+9.4f}{ci:>20}"
              f"{p:>10}{c['thresh']:>10.5f}  {'SIG' if c['sig'] else 'n.s.'}")
    n_sig = sum(c["sig"] for c in ordered)
    print(f"\n  {n_sig}/{m} significant: {', '.join(c['lang'] for c in ordered if c['sig']) or 'none'}")


def main():
    all_results = {}
    for comparator, paths in COMPARATORS.items():
        print(f"\n{'='*70}\n{comparator}\n{'='*70}")
        cells = load_cells(paths)
        if not cells:
            print(f"  No data for {comparator} -- skipped.")
            continue
        ordered, m = holm_bonferroni(cells)
        print_table(comparator, ordered, m)
        n_sig = sum(c["sig"] for c in ordered)
        all_results[comparator] = {
            "family_size": m, "n_sig": n_sig,
            "rows": sorted(ordered, key=lambda c: c["lang"]),
        }
        out_path = os.path.join(RESULTS_DIR, f"run_29_pooled_{comparator.lower().replace('-', '_').replace('.', '')}.json")
        with open(out_path, "w") as f:
            json.dump({"comparator": comparator, "alpha": ALPHA,
                       "family_size": m, "n_sig": n_sig, "rows": ordered}, f, indent=2)
        print(f"\n  JSON -> {out_path}")

    # ── Combined comparator-by-language summary table ──────────────────────
    print(f"\n\n{'='*70}\nCOMBINED SUMMARY (each comparator independently Holm-BH corrected, m=7)\n{'='*70}")
    langs = ["Indonesian", "French", "German", "Spanish", "Hindi", "Telugu", "English"]
    hdr = f"{'Language':<12}" + "".join(f"{c:>18}" for c in all_results)
    print(hdr)
    print("-" * len(hdr))
    for lang in langs:
        row = f"{lang:<12}"
        for comparator, res in all_results.items():
            match = next((r for r in res["rows"] if r["lang"] == lang), None)
            if match is None:
                row += f"{'--':>18}"
            else:
                flag = "*" if match["sig"] else ""
                row += f"{match['diff']:>+.3f}{flag:<3}{'':>10}"
        print(row)
    print("\n* = significant after that comparator's own Holm-Bonferroni (m=7)")

    combined_out = os.path.join(RESULTS_DIR, "run_29_combined_summary.json")
    with open(combined_out, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nCombined JSON -> {combined_out}")


if __name__ == "__main__":
    main()
