"""
run_15_e4_per_language_bootstrap.py

Per-language seed-level bootstrap diff (E4 vs System D, E4 vs System E) for
Joint F1, all 4 in-distribution languages (EN/ES/HI/TE). Same method already
used ad hoc for EN/ES/HI in a prior session (see key_numbers.md, 2026-06-23
entry) — this script makes it reproducible and adds the missing Telugu row
(needed for the consolidated §6.3 table, REWRITE_GUIDE.md "tables over prose"
rule).

Method: seed-level bootstrap (not per-example — no cross-system per-example
pairing infra exists, same justification as the Overall-level TOST in this
project). Resamples seeds with replacement within each system, n_bootstrap
draws, takes the 95% percentile CI of the mean difference. E4 uses its full
5-seed pool (42/123/7/1/99); D/E remain 3-seed (42/123/7) — seed-count
mismatch stated explicitly in the output, not papered over.

No reported metric is hardcoded (CLAUDE.md metric-integrity rule): every
per-seed value is read live from the registered pipeline_eval_results.json
files.

Usage:
    .venv/bin/python3 experiments/rigor/run_15_e4_per_language_bootstrap.py
"""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # IdiomBERT/experiments

E4_SEEDS = [42, 123, 7, 1, 99]
DE_SEEDS = [42, 123, 7]
LANGS = ["English", "Spanish", "Hindi", "Telugu"]
N_BOOTSTRAP = 20000


def e4_path(seed):
    return ROOT / f"results/e4_bio_cls_joint_s{seed}/pipeline_eval_results.json"


def de_path(seed):
    suffix = "" if seed == 42 else f"_s{seed}"
    return ROOT / f"results/pipeline_eval{suffix}/pipeline_eval_results.json"


def per_lang_values(paths, key):
    """paths: list of json file paths, one per seed. Returns {lang: [val_per_seed]}."""
    out = {lang: [] for lang in LANGS}
    for p in paths:
        d = json.load(open(p))
        jf = d[key]["joint_f1"]
        for lang in LANGS:
            out[lang].append(jf[lang]["macro_f1"])
    return out


def boot_diff(a, b, rng, n=N_BOOTSTRAP):
    a, b = np.asarray(a), np.asarray(b)
    draws = np.empty(n)
    for i in range(n):
        draws[i] = (a[rng.integers(0, len(a), len(a))].mean()
                    - b[rng.integers(0, len(b), len(b))].mean())
    return draws


def main():
    rng = np.random.default_rng(42)

    e4_by_lang = per_lang_values([e4_path(s) for s in E4_SEEDS], "system_e_joint_end_to_end")
    d_by_lang = per_lang_values([de_path(s) for s in DE_SEEDS], "system_d_mbert_s1_joint_span")
    e_by_lang = per_lang_values([de_path(s) for s in DE_SEEDS], "system_e_joint_end_to_end")

    results = {}
    print(f"{'Lang':<10} {'E4(5s)':>8} {'D(3s)':>8} {'E(3s)':>8} "
          f"{'diff_vs_D':>10} {'95CI_D':>22} {'diff_vs_E':>10} {'95CI_E':>22}")
    for lang in LANGS:
        e4v = np.array(e4_by_lang[lang])
        dv = np.array(d_by_lang[lang])
        ev = np.array(e_by_lang[lang])

        diff_d = float(e4v.mean() - dv.mean())
        diff_e = float(e4v.mean() - ev.mean())
        ci_d = np.quantile(boot_diff(e4v, dv, rng), [0.025, 0.975])
        ci_e = np.quantile(boot_diff(e4v, ev, rng), [0.025, 0.975])
        sig_d = not (ci_d[0] < 0 < ci_d[1])
        sig_e = not (ci_e[0] < 0 < ci_e[1])

        print(f"{lang:<10} {e4v.mean():>8.4f} {dv.mean():>8.4f} {ev.mean():>8.4f} "
              f"{diff_d:>+10.4f} [{ci_d[0]:+.4f},{ci_d[1]:+.4f}] "
              f"{diff_e:>+10.4f} [{ci_e[0]:+.4f},{ci_e[1]:+.4f}]")

        results[lang] = {
            "e4_5seed_mean": round(float(e4v.mean()), 4),
            "d_3seed_mean": round(float(dv.mean()), 4),
            "e_3seed_mean": round(float(ev.mean()), 4),
            "diff_vs_d": round(diff_d, 4),
            "ci95_vs_d": [round(float(ci_d[0]), 4), round(float(ci_d[1]), 4)],
            "significant_vs_d": bool(sig_d),
            "diff_vs_e": round(diff_e, 4),
            "ci95_vs_e": [round(float(ci_e[0]), 4), round(float(ci_e[1]), 4)],
            "significant_vs_e": bool(sig_e),
        }

    out_path = Path(__file__).resolve().parent / "results" / "run_15_e4_per_language_bootstrap.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "method": "seed-level bootstrap, n=20000 draws, 95% percentile CI",
            "e4_seeds": E4_SEEDS, "d_e_seeds": DE_SEEDS,
            "note": "E4 is 5-seed, D/E remain 3-seed — seed-count mismatch, not apples-to-apples.",
            "per_language": results,
        }, f, ensure_ascii=False, indent=2)
    print(f"\nSummary JSON -> {out_path}")


if __name__ == "__main__":
    main()
