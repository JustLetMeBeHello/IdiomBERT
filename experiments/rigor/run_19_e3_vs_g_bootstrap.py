"""
run_19_e3_vs_g_bootstrap.py

Per-language seed-level bootstrap diff (E3 vs System G) for span exact match,
all 4 in-distribution languages (EN/ES/HI/TE). §6.2 currently reports these
per-language diffs qualitatively ("within std", "within noise") with no CI —
this script gives them a real bootstrap CI, same method as
run_15_e4_per_language_bootstrap.py.

Method: seed-level bootstrap (not per-example — no cross-system per-example
pairing infra exists, same justification used throughout this project).
Resamples seeds with replacement within each system, n_bootstrap draws, takes
the 95% percentile CI of the mean difference. Both E3 and System G are 3-seed
(42/123/7) here — apples-to-apples, unlike the E4 (5-seed) vs D/E (3-seed)
comparison in run_15.

Metric: span_all.exact (matches key_numbers.md 2026-06-30 "E3 vs G
decode-granularity ladder" entry — verified the per-seed values in that field
average to the stated 3-seed means before writing this script).

No reported metric is hardcoded (CLAUDE.md metric-integrity rule): every
per-seed value is read live from the registered pipeline_eval_results.json
files.

Usage:
    .venv/bin/python3 experiments/rigor/run_19_e3_vs_g_bootstrap.py
"""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # IdiomBERT/experiments

SEEDS = [42, 123, 7]
LANGS = ["English", "Spanish", "Hindi", "Telugu"]
N_BOOTSTRAP = 20000


def e3_path(seed):
    return ROOT / f"results/e3_word_tagger_s{seed}/pipeline_eval_results.json"


def g_path(seed):
    suffix = "" if seed == 42 else f"_s{seed}"
    return ROOT / f"results/pipeline_eval{suffix}/pipeline_eval_results.json"


def per_lang_values(paths):
    """paths: list of json file paths, one per seed. Returns {lang: [val_per_seed]}."""
    out = {lang: [] for lang in LANGS}
    for p in paths:
        d = json.load(open(p))
        exact = d["system_g_bio_tagger"]["span_all"]["exact"]
        for lang in LANGS:
            out[lang].append(exact[lang])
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

    e3_by_lang = per_lang_values([e3_path(s) for s in SEEDS])
    g_by_lang = per_lang_values([g_path(s) for s in SEEDS])

    results = {}
    print(f"{'Lang':<10} {'E3(3s)':>8} {'G(3s)':>8} {'diff(E3-G)':>11} {'95CI':>22} {'sig':>5}")
    for lang in LANGS:
        e3v = np.array(e3_by_lang[lang])
        gv = np.array(g_by_lang[lang])

        diff = float(e3v.mean() - gv.mean())
        ci = np.quantile(boot_diff(e3v, gv, rng), [0.025, 0.975])
        sig = not (ci[0] < 0 < ci[1])

        print(f"{lang:<10} {e3v.mean():>8.4f} {gv.mean():>8.4f} {diff:>+11.4f} "
              f"[{ci[0]:+.4f},{ci[1]:+.4f}] {str(sig):>5}")

        results[lang] = {
            "e3_3seed_mean": round(float(e3v.mean()), 4),
            "g_3seed_mean": round(float(gv.mean()), 4),
            "diff_e3_minus_g": round(diff, 4),
            "ci95": [round(float(ci[0]), 4), round(float(ci[1]), 4)],
            "significant": bool(sig),
        }

    out_path = Path(__file__).resolve().parent / "results" / "run_19_e3_vs_g_bootstrap.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "method": "seed-level bootstrap, n=20000 draws, 95% percentile CI",
            "metric": "span_all.exact",
            "seeds": SEEDS,
            "per_language": results,
        }, f, ensure_ascii=False, indent=2)
    print(f"\nSummary JSON -> {out_path}")


if __name__ == "__main__":
    main()
