"""
run_20_qa_vs_e3g_bootstrap.py

Per-language + overall seed-level bootstrap diff, System A (QA) vs E3 and
System A vs System G, span exact match. §6.2 currently asserts "QA beats
both G and E3 by a real margin" from a single point estimate with no CI —
this script gives that claim (or its correction) a real bootstrap test.

Also fixes a copy-paste bug caught while sourcing data for this script:
key_numbers.md's "E3 vs G decode-granularity ladder" table listed System A's
Overall exact match as 0.7060 — that is actually the ENGLISH value, reused
by mistake. The true 3-seed overall is 0.6568 (see the Overall row computed
below).

Method: seed-level bootstrap (n=20000, 95% percentile CI), same method as
run_15 and run_19. All three systems are 3-seed (42/123/7) — apples-to-apples.

Metric: System A uses span_standalone.exact (span-only accuracy, ignores the
classification stage — matches the field already used for A's per-language
numbers in key_numbers.md's E3-vs-G table, verified by reproducing English's
0.7060 from this field before writing this script). E3/G use span_all.exact
(same field run_19 used).

No reported metric is hardcoded (CLAUDE.md metric-integrity rule): every
per-seed value is read live from the registered pipeline_eval_results.json
files.

Usage:
    .venv/bin/python3 experiments/rigor/run_20_qa_vs_e3g_bootstrap.py
"""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # IdiomBERT/experiments

SEEDS = [42, 123, 7]
LANGS = ["English", "Spanish", "Hindi", "Telugu", "Overall"]
N_BOOTSTRAP = 20000


def e3_path(seed):
    return ROOT / f"results/e3_word_tagger_s{seed}/pipeline_eval_results.json"


def g_path(seed):
    suffix = "" if seed == 42 else f"_s{seed}"
    return ROOT / f"results/pipeline_eval{suffix}/pipeline_eval_results.json"


def e3_values():
    out = {lang: [] for lang in LANGS}
    for s in SEEDS:
        d = json.load(open(e3_path(s)))
        exact = d["system_g_bio_tagger"]["span_all"]["exact"]
        for lang in LANGS:
            out[lang].append(exact[lang])
    return out


def g_values():
    out = {lang: [] for lang in LANGS}
    for s in SEEDS:
        d = json.load(open(g_path(s)))
        exact = d["system_g_bio_tagger"]["span_all"]["exact"]
        for lang in LANGS:
            out[lang].append(exact[lang])
    return out


def a_values():
    out = {lang: [] for lang in LANGS}
    for s in SEEDS:
        d = json.load(open(g_path(s)))
        exact = d["system_a_mbert_pipeline"]["span_standalone"]["exact"]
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

    a_by_lang = a_values()
    e3_by_lang = e3_values()
    g_by_lang = g_values()

    results = {}
    print(f"{'Lang':<10} {'A(3s)':>8} {'E3(3s)':>8} {'G(3s)':>8} "
          f"{'diff_A-E3':>10} {'95CI':>22} {'diff_A-G':>10} {'95CI':>22}")
    for lang in LANGS:
        av = np.array(a_by_lang[lang])
        e3v = np.array(e3_by_lang[lang])
        gv = np.array(g_by_lang[lang])

        diff_e3 = float(av.mean() - e3v.mean())
        diff_g = float(av.mean() - gv.mean())
        ci_e3 = np.quantile(boot_diff(av, e3v, rng), [0.025, 0.975])
        ci_g = np.quantile(boot_diff(av, gv, rng), [0.025, 0.975])
        sig_e3 = not (ci_e3[0] < 0 < ci_e3[1])
        sig_g = not (ci_g[0] < 0 < ci_g[1])

        print(f"{lang:<10} {av.mean():>8.4f} {e3v.mean():>8.4f} {gv.mean():>8.4f} "
              f"{diff_e3:>+10.4f} [{ci_e3[0]:+.4f},{ci_e3[1]:+.4f}] "
              f"{diff_g:>+10.4f} [{ci_g[0]:+.4f},{ci_g[1]:+.4f}]")

        results[lang] = {
            "a_3seed_mean": round(float(av.mean()), 4),
            "e3_3seed_mean": round(float(e3v.mean()), 4),
            "g_3seed_mean": round(float(gv.mean()), 4),
            "diff_a_minus_e3": round(diff_e3, 4),
            "ci95_vs_e3": [round(float(ci_e3[0]), 4), round(float(ci_e3[1]), 4)],
            "significant_vs_e3": bool(sig_e3),
            "diff_a_minus_g": round(diff_g, 4),
            "ci95_vs_g": [round(float(ci_g[0]), 4), round(float(ci_g[1]), 4)],
            "significant_vs_g": bool(sig_g),
        }

    out_path = Path(__file__).resolve().parent / "results" / "run_20_qa_vs_e3g_bootstrap.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "method": "seed-level bootstrap, n=20000 draws, 95% percentile CI",
            "metric": "System A: span_standalone.exact; E3/G: span_all.exact",
            "seeds": SEEDS,
            "note": "Corrects key_numbers.md bug: System A Overall exact was listed as 0.7060 (=English value, copy-paste error); true 3-seed overall is 0.6568.",
            "per_language": results,
        }, f, ensure_ascii=False, indent=2)
    print(f"\nSummary JSON -> {out_path}")


if __name__ == "__main__":
    main()
