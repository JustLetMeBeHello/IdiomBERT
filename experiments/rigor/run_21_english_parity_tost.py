"""
run_21_english_parity_tost.py

TOST for the §6.4 "LLMs achieve parity on English (+0.008)" claim — previously
a bare point diff with no test (flagged in council review). Uses System E
specifically (the same headline single-pass system used as the Indonesian
statistical anchor elsewhere in this paper), not an unspecified "best mBERT
system per language" pick, so this is a cleaner and more defensible number
than the +0.008 in memory (which came from a different, per-language-best
selection and is not reproduced here).

GPT-4o (System B, zero-shot) has no seed variance — one deterministic run,
reused identically across all three registered mBERT seed dirs. So this is a
one-sample bootstrap: resample System E's 3 seeds with replacement, diff
against the fixed GPT anchor, take the 90% percentile CI (matches the ±0.02
margin convention used everywhere else in this paper).

No reported metric is hardcoded (CLAUDE.md metric-integrity rule): every
per-seed value is read live from the registered pipeline_eval_results.json
files.

Usage:
    .venv/bin/python3 experiments/rigor/run_21_english_parity_tost.py
"""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # IdiomBERT/experiments

SEEDS = [42, 123, 7]
MARGIN = 0.02
N_BOOTSTRAP = 20000


def pipeline_path(seed):
    suffix = "" if seed == 42 else f"_s{seed}"
    return ROOT / f"results/pipeline_eval{suffix}/pipeline_eval_results.json"


def main():
    rng = np.random.default_rng(42)

    e_vals = []
    gpt_vals = []
    for s in SEEDS:
        d = json.load(open(pipeline_path(s)))
        e_vals.append(d["system_e_joint_end_to_end"]["joint_f1"]["English"]["macro_f1"])
        gpt_vals.append(d["system_b_gpt_pipeline"]["joint_f1"]["English"]["macro_f1"])

    e_vals = np.array(e_vals)
    gpt_fixed = gpt_vals[0]  # GPT has no seed variance; identical across all 3 dirs
    assert all(abs(g - gpt_fixed) < 1e-9 for g in gpt_vals), "GPT English value unexpectedly varies by seed dir"

    draws = np.empty(N_BOOTSTRAP)
    for i in range(N_BOOTSTRAP):
        draws[i] = e_vals[rng.integers(0, 3, 3)].mean() - gpt_fixed

    ci = np.quantile(draws, [0.05, 0.95])
    diff = float(e_vals.mean() - gpt_fixed)
    equivalent = bool(ci[0] > -MARGIN and ci[1] < MARGIN)
    significant = not (ci[0] < 0 < ci[1])

    print(f"System E English (3-seed): {e_vals.tolist()}, mean={e_vals.mean():.4f}")
    print(f"GPT-4o English (fixed):    {gpt_fixed:.4f}")
    print(f"diff = {diff:+.4f}, 90% CI [{ci[0]:+.4f}, {ci[1]:+.4f}], margin=±{MARGIN}")
    print(f"TOST equivalent: {equivalent}   significantly different from 0: {significant}")

    out_path = Path(__file__).resolve().parent / "results" / "run_21_english_parity_tost.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "method": "one-sample seed-level bootstrap (GPT has no seed variance), n=20000 draws, 90% CI",
            "system_e_seeds": SEEDS,
            "system_e_values": e_vals.tolist(),
            "gpt_value_fixed": gpt_fixed,
            "diff": round(diff, 4),
            "ci90": [round(float(ci[0]), 4), round(float(ci[1]), 4)],
            "margin": MARGIN,
            "tost_equivalent": equivalent,
            "significant": significant,
        }, f, ensure_ascii=False, indent=2)
    print(f"\nSummary JSON -> {out_path}")


if __name__ == "__main__":
    main()
