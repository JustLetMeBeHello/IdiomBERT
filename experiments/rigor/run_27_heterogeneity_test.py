#!/usr/bin/env python3
"""Cochran's Q / I^2 heterogeneity test on the N2 pooled effect sizes.

Council question (2026-07-07, /council on IdiomBERT headline framing): the
"effect is homogeneous ~+0.075 to +0.119 across HI/TE/ID/FR/DE" claim in
key_numbers.md / main_v8.tex is currently an eyeball read of five point
estimates, not a tested claim. This is pure recompute on the already-canonical
CIs in run_25_pooled_holm_bh.json (fixed-effect inverse-variance meta-analysis)
— no new experiments, no new data.

Scope: the 5 non-tied cells only (Indonesian, French, German, Hindi, Telugu).
Spanish is excluded (HP-sweep-confounded, opposite sign). English is excluded
(TOST-equivalent to zero, a different claim than "homogeneous positive gap").

Usage:
    python experiments/rigor/run_27_heterogeneity_test.py
"""
import json
import math
import os

from scipy import stats

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(REPO, "experiments", "rigor", "results", "run_25_pooled_holm_bh.json")
OUT = os.path.join(REPO, "experiments", "rigor", "results", "run_27_heterogeneity_test.json")

NON_TIED = {"Indonesian", "French", "German", "Hindi", "Telugu"}


def main():
    data = json.load(open(SRC))
    rows = [r for r in data["rows"] if r["lang"] in NON_TIED]
    assert len(rows) == 5, f"expected 5 non-tied cells, got {len(rows)}"

    for r in rows:
        lo, hi = r["ci"]
        r["se"] = (hi - lo) / (2 * 1.96)
        r["w"] = 1.0 / (r["se"] ** 2)

    sum_w = sum(r["w"] for r in rows)
    pooled = sum(r["w"] * r["diff"] for r in rows) / sum_w
    pooled_se = math.sqrt(1.0 / sum_w)
    pooled_ci = (pooled - 1.96 * pooled_se, pooled + 1.96 * pooled_se)
    pooled_z = pooled / pooled_se
    pooled_p = 2 * (1 - stats.norm.cdf(abs(pooled_z)))

    q = sum(r["w"] * (r["diff"] - pooled) ** 2 for r in rows)
    df = len(rows) - 1
    q_p = 1 - stats.chi2.cdf(q, df)
    i2 = max(0.0, (q - df) / q * 100) if q > 0 else 0.0

    result = {
        "cells": [{"lang": r["lang"], "n": r["n"], "diff": r["diff"], "ci": r["ci"],
                    "se": round(r["se"], 5)} for r in rows],
        "cochrans_q": round(q, 4),
        "df": df,
        "q_p_value": round(q_p, 4),
        "i_squared_pct": round(i2, 2),
        "pooled_fixed_effect_diff": round(pooled, 4),
        "pooled_95ci": [round(pooled_ci[0], 4), round(pooled_ci[1], 4)],
        "pooled_z": round(pooled_z, 4),
        "pooled_p": pooled_p,
        "interpretation": (
            "Q p>0.05 and I^2 low => fail to reject homogeneity, i.e. the 5 point "
            "estimates are statistically consistent with one shared effect (supports "
            "the 'homogeneous effect, power-limited significance' framing). "
            "Q p<0.05 or I^2 high => reject homogeneity, i.e. the 'homogeneous' claim "
            "does not hold and per-cell heterogeneity is real, not just eyeballed."
        ),
    }

    print(f"Cochran's Q = {result['cochrans_q']} (df={df}), p = {result['q_p_value']}")
    print(f"I^2 = {result['i_squared_pct']}%")
    print(f"Fixed-effect pooled diff = {result['pooled_fixed_effect_diff']} "
          f"95% CI {result['pooled_95ci']}, z={result['pooled_z']}, p={result['pooled_p']:.2e}")
    verdict = "HOMOGENEOUS (fail to reject)" if q_p > 0.05 else "HETEROGENEOUS (reject)"
    print(f"\nVerdict: {verdict}")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(result, open(OUT, "w"), indent=2)
    print(f"\nWritten: {os.path.relpath(OUT, REPO)}")


if __name__ == "__main__":
    main()
