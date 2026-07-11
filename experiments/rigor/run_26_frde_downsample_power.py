#!/usr/bin/env python3
"""
run_26_frde_downsample_power.py — does the FR/DE mBERT>GPT gap survive at small n?

WHY
---
Table 4 / run_25: the significant/non-significant split tracks test-set size, not
linguistics — the sig cells (ID n=325, FR/DE n=800) are big, the n.s. cells
(HI/TE n=62) are tiny, and Hindi's point estimate (+0.1009) actually EXCEEDS
German's (+0.0916) yet only German clears correction. §10 admits held-out status
is tangled with n and (wrongly) with cross-family status. This script tests the n
axis directly: subsample French/German down to HI/TE-scale n and ask whether the
gap stays detectable.

  - Gap DIES at n=62  -> the split is a power artifact. HI/TE's non-significance
    is then plausibly also just n, not a real absence of the mBERT lead. This is
    the honest reframe of C2: one consistent ~+0.1 gap, significant where powered.
  - Gap SURVIVES at n=62 -> the held-out effect is strong and genuinely absent in
    HI/TE. Different story, also clean.

It also separates family distance from held-out status for free: French (Romance,
same family as trained Spanish) and German (Germanic, same family as trained
English) are SAME-FAMILY held-out; Indonesian (Austronesian) is the only real
cross-family cell. If same-family FR/DE behave like cross-family ID, family
distance is not the driver — only held-out-ness + n are. (See the §10 rewrite.)

NO new model runs / no API / no GPU. Pure re-scoring of committed predictions:
outer loop subsamples the 800-example test set without replacement; inner loop is
the same paired bootstrap as run_24, so the significance rule is identical to the
headline. Reuses run_24's data loaders and per-instance joint-correct definition.

DATA / the s42 caveat
---------------------
The headline N2 is a 3-seed majority (s42, s123, s7). The s42 FR/DE prediction
file was assembled into /tmp/n2_combined/ and is not committed, so exact-headline
reproduction needs it restored. Default here is the committed full-training model
(en_es_hi_te), a single-seed but fully reproducible mBERT source whose point
estimate is close to the headline. Pass --mbert-preds with the three real seed
files to reproduce N2 exactly (majority vote kicks in automatically at k>=3).

USAGE
-----
    .venv/bin/python3 experiments/rigor/run_26_frde_downsample_power.py           # smoke (fast)
    .venv/bin/python3 experiments/rigor/run_26_frde_downsample_power.py --full     # paper-grade B
    # exact-headline (once s42 restored):
    .venv/bin/python3 experiments/rigor/run_26_frde_downsample_power.py --full \
        --mbert-preds <s42.jsonl> <s123.jsonl> <s7.jsonl> \
        --gpt-preds   models/gpt_single_stage_fr_de/test_predictions.jsonl
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

# Reuse the EXACT per-instance joint-correct definition + span normalization from
# the headline stress test, so this power curve is directly comparable to N2.
import importlib.util

_R24 = Path(__file__).with_name("run_24_frde_provenance_rescore.py")
_spec = importlib.util.spec_from_file_location("run_24", _R24)
run_24 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_24)
load_preds = run_24.load_preds
joint_labels = run_24.joint_labels

REPO = Path(__file__).resolve().parents[2]
DEFAULT_MBERT = [str(REPO / "models/en_es_hi_te/joint_mbert/test_predictions_shared_frde.jsonl")]
DEFAULT_GPT = str(REPO / "models/gpt_single_stage_fr_de/test_predictions.jsonl")
N_GRID = [62, 125, 250, 500, 800]  # 62 = HI/TE scale; 800 = full FR/DE
ALPHA = 0.05


def build_arrays(mbert_seeds, gpt, lang, mbert_key, gpt_key):
    """gold / pred_mbert(majority) / pred_gpt per-instance joint-correct arrays,
    for one language. Majority = >half the seeds correct (single seed = itself).
    Mirrors run_24.per_language_arrays but with a seed-count-agnostic majority."""
    k = len(mbert_seeds)
    need = k // 2 + 1  # strict majority; k=1 -> 1, k=3 -> 2
    shared = [s for s in mbert_seeds[0]
              if all(s in m for m in mbert_seeds[1:]) and s in gpt
              and mbert_seeds[0][s]["language"] == lang]
    gold, pm, pg = [], [], []
    for s in shared:
        seed_res = [joint_labels(m[s], mbert_key, s, False, "joint", 0.0) for m in mbert_seeds]
        gj = seed_res[0][0]
        maj = 1 if sum(pj for _, pj in seed_res) >= need else 0
        _g, pj_g = joint_labels(gpt[s], gpt_key, s, False, "joint", 0.0)
        gold.append(gj); pm.append(maj); pg.append(pj_g)
    return np.array(gold), np.array(pm), np.array(pg)


def macro_f1_batch(gold, pred):
    """Vectorized binary macro-F1 over a (B, n) batch of gold/pred rows.
    Matches sklearn's average of per-class F1 with zero_division=0."""
    g1, p1 = (gold == 1), (pred == 1)
    g0, p0 = ~g1, ~p1
    tp1 = (g1 & p1).sum(1); fp1 = (g0 & p1).sum(1); fn1 = (g1 & p0).sum(1)
    tp0 = (g0 & p0).sum(1); fp0 = (g1 & p0).sum(1); fn0 = (g0 & p1).sum(1)
    d1 = 2 * tp1 + fp1 + fn1
    d0 = 2 * tp0 + fp0 + fn0
    f1_1 = np.where(d1 > 0, 2 * tp1 / np.where(d1 > 0, d1, 1), 0.0)
    f1_0 = np.where(d0 > 0, 2 * tp0 / np.where(d0 > 0, d0, 1), 0.0)
    return (f1_0 + f1_1) / 2.0


def paired_sig(gold, pm, pg, n_inner, rng):
    """One paired bootstrap on a subsample -> (point diff, two-sided raw p).
    Same statistic/rule as run_24.paired_bootstrap_p, vectorized."""
    n = len(gold)
    idx = rng.integers(0, n, size=(n_inner, n))
    gm = gold[idx]
    dm = macro_f1_batch(gm, pm[idx]) - macro_f1_batch(gm, pg[idx])
    p = 2.0 * min(float(np.mean(dm <= 0)), float(np.mean(dm >= 0)))
    return float(macro_f1_batch(gold[None], pm[None])[0]
                 - macro_f1_batch(gold[None], pg[None])[0]), min(p, 1.0)


def power_curve(gold, pm, pg, n_outer, n_inner, seed=42):
    """For each n in N_GRID: subsample without replacement n_outer times, run the
    inner paired bootstrap on each draw, report P(individually significant) and
    the mean effect. n=full uses the single real sample (power at that n is 1 draw
    of the true set -> report its own p)."""
    rng = np.random.default_rng(seed)
    N = len(gold)
    out = []
    for n in N_GRID:
        if n >= N:
            diff, p = paired_sig(gold, pm, pg, n_inner, rng)
            out.append({"n": N, "sig_rate": float(p < ALPHA), "mean_diff": round(diff, 4),
                        "note": "full set (single sample)"})
            continue
        sig, diffs = 0, []
        for _ in range(n_outer):
            sub = rng.choice(N, size=n, replace=False)
            diff, p = paired_sig(gold[sub], pm[sub], pg[sub], n_inner, rng)
            diffs.append(diff)
            sig += (p < ALPHA)
        out.append({"n": n, "sig_rate": round(sig / n_outer, 3),
                    "mean_diff": round(float(np.mean(diffs)), 4),
                    "note": f"{n_outer} subsamples"})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mbert-preds", nargs="+", default=DEFAULT_MBERT)
    ap.add_argument("--gpt-preds", default=DEFAULT_GPT)
    ap.add_argument("--mbert-key", default="pred_idiomaticity")
    ap.add_argument("--gpt-key", default="pred_label")
    ap.add_argument("--langs", nargs="+", default=["French", "German"])
    ap.add_argument("--n-outer", type=int, default=300)
    ap.add_argument("--n-inner", type=int, default=2000)
    ap.add_argument("--full", action="store_true", help="paper-grade B (n_outer=1000, n_inner=10000)")
    ap.add_argument("--smoke", action="store_true", help="tiny B for a quick sanity run")
    ap.add_argument("--out", default=str(REPO / "experiments/rigor/results/run_26_frde_downsample_power.json"))
    args = ap.parse_args()

    if args.full:
        args.n_outer, args.n_inner = 1000, 10000
    if args.smoke:
        args.n_outer, args.n_inner = 40, 500

    mbert_seeds = [load_preds(p) for p in args.mbert_preds]
    gpt = load_preds(args.gpt_preds)
    k = len(mbert_seeds)
    tag = f"{k}-seed majority" if k >= 3 else f"single-seed ({os.path.basename(args.mbert_preds[0])})"
    print(f"mBERT source: {tag}  |  GPT: {os.path.basename(args.gpt_preds)}")
    print(f"B_outer={args.n_outer}  B_inner={args.n_inner}  grid={N_GRID}\n")

    results = {}
    for lang in args.langs:
        gold, pm, pg = build_arrays(mbert_seeds, gpt, lang, args.mbert_key, args.gpt_key)
        curve = power_curve(gold, pm, pg, args.n_outer, args.n_inner)
        results[lang] = {"N": int(len(gold)), "curve": curve}
        print(f"=== {lang}  (N={len(gold)}) ===")
        print(f"  {'n':>5}{'mean diff':>12}{'P(sig)':>10}   note")
        for r in curve:
            print(f"  {r['n']:>5}{r['mean_diff']:>+12.4f}{r['sig_rate']:>10.3f}   {r['note']}")
        print()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"alpha": ALPHA, "n_grid": N_GRID, "mbert": args.mbert_preds,
                   "gpt": args.gpt_preds, "n_outer": args.n_outer,
                   "n_inner": args.n_inner, "results": results}, f, indent=2)
    print(f"JSON -> {args.out}")

    # --- self-check: at full n the FR/DE gap must reproduce (positive, sizeable) ---
    for lang, r in results.items():
        full = [c for c in r["curve"] if c["note"].startswith("full")][0]
        assert full["mean_diff"] > 0.03, \
            f"{lang}: full-n gap {full['mean_diff']} too small — check pred files / keys"
    print("self-check OK: full-n FR/DE gap reproduces (>0.03).")


if __name__ == "__main__":
    main()
