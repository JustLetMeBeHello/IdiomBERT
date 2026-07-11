"""
run_28_mbert_vs_xlmr_holm_bh.py

Head-to-head: fine-tuned mBERT (System E) vs fine-tuned XLM-R (System E,
xlmr_joint), both as 3-seed majority-vote ensembles, per language, paired
bootstrap + Holm-BH.

Why this is a separate script, not a run_14b invocation
---------------------------------------------------------
run_14b_seed_majority_holm_bh.py majority-votes ONE side (the "mbert" arg)
and treats the other ("gpt" arg) as a single flat file -- correct for GPT-4o/
Llama/Kimi, which are single deterministic (or effectively single) runs. Both
mBERT and XLM-R here have 3 real seeds each; feeding only one XLM-R seed
against mBERT's majority-vote ensemble would reintroduce exactly the
pseudo-replication asymmetry run_14b's own docstring warns about. This script
majority-votes BOTH sides before the paired bootstrap.

What this answers
------------------
The paper's own Limitations section (Encoder and script scope) states the
mBERT-vs-LLM finding's generalization to other encoders is untested. This is
the direct test: does XLM-R (SentencePiece) perform statistically differently
from mBERT (WordPiece) on the same joint classify+locate task -- not vs an
LLM, but head-to-head between the paper's own two fine-tuned encoders.

Usage
-----
    .venv/bin/python3 experiments/rigor/run_28_mbert_vs_xlmr_holm_bh.py
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import precision_recall_fscore_support

LABELS = [0, 1]
DEFAULT_LANGS = ["English", "Spanish", "Hindi", "Telugu", "Indonesian"]


def load_preds(path):
    preds = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        preds[r["sentence"]] = r
    return preds


def overlap_f1(ps, pe, gs, ge):
    if ps is None or pe is None or gs is None or ge is None:
        return 0.0
    pred, gold = set(range(ps, pe)), set(range(gs, ge))
    if not pred or not gold:
        return 0.0
    ov = len(pred & gold)
    if ov == 0:
        return 0.0
    p, r = ov / len(pred), ov / len(gold)
    return 2 * p * r / (p + r)


def joint_labels(rec, pred_key, overlap_threshold=0.0):
    gold_label = rec["idiomaticity"]
    pred_label = rec.get(pred_key)
    if gold_label == "literal":
        return 0, (0 if pred_label == "literal" else 1)
    if pred_label != "idiomatic":
        return 1, 0
    ov = overlap_f1(rec.get("pred_span_start"), rec.get("pred_span_end"),
                    rec["span_start"], rec["span_end"])
    return 1, (1 if ov > overlap_threshold else 0)


def macro_f1(gold, pred):
    _p, _r, f1, _s = precision_recall_fscore_support(
        gold, pred, average=None, labels=LABELS, zero_division=0)
    return float(np.mean(f1))


def majority_vote_arrays(seed_files, pred_key, lang):
    """Majority-vote joint-correct label (>=2/3 seeds) for one system, per language.
    Returns {sentence: (gold, majority_pred)} plus unanimous-agreement rate."""
    shared = [s for s in seed_files[0] if all(s in f for f in seed_files[1:])
              and seed_files[0][s]["language"] == lang]
    out, n_unanimous = {}, 0
    for s in shared:
        seed_results = [joint_labels(f[s], pred_key) for f in seed_files]
        golds = {gj for gj, _ in seed_results}
        assert len(golds) == 1, f"gold mismatch across seeds for sentence: {s!r}"
        gj = seed_results[0][0]
        seed_preds = [pj for _, pj in seed_results]
        majority = 1 if sum(seed_preds) >= 2 else 0
        if len(set(seed_preds)) == 1:
            n_unanimous += 1
        out[s] = (gj, majority)
    agreement = n_unanimous / len(shared) if shared else 0.0
    return out, agreement


def per_language_arrays(mbert_seeds, xlmr_seeds, mbert_key, xlmr_key, lang):
    mb, mb_agree = majority_vote_arrays(mbert_seeds, mbert_key, lang)
    xl, xl_agree = majority_vote_arrays(xlmr_seeds, xlmr_key, lang)
    shared = sorted(set(mb) & set(xl))
    gold, pm, px = [], [], []
    for s in shared:
        gm, pm_ = mb[s]
        gx, px_ = xl[s]
        assert gm == gx, f"gold mismatch between encoders for sentence: {s!r}"
        gold.append(gm)
        pm.append(pm_)
        px.append(px_)
    return np.array(gold), np.array(pm), np.array(px), mb_agree, xl_agree


def paired_bootstrap_p(gold, pm, px, n_boot=10000, seed=42):
    point = macro_f1(gold, pm) - macro_f1(gold, px)
    n = len(gold)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[b] = macro_f1(gold[idx], pm[idx]) - macro_f1(gold[idx], px[idx])
    lo = float(np.quantile(diffs, 0.025))
    hi = float(np.quantile(diffs, 0.975))
    p = 2.0 * min(float(np.mean(diffs <= 0)), float(np.mean(diffs >= 0)))
    return point, lo, hi, min(p, 1.0)


def holm(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, (m - rank) * pvals[i])
        running = max(running, val)
        adj[i] = running
    return adj


def benjamini_hochberg(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 1.0
    for rank in range(m - 1, -1, -1):
        i = order[rank]
        val = min(1.0, pvals[i] * m / (rank + 1))
        running = min(running, val)
        adj[i] = running
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mbert-preds", nargs=3, metavar=("S42", "S123", "S7"), required=True)
    ap.add_argument("--mbert-key", default="pred_idiomaticity")
    ap.add_argument("--xlmr-preds", nargs=3, metavar=("S42", "S123", "S7"), required=True)
    ap.add_argument("--xlmr-key", default="pred_idiomaticity")
    ap.add_argument("--langs", nargs="+", default=DEFAULT_LANGS)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--n-bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_path = Path(args.out) if args.out else (
        Path(__file__).resolve().parent / "results" / "run_28_mbert_vs_xlmr_holm_bh.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and not args.force:
        raise SystemExit(f"{out_path} exists — pass --force to overwrite (idempotency rule).")

    mbert_seeds = [load_preds(p) for p in args.mbert_preds]
    xlmr_seeds  = [load_preds(p) for p in args.xlmr_preds]

    rows = []
    for lang in args.langs:
        gold, pm, px, mb_agree, xl_agree = per_language_arrays(
            mbert_seeds, xlmr_seeds, args.mbert_key, args.xlmr_key, lang)
        if len(gold) == 0:
            print(f"[warn] {lang}: no shared examples — skipped.")
            continue
        point, lo, hi, p = paired_bootstrap_p(gold, pm, px, n_boot=args.n_bootstrap, seed=args.seed)
        rows.append({
            "lang": lang, "n": int(len(gold)),
            "mbert_majority_f1": round(macro_f1(gold, pm), 4),
            "xlmr_majority_f1": round(macro_f1(gold, px), 4),
            "mbert_seed_unanimous_rate": round(mb_agree, 4),
            "xlmr_seed_unanimous_rate": round(xl_agree, 4),
            "diff": round(point, 4), "ci": [round(lo, 4), round(hi, 4)],
            "p_raw": round(p, 5),
        })

    if not rows:
        raise SystemExit("No comparable languages found.")

    pvals = np.array([r["p_raw"] for r in rows])
    p_holm = holm(pvals)
    p_bh = benjamini_hochberg(pvals)
    for r, ph, pb in zip(rows, p_holm, p_bh):
        r["p_holm"] = round(float(ph), 5)
        r["p_bh"] = round(float(pb), 5)
        r["sig_raw"] = bool(r["p_raw"] < args.alpha)
        r["sig_holm"] = bool(ph < args.alpha)
        r["sig_bh"] = bool(pb < args.alpha)

    m = len(rows)
    print(f"\nmBERT vs XLM-R (both 3-seed majority vote), family of m={m} per-language tests")
    print(f"  α = {args.alpha}   n_bootstrap = {args.n_bootstrap}\n")
    hdr = (f"  {'lang':10}{'n':>5}{'mBERT':>8}{'XLM-R':>8}{'diff':>9}"
           f"{'95% CI':>20}{'p_raw':>9}{'p_holm':>9}{'p_BH':>9}  sig(raw/Holm/BH)")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for r in rows:
        ci = f"[{r['ci'][0]:+.3f},{r['ci'][1]:+.3f}]"
        flags = f"{'Y' if r['sig_raw'] else 'n'}/{'Y' if r['sig_holm'] else 'n'}/{'Y' if r['sig_bh'] else 'n'}"
        print(f"  {r['lang']:10}{r['n']:>5}{r['mbert_majority_f1']:>8.3f}{r['xlmr_majority_f1']:>8.3f}"
              f"{r['diff']:>+9.3f}{ci:>20}{r['p_raw']:>9.4f}{r['p_holm']:>9.4f}"
              f"{r['p_bh']:>9.4f}      {flags}")

    n_holm = sum(r["sig_holm"] for r in rows)
    survivors_holm = [r["lang"] for r in rows if r["sig_holm"]]
    print(f"\n  Significant after Holm (FWER<{args.alpha}): {n_holm}/{m}  {survivors_holm}")

    if n_holm == 0:
        verdict = ("No per-language mBERT-vs-XLM-R difference survives Holm-Bonferroni "
                    "correction -- the two encoders are statistically indistinguishable "
                    "on this task at the tested sample sizes (equivalence not formally "
                    "tested here; see TOST if a positive equivalence claim is needed).")
    else:
        winner_dir = ", ".join(f"{r['lang']} ({'mBERT' if r['diff']>0 else 'XLM-R'} higher)"
                                for r in rows if r["sig_holm"])
        verdict = (f"{n_holm}/{m} languages show a significant mBERT-vs-XLM-R difference "
                    f"after Holm-Bonferroni: {winner_dir}.")
    print(f"\n  Paper wording:\n  {verdict}")

    summary = {
        "fix": "run_28_mbert_vs_xlmr", "alpha": args.alpha,
        "n_bootstrap": args.n_bootstrap, "family_size": m,
        "mbert_preds": args.mbert_preds, "xlmr_preds": args.xlmr_preds,
        "rows": rows, "n_sig_holm": n_holm,
        "verdict": verdict,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\nSummary JSON -> {out_path}")


if __name__ == "__main__":
    main()
