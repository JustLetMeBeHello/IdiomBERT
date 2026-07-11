"""
run_22_e_vs_e4_per_example_bootstrap.py

Per-example PAIRED bootstrap of the single-pass QA(E) vs BIO(E4) Joint-F1 gap,
per language — the authoritative method the project uses elsewhere (xlmr_2x2 Cell 9),
replacing the low-power seed-level bootstrap (run_15) that the council flagged as the
"same infra gap that let the Telugu pattern fool us."

Metric: replicates canonical compute_joint_f1 (Full_evaluation.py) EXACTLY —
per-example binary joint-correct label, then per-language macro-F1 via
precision_recall_fscore_support over labels {0,1}. Uses the precomputed
span_overlap_f1 field already in each prediction row.

Joint-correct rule (from compute_joint_f1, threshold 0.0):
  gold literal   -> gold_joint=0; pred_joint = 0 if pred==literal else 1
  gold idiomatic -> gold_joint=1; pred_joint = 1 if pred==idiomatic AND overlap>0 else 0

Seeds: E (joint_mbert) is local for seeds 123 and 7 only (s42 lives on Drive);
E4 (bio_cls_joint_mbert) is local for 42/123/7. We pool the MATCHED intersection
{123, 7} and resample examples within language (paired: identical resample indices
for E and E4). Report 95% CI on diff (E - E4) and TOST vs +-0.02.
"""
import json
import numpy as np
from pathlib import Path
from sklearn.metrics import precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[2]  # .../IdiomBERT/experiments
SEEDS = [42, 123, 7]                          # full 3-seed, all local (s42 E = en_es_hi_te/joint_mbert)
N_BOOT = 20000
TOST_MARGIN = 0.02
RNG = np.random.default_rng(0)

# System E (single-pass joint QA mBERT). Seed 42 lives under the en_es_hi_te dir
# (verified byte-compatible layout: n=957, same langs incl Indonesian n=325).
E_PATHS  = {42:  ROOT / "models/en_es_hi_te/joint_mbert/test_predictions.jsonl",
            123: ROOT / "models/main_s123/joint_mbert/test_predictions.jsonl",
            7:   ROOT / "models/main_s7/joint_mbert/test_predictions.jsonl"}
# System E4 (single-pass joint BIO mBERT).
E4_PATHS = {s: ROOT / f"models/bio_cls_joint_mbert_s{s}/test_predictions.jsonl" for s in SEEDS}


def joint_label(row):
    """Return (gold_joint, pred_joint) per canonical compute_joint_f1 (threshold 0.0)."""
    gold = row["idiomaticity"]
    pred = row.get("pred_idiomaticity")
    if gold == "literal":
        return 0, (0 if pred == "literal" else 1)
    # gold idiomatic
    if pred != "idiomatic":
        return 1, 0
    ov = row.get("span_overlap_f1")
    ov = float(ov) if ov not in (None, "", "None") else 0.0
    return 1, (1 if ov > 0.0 else 0)


def load(path):
    """sentence -> (lang, gold_joint, pred_joint) for one seed's predictions."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            g, p = joint_label(r)
            out[r["sentence"]] = (r["language"], g, p)
    return out


def build_pairs():
    """POOLED: per language, arrays over matched (seed, sentence) units (3x the sentences).
    NOTE: pseudo-replication — same sentences repeated per seed; CI is anti-conservative."""
    per_lang = {}
    for s in SEEDS:
        e, e4 = load(E_PATHS[s]), load(E4_PATHS[s])
        shared = set(e) & set(e4)
        for sent in shared:
            lang, g_e, pe = e[sent]
            _,   g_e4, pe4 = e4[sent]
            if g_e != g_e4:
                continue
            per_lang.setdefault(lang, {"g": [], "e": [], "e4": []})
            per_lang[lang]["g"].append(g_e)
            per_lang[lang]["e"].append(pe)
            per_lang[lang]["e4"].append(pe4)
    return {l: {k: np.array(v) for k, v in d.items()} for l, d in per_lang.items()}


def build_pairs_ensemble():
    """ENSEMBLE (correct seed-combination, matches N2): per UNIQUE sentence, joint-correct
    = majority vote across seeds (>=2 of 3). Bootstrap unit = unique sentence (n=325 ID),
    no pseudo-replication. gold is seed-invariant."""
    # sentence -> lang, gold, list-of-pred_E, list-of-pred_E4
    acc = {}
    for s in SEEDS:
        e, e4 = load(E_PATHS[s]), load(E4_PATHS[s])
        for sent in set(e) & set(e4):
            lang, g_e, pe = e[sent]
            _,   g_e4, pe4 = e4[sent]
            if g_e != g_e4:
                continue
            d = acc.setdefault(sent, {"lang": lang, "g": g_e, "e": [], "e4": []})
            d["e"].append(pe)
            d["e4"].append(pe4)
    per_lang = {}
    for sent, d in acc.items():
        if len(d["e"]) < len(SEEDS):        # require all seeds present for a fair majority
            continue
        thr = len(SEEDS) // 2 + 1           # strict majority (2 of 3)
        maj_e  = int(sum(d["e"])  >= thr)
        maj_e4 = int(sum(d["e4"]) >= thr)
        pl = per_lang.setdefault(d["lang"], {"g": [], "e": [], "e4": []})
        pl["g"].append(d["g"]); pl["e"].append(maj_e); pl["e4"].append(maj_e4)
    return {l: {k: np.array(v) for k, v in dd.items()} for l, dd in per_lang.items()}


def macro_f1(gold, pred):
    _, _, f1, _ = precision_recall_fscore_support(
        gold, pred, average=None, labels=[0, 1], zero_division=0)
    return float(np.mean(f1))


def paired_bootstrap(g, e, e4):
    n = len(g)
    point = macro_f1(g, e) - macro_f1(g, e4)
    diffs = np.empty(N_BOOT)
    for b in range(N_BOOT):
        idx = RNG.integers(0, n, n)
        diffs[b] = macro_f1(g[idx], e[idx]) - macro_f1(g[idx], e4[idx])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    lo90, hi90 = np.percentile(diffs, [5, 95])
    sig = (lo > 0) or (hi < 0)                       # 95% CI excludes 0
    equiv = (lo90 > -TOST_MARGIN) and (hi90 < TOST_MARGIN)  # TOST within +-0.02
    return dict(n=n, point=round(point, 4),
                ci95=[round(lo, 4), round(hi, 4)],
                ci90=[round(lo90, 4), round(hi90, 4)],
                sig_diff=bool(sig), tost_equivalent=bool(equiv))


def report(data, label):
    print(f"\n===== {label} =====  diff = E(QA) - E4(BIO), macro-F1 joint")
    res = {}
    for lang in ["Spanish", "Indonesian", "English", "Hindi", "Telugu"]:
        if lang not in data:
            continue
        d = data[lang]
        r = paired_bootstrap(d["g"], d["e"], d["e4"])
        res[lang] = r
        tag = "QA>BIO" if r["point"] > 0 else "BIO>QA"
        verdict = "SIG" if r["sig_diff"] else ("EQUIV" if r["tost_equivalent"] else "n.s.")
        print(f"{lang:11s} n={r['n']:4d}  diff={r['point']:+.4f}  95%CI{r['ci95']}  [{tag}]  {verdict}")
    return res


if __name__ == "__main__":
    print(f"Seeds: {SEEDS}  | N_boot={N_BOOT}")
    pooled   = report(build_pairs(),          "POOLED (3x sentences; pseudo-replicated, anti-conservative)")
    ensemble = report(build_pairs_ensemble(), "ENSEMBLE (majority-vote per unique sentence; correct, matches N2)")
    out = ROOT / "experiments/rigor/results/run_22_e_vs_e4_per_example_bootstrap.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"seeds": SEEDS, "n_boot": N_BOOT, "tost_margin": TOST_MARGIN,
               "pooled": pooled, "ensemble": ensemble}, open(out, "w"), indent=2)
    print(f"\nSaved -> {out}")
