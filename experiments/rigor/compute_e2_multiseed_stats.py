#!/usr/bin/env python3
"""E2 — 3-seed mean±std for the main A-G tables (Joint F1, Joint Acc, Cls F1).

Reads results/pipeline_eval{,_s123,_s7}/pipeline_eval_results.json (seed 42
canonical + the two E2 multi-seed runs) and aggregates per system/language.
Mirrors the ad-hoc computation already written into IdiomBERT_Submission_Ready_v8.docx
(Table 3, Table 5, abstract, Sec 6.3/9) on 2026-06-20 — this script makes that
reproducible instead of re-deriving it by hand each time.

Does NOT touch span_standalone/span_e2e — those stay single-seed by design
(Table 8/B1/9/10 are a different, cross-LANGUAGE std axis, not cross-seed).

Usage:
    python experiments/rigor/compute_e2_multiseed_stats.py
    python experiments/rigor/compute_e2_multiseed_stats.py --systems system_a_mbert_pipeline system_f_sequential_phase1_ph2
    python experiments/rigor/compute_e2_multiseed_stats.py --out experiments/rigor/results/e2_multiseed_stats.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

SEED_DIRS = {42: "pipeline_eval", 123: "pipeline_eval_s123", 7: "pipeline_eval_s7"}
LANGS = ["English", "Spanish", "Hindi", "Telugu", "Indonesian", "Overall"]


def load(results_root: str, seed: int) -> dict:
    path = Path(results_root) / SEED_DIRS[seed] / "pipeline_eval_results.json"
    if not path.exists():
        raise SystemExit(f"missing {path} — is seed {seed} registered?")
    return json.loads(path.read_text())


def common_systems(jsons: list[dict]) -> list[str]:
    # Some seed-specific rigor_* keys are carried over as explicit `null`
    # placeholders in the s123/s7 jsons (they only ever ran at one seed) —
    # require a real dict in every seed, not just key presence.
    valid = [{k for k, v in j.items() if isinstance(v, dict)} for j in jsons]
    return sorted(set.intersection(*valid))


def mean_std(vals: list[float]) -> tuple[float, float]:
    return round(statistics.mean(vals), 4), round(statistics.pstdev(vals), 4)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 7])
    ap.add_argument("--systems", nargs="+", default=None,
                     help="default: systems present in pipeline_eval_results.json for every given seed")
    ap.add_argument("--out", default=None, help="optional CSV path (long-form rows)")
    args = ap.parse_args()

    jsons = {s: load(args.results_root, s) for s in args.seeds}
    systems = args.systems or common_systems(list(jsons.values()))
    if not systems:
        raise SystemExit("no systems present across all given seeds — check --results-root/--seeds")

    rows = []
    print(f"{'system':35} {'metric':10} {'language':12} mean    std     n_seeds={len(args.seeds)}")
    print("-" * 80)
    for sysname in systems:
        acc_vals = [jsons[s][sysname]["joint_acc"] for s in args.seeds]
        am, asd = mean_std(acc_vals)
        rows.append({"system": sysname, "metric": "joint_acc", "language": "Overall",
                     "mean": am, "std": asd})
        print(f"{sysname:35} {'joint_acc':10} {'Overall':12} {am:<7} {asd}")

        for lang in LANGS:
            jf1 = [jsons[s][sysname]["joint_f1"][lang]["macro_f1"] for s in args.seeds]
            jm, js = mean_std(jf1)
            rows.append({"system": sysname, "metric": "joint_f1_macro_f1", "language": lang,
                         "mean": jm, "std": js})
            print(f"{sysname:35} {'joint_f1':10} {lang:12} {jm:<7} {js}")

            if lang == "Overall":
                jf1_avg = [jsons[s][sysname]["joint_f1"][lang]["macro_avg_f1"] for s in args.seeds]
                jam, jas = mean_std(jf1_avg)
                rows.append({"system": sysname, "metric": "joint_f1_macro_avg_f1", "language": lang,
                             "mean": jam, "std": jas})
                print(f"{sysname:35} {'joint_f1':10} {'macro_avg':12} {jam:<7} {jas}")

            cls = [jsons[s][sysname]["cls_f1"][lang] for s in args.seeds]
            cm, cs = mean_std(cls)
            rows.append({"system": sysname, "metric": "cls_f1", "language": lang,
                         "mean": cm, "std": cs})
            print(f"{sysname:35} {'cls_f1':10} {lang:12} {cm:<7} {cs}")
        print()

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["system", "metric", "language", "mean", "std"])
            w.writeheader()
            w.writerows(rows)
        print(f"Wrote {len(rows)} rows -> {out_path}")


if __name__ == "__main__":
    main()
