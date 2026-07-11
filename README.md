# IdiomBERT

Code, training scripts, splits, and evaluation harness for *IdiomBERT: A Joint
Multilingual Benchmark for Idiom Span Extraction and Classification, and When
Fine-Tuned Models Beat LLMs Zero-Shot*.

Reproduces every table and figure in the paper from the released splits,
training scripts, and prediction files below. Model checkpoints and the
MultiIdiom dataset are released separately on the HuggingFace Hub (see
Artifacts).

## Setup

```bash
git clone https://github.com/JustLetMeBeHello/IdiomBERT.git
cd IdiomBERT
pip install -r requirements.txt
```

Python 3.10+. All experiments use `random.seed(42)` (see `training/Sampler.py`);
mBERT systems A, D, E, and F are additionally replicated at seeds 123 and 7,
with three-seed means reported throughout the main tables.

## Repo structure

```
IdiomBERT/
├── idioms_structured/
│   ├── Splits/                  ← train/dev/test JSONL (80/10/10, idiom-disjoint),
│   │                               produced by training/Sampler.py
│   └── Span_tagged_data/        ← per-language merged span+sense source data
│                                   (input to training/Sampler.py and
│                                   Annotation_tool/build_annotation_pool.py)
├── training/
│   ├── Sampler.py                ← class-balanced idiom_id-level splitting
│   ├── Train_Join.py             ← joint mBERT (System E/D)
│   ├── Train_Sequential.py       ← sequential mBERT (System A)
│   ├── Train_Sequential_BIO.py   ← BIO-tagger mBERT (System F)
│   ├── Stage_1_training.py / Stage_2_training.py / Stage_2_test.py
│   ├── Joint_Evaluation.py
│   └── Collect_Results.py
├── Evaluation/
│   ├── Full_evaluation.py       ← canonical metric definitions (compute_joint_f1,
│   │                              cls_f1, span_e2e exact/overlap) — Table 2, Table 6
│   └── infer_shared_test.py     ← inference harness for the shared test set
├── Annotation_tool/              ← validates the human-checked test sets
│   ├── build_annotation_pool.py ← regenerates data/{lang}/annotation_pool.jsonl
│   │                              from idioms_structured/Splits + Span_tagged_data
│   ├── main.py                   ← FastAPI annotation service
│   ├── compute_iaa.py / compute_iaa_v2.py, IAA_SPEC.md
│   └── data/{lang}/annotation_pool.jsonl
├── results/
│   ├── pipeline_eval/           ← seed 42 (main tables)
│   ├── pipeline_eval_s123/, pipeline_eval_s7/  ← additional seeds
│   └── pipeline_eval*/pipeline_eval_results.json — per-system, per-language
│         metrics (Table `tab:jointf1`, Table `tab:appendix-jointf1`)
└── experiments/rigor/            ← statistical-rigor scripts + JSON outputs
    (TOST equivalence, Holm-BH correction, heterogeneity tests, power curves —
    see "Reproducing key results" below)
```

## Reproducing key results

**Splits (`idioms_structured/Splits/`):**
```bash
python training/Sampler.py
```

**Table `tab:jointf1` (main Joint F1 summary), Table `tab:appendix-jointf1` (per-language):**
Already computed in `results/pipeline_eval/pipeline_eval_results.json`. Recompute from raw
predictions with `Evaluation/Full_evaluation.py` (requires prediction files released
on HuggingFace Hub, see Artifacts).

**Table `tab:pooled` / Figure `fig:forest` (pooled Holm-Bonferroni, m=7):**
```bash
python experiments/rigor/run_25_pooled_holm_bh_forest.py
```

**Figure `fig:power` (French/German downsampling power curve):**
```bash
python experiments/rigor/run_26_frde_downsample_power.py
python experiments/rigor/plot_26_power_curve.py
```

**§10 heterogeneity test (Cochran's Q/I² across the 5 non-tied cells):**
```bash
python experiments/rigor/run_27_heterogeneity_test.py
```

**Table `tab:gm-validation` (GM vs. per-instance-gated Joint F1, §Error Analysis):**
```bash
python experiments/rigor/run_18_joint_justification.py
```

**§6.1 SentencePiece punctuation-artifact deconfounding:**
```bash
python experiments/rigor/run_08_extended_gold.py
python experiments/rigor/run_08b_strip_ci.py
```

**Annotation pools (`Annotation_tool/data/{lang}/annotation_pool.jsonl`):**
```bash
python Annotation_tool/build_annotation_pool.py
```

**Metric-drift guard** (verifies every reported number in the paper and project
notes still matches the JSON files above):
```bash
python experiments/rigor/check_metric_drift.py
```

## Artifacts released separately

- MultiIdiom dataset and model checkpoints: HuggingFace Hub (see paper
  Appendix, Reproducibility Details).
- Prediction files (`test_predictions.jsonl` per system/seed) required to
  re-run `Full_evaluation.py` from scratch: released alongside checkpoints.

## Data statement

Training data and the Spanish/Hindi/Indonesian/French/German test sets are
silver-standard (LLM-generated, no human validation pass). The English test
set is human-validated. A Telugu inter-annotator agreement study is in
progress; see the paper's Limitations section.

## License

MIT — see `LICENSE`. The MultiIdiom dataset has its own separate license,
released with the dataset on HuggingFace Hub.
