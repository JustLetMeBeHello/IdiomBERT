"""
run_05_kimi_baseline.py

Kimi (Moonshot AI) zero-shot baseline — third LLM family to complement
GPT-4o (Systems B/C) and Llama-3.3-70B (run_04). Identical prompt,
parsing, span-matching, and metrics code as run_04_llama3_baseline.py so
results are directly comparable and slot into Evaluation/Full_evaluation.py
without changes. Moonshot's API is OpenAI-compatible, so this reuses
run_04's client pattern directly (openai.OpenAI with a custom base_url),
not a separate SDK.

Why this experiment exists
---------------------------
Paper's own Limitations section flags "single LLM family as the zero-shot
comparator" for the pooled significance table (GPT-4o only). Llama-3.3-70B
already broadens coverage but a third family (different training org,
different architecture lineage) is the next-cheapest way to strengthen
"beats LLMs zero-shot" beyond one/two specific model families. This is
inference-only (no GPU, no training) -- same cost profile as run_04.

Model choice
------------
Default: kimi-k2.5. Override with --model if a newer Kimi model is
current at run time -- check Moonshot's platform docs
(platform.moonshot.ai) for the current model list; names/tiers change.

Concurrency
-----------
Requests are fired concurrently via a thread pool (--workers, default 8)
instead of one at a time -- this is I/O-bound API-call work, so threads
give a real wall-clock speedup without the async/24h-turnaround tradeoff
of Moonshot's separate Batch API. Each row is still resume-safe
individually (same (meaning_id, sentence) key as before); results are
written to disk as they complete, not in input order, guarded by a lock
so concurrent writers don't interleave partial lines. Lower --workers if
you hit 429s.

Usage
-----
Main in-distribution + Indonesian test set (matches GPT-4o/Llama coverage):

    export MOONSHOT_API_KEY=...
    python experiments/rigor/run_05_kimi_baseline.py \\
        --test_path data/idioms_structured/Splits/test.jsonl \\
        --output_dir models/rigor_kimi_single

Held-out French/German set (matches the pooled m=7 table's FR/DE cells):

    python experiments/rigor/run_05_kimi_baseline.py \\
        --test_path data/idioms_structured/Splits/test_heldout_fr_de.jsonl \\
        --output_dir models/rigor_kimi_frde

Resume (auto -- re-run the same command, skips completed
(meaning_id, sentence) pairs -- see run_04 for why meaning_id alone
is not a safe resume key in this dataset):

    python experiments/rigor/run_05_kimi_baseline.py  # same args

Dry run smoke test (10 examples, ~10 sec):

    python experiments/rigor/run_05_kimi_baseline.py --dry_run 10

International endpoint is the default (api.moonshot.ai); switch to
--base_url https://api.moonshot.cn/v1 with a CN account key if needed.
"""

import os
import re
import json
import time
import argparse
import threading
import numpy as np
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI
from sklearn.metrics import f1_score
from tqdm import tqdm
from dotenv import load_dotenv
load_dotenv()


# ── Args ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--test_path',  default='data/idioms_structured/Splits/test.jsonl')
    p.add_argument('--output_dir', default='models/rigor_kimi_single')
    p.add_argument('--model',      default='kimi-k2.5',
                   help='Check platform.moonshot.ai for the current model list -- '
                        'names/tiers change over time.')
    p.add_argument('--base_url',   default='https://api.moonshot.ai/v1',
                   help='Use https://api.moonshot.cn/v1 for a CN account key.')
    p.add_argument('--api_key',    default=None,
                   help='Override MOONSHOT_API_KEY env lookup. Avoid in shared envs.')
    p.add_argument('--dry_run',    type=int, default=None,
                   help='Process only N examples for smoke-testing.')
    p.add_argument('--workers',    type=int, default=3,
                   help='Concurrent request threads. Default 3 matches the observed '
                        'org max-concurrency cap on lower account tiers -- raise only '
                        'if your account allows more (see --rpm for the separate '
                        'throughput cap).')
    p.add_argument('--rpm',        type=int, default=18,
                   help='Max requests/minute, enforced regardless of --workers. Default '
                        '18 stays under the 20 RPM org cap seen on lower account tiers -- '
                        'raise if your account has a higher limit.')
    p.add_argument('--temperature', type=float, default=0.6,
                   help='kimi-k2.5/k2.6 enforce a fixed temperature server-side -- 1.0 '
                        'with thinking enabled, 0.6 with thinking disabled (this script '
                        'disables thinking, see extra_body below). Either way this is '
                        'not temperature=0 determinism like GPT-4o/Llama-3.3-70B use -- '
                        'a real cross-model comparability gap, disclose it in Limitations, '
                        'do not silently treat it as equivalent.')
    p.add_argument('--force',      action='store_true',
                   help='Overwrite existing predictions instead of resuming.')
    p.add_argument('--cost_per_million_tokens', type=float, default=0.0,
                   help='$/M output tokens for cost-estimate line. Check current '
                        'Moonshot pricing; default 0.0 (unknown/unset).')
    return p.parse_args()


# ── Prompt — identical to run_04_llama3_baseline.py / GPT-Baseline.py ────────

SYSTEM_PROMPT = """You are a linguist specializing in idiomatic language and multi-word expressions (MWEs).

Given a sentence, you must:
1. Classify whether it contains an idiomatic (figurative) or literal use of language
2. Extract the multi-word expression or key phrase from the sentence

Rules:
- Respond in EXACTLY this format, nothing else:
  Label: [idiomatic/literal]
  Span: [exact text of the expression as it appears in the sentence]

- Label must be exactly "idiomatic" or "literal"
- Span must be copied exactly from the sentence — do not paraphrase
- Always provide both Label and Span regardless of the label
- Do not add any explanation or extra text
"""

def make_prompt(sentence):
    return f'Analyze this sentence:\n\n"{sentence}"'


# ── Rate limiter ─────────────────────────────────────────────────────────────
# Org RPM caps (e.g. 20 RPM on lower account tiers) apply regardless of worker
# count -- concurrency controls I/O overlap, this controls actual request rate.
# Thread-safe leaky-bucket: each call reserves the next slot spaced 60/rpm
# seconds apart.

class RateLimiter:
    def __init__(self, rpm):
        self.interval  = 60.0 / rpm if rpm > 0 else 0.0
        self.lock      = threading.Lock()
        self.next_time = 0.0

    def wait(self):
        if self.interval <= 0:
            return
        with self.lock:
            now = time.monotonic()
            sleep_for = max(0.0, self.next_time - now)
            self.next_time = max(now, self.next_time) + self.interval
        if sleep_for > 0:
            time.sleep(sleep_for)


# ── API call ─────────────────────────────────────────────────────────────────

_debug_lock  = threading.Lock()
_debug_count = [0]
_DEBUG_LIMIT = 5  # only print raw text for the first few parse failures

def _next_debug_tag():
    with _debug_lock:
        _debug_count[0] += 1
        return _debug_count[0] if _debug_count[0] <= _DEBUG_LIMIT else None


def classify_and_extract(client, sentence, model, temperature, rate_limiter, retries=3):
    """Returns (label, span_text) or (None, None) on failure."""
    for attempt in range(retries):
        try:
            rate_limiter.wait()
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": make_prompt(sentence)},
                ],
                temperature=temperature,
                max_tokens=200,
                extra_body={"thinking": {"type": "disabled"}},
            )
            choice = response.choices[0]
            raw = (choice.message.content or '').strip()
            if not raw:
                # Reasoning-tuned models can burn the token budget on hidden
                # thinking and return empty visible content if cut off before
                # finishing -- surface finish_reason + any reasoning_content
                # field so this is diagnosable instead of a silent blank.
                reasoning = getattr(choice.message, 'reasoning_content', None)
                tag = _next_debug_tag()
                if tag is not None:
                    print(f"\n  [empty-response:{tag}] finish_reason={choice.finish_reason!r} "
                          f"reasoning_content={(reasoning or '')[:300]!r}\n")
            label, span = parse_response(raw, debug_tag=lambda: _next_debug_tag())
            return label, span
        except Exception as e:
            if attempt < retries - 1:
                wait = 5 * (attempt + 1)
                print(f"\n  API error (attempt {attempt+1}): {e} — retrying in {wait}s...")
                time.sleep(wait)
            else:
                print(f"\n  API error after {retries} attempts: {e}")
                return None, None


_LABEL_RE = re.compile(r'label\s*:\s*(.+)', re.IGNORECASE)
_SPAN_RE  = re.compile(r'span\s*:\s*(.+)', re.IGNORECASE)

def parse_response(raw, debug_tag=None):
    """Parse LLM response into (label, span_text). Base logic matches
    GPT-Baseline.py / run_04, but strips markdown wrapping (**bold**, `code`,
    leading -/* bullets) per-line first -- some models (observed: kimi-k2.5)
    wrap 'Label:'/'Span:' in markdown despite explicit plain-text instructions,
    which breaks a bare .startswith('label:') check."""
    label = None
    span  = None
    for line in raw.split('\n'):
        line = line.strip().strip('*#`-• ').strip()
        m = _LABEL_RE.search(line) if line.lower().startswith('label') else None
        if m:
            val = m.group(1).strip().strip('*`').lower()
            if 'idiomatic' in val:
                label = 'idiomatic'
            elif 'literal' in val:
                label = 'literal'
            continue
        m = _SPAN_RE.search(line) if line.lower().startswith('span') else None
        if m:
            span = m.group(1).strip().strip('*`').strip('"\'')

    if (label is None or span is None) and debug_tag is not None:
        tag = debug_tag() if callable(debug_tag) else debug_tag
        if tag is not None:
            print(f"\n  [parse-fail:{tag}] raw response was:\n{raw!r}\n")

    return label, span


# ── Span matching — identical to run_04 / GPT-Baseline.py ────────────────────

def find_span_in_sentence(sentence, predicted_text):
    if not predicted_text:
        return None, None
    idx = sentence.find(predicted_text)
    if idx != -1:
        return idx, idx + len(predicted_text)
    idx = sentence.lower().find(predicted_text.lower())
    if idx != -1:
        return idx, idx + len(predicted_text)
    words = predicted_text.split()
    for length in range(len(words), 0, -1):
        for start in range(len(words) - length + 1):
            substr = ' '.join(words[start:start + length])
            idx = sentence.lower().find(substr.lower())
            if idx != -1:
                return idx, idx + len(substr)
    return None, None


# ── Metrics ──────────────────────────────────────────────────────────────────

LABEL2ID = {'literal': 0, 'idiomatic': 1}


def compute_overlap_f1(pred_start, pred_end, gold_start, gold_end):
    pred_set = set(range(pred_start, pred_end))
    gold_set = set(range(gold_start, gold_end))
    if not pred_set or not gold_set:
        return 0.0
    overlap = len(pred_set & gold_set)
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_set)
    recall    = overlap / len(gold_set)
    return 2 * precision * recall / (precision + recall)


def evaluate(predictions):
    print("\n── Classification Results ──")
    print(f"{'Language':<12} {'Macro F1':<12} {'N':<6}")
    print("-" * 32)

    all_preds, all_labels = [], []
    lang_cls = defaultdict(lambda: {'preds': [], 'labels': []})

    for p in predictions:
        if p['pred_label'] is None:
            continue
        lang  = p['language']
        pred  = LABEL2ID.get(p['pred_label'], 1)
        label = LABEL2ID.get(p['idiomaticity'], 1)
        all_preds.append(pred)
        all_labels.append(label)
        lang_cls[lang]['preds'].append(pred)
        lang_cls[lang]['labels'].append(label)

    cls_lang_f1 = {}
    for lang in sorted(lang_cls.keys()):
        f1 = f1_score(lang_cls[lang]['labels'], lang_cls[lang]['preds'], average='macro')
        cls_lang_f1[lang] = round(f1, 4)
        print(f"{lang:<12} {f1:<12.4f} {len(lang_cls[lang]['preds']):<6}")

    overall_cls_f1 = f1_score(all_labels, all_preds, average='macro')
    print(f"{'Overall':<12} {overall_cls_f1:<12.4f} {len(all_preds):<6}")

    print("\n── Span Extraction Results ──")
    print(f"{'Language':<12} {'Exact Match':<14} {'Overlap F1':<12} {'N':<6}")
    print("-" * 46)

    lang_exact = defaultdict(list)
    lang_f1    = defaultdict(list)
    for p in predictions:
        lang = p['language']
        lang_exact[lang].append(int(p['exact_match']))
        lang_f1[lang].append(float(p['overlap_f1']))

    span_lang_f1 = {}
    for lang in sorted(lang_exact.keys()):
        em = np.mean(lang_exact[lang])
        f1 = np.mean(lang_f1[lang])
        span_lang_f1[lang] = {'exact': round(em, 4), 'overlap': round(f1, 4)}
        print(f"{lang:<12} {em:<14.4f} {f1:<12.4f} {len(lang_exact[lang]):<6}")

    overall_exact   = np.mean([v for vals in lang_exact.values() for v in vals])
    overall_span_f1 = np.mean([v for vals in lang_f1.values() for v in vals])
    print(f"{'Overall':<12} {overall_exact:<14.4f} {overall_span_f1:<12.4f} "
          f"{sum(len(v) for v in lang_exact.values()):<6}")
    return overall_cls_f1, overall_exact, overall_span_f1, cls_lang_f1, span_lang_f1


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    api_key = args.api_key or os.getenv('MOONSHOT_API_KEY')
    if not api_key:
        raise ValueError("MOONSHOT_API_KEY not set. Run: export MOONSHOT_API_KEY=...")

    client       = OpenAI(api_key=api_key, base_url=args.base_url)
    rate_limiter = RateLimiter(args.rpm)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    test_records = [json.loads(l) for l in open(args.test_path, encoding='utf-8')]
    if args.dry_run:
        test_records = test_records[:args.dry_run]
        print(f"Dry run: {args.dry_run} examples")

    print(f"Base URL : {args.base_url}")
    print(f"Model    : {args.model}")
    print(f"Test set : {len(test_records)} examples")

    preds_path = output_dir / 'test_predictions.jsonl'
    completed  = {}
    if not args.force and preds_path.exists():
        for line in open(preds_path, encoding='utf-8'):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            # meaning_id is NOT unique per row (multiple example sentences share a
            # meaning_id) -- keying resume off it alone silently drops duplicate-id
            # rows on resume. Use (meaning_id, sentence) instead.
            completed[(r['meaning_id'], r['sentence'])] = r
        if completed:
            print(f"Resuming: {len(completed)} already completed (use --force to restart)")

    predictions    = list(completed.values())
    to_process     = [r for r in test_records if (r['meaning_id'], r['sentence']) not in completed]
    cost_estimate  = 0.0
    parse_failures = 0
    span_not_found = 0
    write_lock     = threading.Lock()
    stats_lock     = threading.Lock()

    def process_one(record):
        nonlocal parse_failures, span_not_found, cost_estimate
        sentence = record['sentence']
        pred_label, pred_span_text = classify_and_extract(
            client, sentence, args.model, args.temperature, rate_limiter)

        with stats_lock:
            if pred_label is None:
                parse_failures += 1
        if pred_label is None:
            pred_label = 'idiomatic'

        if pred_span_text:
            pred_char_s, pred_char_e = find_span_in_sentence(sentence, pred_span_text)
        else:
            pred_char_s, pred_char_e = None, None

        if pred_char_s is None:
            with stats_lock:
                span_not_found += 1
            pred_char_s = 0
            pred_char_e = 0

        gold_char_s = record['span_start']
        gold_char_e = record['span_end']

        if gold_char_s is None or gold_char_e is None:
            result = {
                **record,
                'pred_label':      pred_label,
                'pred_span_text':  pred_span_text or '',
                'pred_span_start': pred_char_s,
                'pred_span_end':   pred_char_e,
                'exact_match':     False,
                'overlap_f1':      0.0,
                'correct_label':   bool(pred_label == record['idiomaticity']),
            }
        else:
            exact   = bool(pred_char_s == gold_char_s and pred_char_e == gold_char_e)
            overlap = compute_overlap_f1(pred_char_s, pred_char_e, gold_char_s, gold_char_e)
            result = {
                **record,
                'pred_label':      pred_label,
                'pred_span_text':  pred_span_text or '',
                'pred_span_start': pred_char_s,
                'pred_span_end':   pred_char_e,
                'exact_match':     exact,
                'overlap_f1':      round(overlap, 4),
                'correct_label':   bool(pred_label == record['idiomaticity']),
            }

        with stats_lock:
            cost_estimate += 80 * args.cost_per_million_tokens / 1_000_000
        return result

    with open(preds_path, 'a' if (completed and not args.force) else 'w', encoding='utf-8') as f_out:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(process_one, r) for r in to_process]
            for fut in tqdm(as_completed(futures), total=len(futures), desc=f"kimi/{args.model}", unit="ex"):
                result = fut.result()
                predictions.append(result)
                with write_lock:
                    f_out.write(json.dumps(result, ensure_ascii=False) + '\n')
                    f_out.flush()

    print(f"\nParse failures : {parse_failures}")
    print(f"Spans not found: {span_not_found}")
    print(f"Est. API cost  : ${cost_estimate:.3f}")

    cls_f1, exact, span_f1, cls_lang, span_lang = evaluate(predictions)

    metrics = {
        'provider':                'moonshot',
        'model':                   args.model,
        'base_url':                args.base_url,
        'temperature':             args.temperature,
        'approach':                'single_stage',
        'test_size':               len(predictions),
        'classification_macro_f1': round(float(cls_f1), 4),
        'span_exact_match':        round(float(exact), 4),
        'span_overlap_f1':         round(float(span_f1), 4),
        'cls_per_lang':            cls_lang,
        'span_per_lang':           span_lang,
        'parse_failures':          parse_failures,
        'spans_not_found':         span_not_found,
        'cost_estimate':           round(cost_estimate, 4),
    }
    json.dump(metrics, open(output_dir / 'metrics.json', 'w'), indent=2)
    print(f"\nMetrics saved → {output_dir / 'metrics.json'}")


if __name__ == '__main__':
    main()
