#!/usr/bin/env python3
"""Tripwire for stale metric literals (Tier-2 drift).

Root cause of the recurring metric inconsistencies: a number is corrected in the
eval json + key_numbers.md, but hardcoded copies elsewhere (scripts, notebook,
CLAUDE.md, project_overview, paper drafts) are never swept and silently rot.

A plain value-set membership check is useless here: the eval json holds ~1000
numbers, so almost any 2-decimal literal coincidentally matches some unrelated
real metric and never flags. So this checker is SEMANTIC instead: each CLAIM
identifies lines asserting a specific fact (e.g. "System G Telugu exact match")
and the json path that fact must equal. A matching line whose number disagrees
with the json (at 2dp) is flagged as stale.

Add a CLAIM whenever a number starts getting copied around. Precise, low-noise.

Usage:
    python experiments/rigor/check_metric_drift.py
    python experiments/rigor/check_metric_drift.py --add <glob> ...
Exit 1 if any flags (gate-friendly).
"""
import argparse
import fnmatch
import glob
import json
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# The paper drafts live one level above the repo (…/Idiomator_Research/Paper_Drafts),
# a sibling of IdiomBERT/, not inside experiments/. Anchor on the project root.
PROJECT_ROOT = os.path.dirname(os.path.dirname(REPO))
JSON_PATH = os.path.join(REPO, "results", "pipeline_eval", "pipeline_eval_results.json")
# run_08 diagnostic JSON — optional, skipped if not yet committed.
JSON_RUN08 = os.path.join(REPO, "Additional_Rigor_Experiments", "results",
                          "run_08_extended_gold_s42_123_7.json")
# run_26 N2 downsample power sweep — full-n French/German mBERT−GPT Joint F1 gaps.
JSON_RUN26 = os.path.join(REPO, "experiments", "rigor", "results",
                          "run_26_frde_downsample_power_3seed.json")
# run_27 N2 heterogeneity test — fixed-effect pooled diff across the 5 non-tied cells.
JSON_RUN27 = os.path.join(REPO, "experiments", "rigor", "results",
                          "run_27_heterogeneity_test.json")
# N2 EXTENSION (2026-07-08) — Llama-3.3-70B / Kimi-k2.5 FR/DE pooled Holm-BH cells,
# same `rows: [{"lang":..., "diff":...}]` shape as the run_14b_* files.
JSON_LLAMA_FRDE = os.path.join(REPO, "experiments", "rigor", "results",
                               "run_14b_llama_frde_holm_bh.json")
JSON_KIMI_FRDE = os.path.join(REPO, "experiments", "rigor", "results",
                              "run_14b_kimi_frde_holm_bh.json")
# Canonical Idiomator memory store. The dir name mirrors the session cwd
# (~/Desktop/Idiomator_Research); the older …-Research-And-Training variant is a
# dissolved pointer (2026-06-18 reorg) and holds NO key_numbers.md — see
# moved_pointer.md there. Point at the real store so key_numbers.md is scanned.
MEM = os.path.expanduser(
    "~/.claude/projects/-Users-shishirmaddineni-Desktop-Idiomator-Research/memory")

DECIMAL = re.compile(r"\b\d\.\d{2,4}\b")


def full_n_gap(lang):
    """run_26 resolver: the mean_diff of the full-set curve point for `lang`."""
    def _r(data):
        for pt in data["results"][lang]["curve"]:
            if str(pt.get("note", "")).startswith("full"):
                return pt["mean_diff"]
        return None
    return _r


def frde_gap(lang):
    """run_14b_{llama,kimi}_frde_holm_bh.json resolver: pulls the `diff` for `lang`
    out of the file's `rows` list (same shape run_25/run_29 already consume)."""
    def _r(data):
        for row in data["rows"]:
            if row["lang"] == lang:
                return row["diff"]
        return None
    return _r


# Two claim styles, both compared to `expected` (2dp str pulled live from json):
#   needs-style   — ALL `needs` regexes hit a line, then any decimal on the line
#                   must include `expected`. Fine for narrow hand-written targets
#                   (shell/ipynb/CLAUDE.md) with ~1 number per line.
#   value_re-style — a single capture-group regex pins the metric to its own
#                   context tokens and compares ONLY the captured number. Required
#                   for dense prose (key_numbers.md, main_v8.tex) where needs-style
#                   floods on every unrelated decimal on a paragraph line.
# `files` (optional) restricts a claim to files whose basename fnmatches a pattern,
# so a narrow claim can never fire on a wide prose target that a later widening adds.
# Ground truth comes from `path` (dict walk) or `resolver` (callable) — never hardcoded.
CLAIMS = [
    {
        "name": "System G Telugu span exact",
        "needs": [r"telugu|\bTE\b", r"\bBIO\b|system\s*g", r"exact|\bEM\b"],
        "path": ["system_g_bio_tagger", "span_e2e", "exact", "Telugu"],
        "json": JSON_PATH,
        "files": ["*.sh", "*.ipynb", "CLAUDE.md"],
    },
    {
        "name": "System E Telugu Joint F1",
        "needs": [r"telugu|\bTE\b", r"system\s*e", r"joint\s*f1"],
        "path": ["system_e_joint_end_to_end", "joint_f1", "Telugu"],
        "json": JSON_PATH,
        "files": ["*.sh", "*.ipynb", "CLAUDE.md"],
    },
    {
        "name": "System E Indonesian zero-shot Joint F1",
        "needs": [r"indonesian", r"system\s*e", r"joint\s*f1|zero.?shot"],
        "path": ["system_e_joint_end_to_end", "joint_f1", "Indonesian"],
        "json": JSON_PATH,
        "files": ["*.sh", "*.ipynb", "CLAUDE.md"],
    },
    # run_08 extended-gold claims (active once run_08_extended_gold_s42.json is committed).
    {
        "name": "XLM-R strip gap (SP QA-BIO artifact verdict)",
        "needs": [r"xlm.?r|xlmr", r"strip", r"gap|mean"],
        "path": ["encoders", "xlmr", "mean_gap_by_mode", "strip"],
        "json": JSON_RUN08,
        "files": ["*.sh", "*.ipynb", "CLAUDE.md"],
    },
    {
        "name": "XLM-R original EM gap (SP original)",
        "needs": [r"xlm.?r|xlmr", r"original", r"gap|mean"],
        "path": ["encoders", "xlmr", "mean_gap_by_mode", "original"],
        "json": JSON_RUN08,
        "files": ["*.sh", "*.ipynb", "CLAUDE.md"],
    },
    {
        "name": "SP family strip gap (Scenario A verdict number)",
        "needs": [r"sentencepiece|sp\s+family|sp=", r"strip"],
        "path": ["family_mean_gap", "SentencePiece", "strip"],
        "json": JSON_RUN08,
        "files": ["*.sh", "*.ipynb", "CLAUDE.md"],
    },
    # N2 downsample full-n gaps. value_re pins the language to its own signed diff
    # in the significance-table row (`French | 800 | +0.1124` / `French & 800 & $+0.1124$`).
    # The unsigned raw-F1 columns (0.782/0.764) lack the `+` and the abstract range
    # (`+0.075 to +0.119`) lacks the `| 800 |` anchor, so neither can false-match.
    #
    # 2026-07-08: as of the Llama-3.3-70B/Kimi-k2.5 comparator tables (see
    # run_29_pooled_llm_comparators.py), main_v8.tex has THREE separate French/German
    # rows (one per comparator's own appendix table), all matching this same regex.
    # `context_exclude_above` skips a match if a "Llama"/"Kimi" column-header marker
    # appears within the preceding N lines (each table's header row, e.g.
    # "diff (mBERT$-$Llama)", precedes its data rows) — so this claim only fires
    # inside the GPT-4o table, not the Llama/Kimi ones.
    {
        "name": "N2 French full-n Joint F1 gap (mBERT−GPT)",
        "value_re": r"french[ |&]+800[ |&$]+\$?(\+0\.\d{2,4})",
        "resolver": full_n_gap("French"),
        "json": JSON_RUN26,
        "files": ["key_numbers.md", "*.tex"],
        "context_exclude_above": (r"llama|kimi", 12),
    },
    {
        "name": "N2 German full-n Joint F1 gap (mBERT−GPT)",
        "value_re": r"german[ |&]+800[ |&$]+\$?(\+0\.\d{2,4})",
        "resolver": full_n_gap("German"),
        "json": JSON_RUN26,
        "files": ["key_numbers.md", "*.tex"],
        "context_exclude_above": (r"llama|kimi", 12),
    },
    # N2 EXTENSION — Llama-3.3-70B / Kimi-k2.5 French+German pooled gaps (own m=7
    # families, see run_29_pooled_llm_comparators.py). Same context-scoping in
    # reverse: exclude matches inside the OTHER two comparators' tables.
    {
        "name": "N2 French full-n Joint F1 gap (mBERT−Llama)",
        "value_re": r"french[ |&]+800[ |&$]+\$?(\+0\.\d{2,4})",
        "resolver": frde_gap("French"),
        "json": JSON_LLAMA_FRDE,
        "files": ["key_numbers.md", "*.tex"],
        "context_require_above": (r"llama", 12),
        "context_exclude_above": (r"kimi", 12),
    },
    {
        "name": "N2 German full-n Joint F1 gap (mBERT−Llama)",
        "value_re": r"german[ |&]+800[ |&$]+\$?(\+0\.\d{2,4})",
        "resolver": frde_gap("German"),
        "json": JSON_LLAMA_FRDE,
        "files": ["key_numbers.md", "*.tex"],
        "context_require_above": (r"llama", 12),
        "context_exclude_above": (r"kimi", 12),
    },
    {
        "name": "N2 French full-n Joint F1 gap (mBERT−Kimi)",
        "value_re": r"french[ |&]+800[ |&$]+\$?(\+0\.\d{2,4})",
        "resolver": frde_gap("French"),
        "json": JSON_KIMI_FRDE,
        "files": ["key_numbers.md", "*.tex"],
        "context_require_above": (r"kimi", 12),
        "context_exclude_above": (r"llama", 12),
    },
    {
        "name": "N2 German full-n Joint F1 gap (mBERT−Kimi)",
        "value_re": r"german[ |&]+800[ |&$]+\$?(\+0\.\d{2,4})",
        "resolver": frde_gap("German"),
        "json": JSON_KIMI_FRDE,
        "files": ["key_numbers.md", "*.tex"],
        "context_require_above": (r"kimi", 12),
        "context_exclude_above": (r"llama", 12),
    },
    # N2 heterogeneity test (Cochran's Q/I²) — fixed-effect pooled diff across the
    # 5 non-tied cells. Anchored on "pooled diff"/"pooled estimate" phrasing, which
    # only appears next to this specific value; "pooled correction" (the m=7 Holm-BH
    # sentence, which also has nearby +0.1xx numbers) does not match either keyword.
    {
        "name": "N2 heterogeneity fixed-effect pooled diff",
        "value_re": r"pooled (?:diff|estimate)[^0-9+-]*\$?(\+0\.\d{3,4})",
        "resolver": lambda data: data["pooled_fixed_effect_diff"],
        "json": JSON_RUN27,
        "files": ["key_numbers.md", "*.tex"],
    },
]

DEFAULT_TARGETS = [
    "experiments/rigor/*.sh",
    "experiments/rigor/*.ipynb",
    "CLAUDE.md",
    "experiments/rigor/CLAUDE.md",
]
# Paper drafts (§10/C2/abstract N2 numbers) — absolute, outside REPO.
PAPER_TARGETS = [
    os.path.join(PROJECT_ROOT, "Paper_Drafts", "IdiomBERT", "current", "*.tex"),
]

# Literals retracted 2026-07-07 (C4 GM-overstatement audit): "13 to 21 points" /
# "42-45% disjoint" were untraceable to any real computation (not in Matheny 2026,
# not reproducible from run_18 once the non-paper system E4 is excluded and the
# correct exact-match criterion is used). Corrected to "20 to 21 points" / "41-42%"
# (E/F only, run_18_joint_justification.json, exact criterion). These don't fit the
# scalar-comparison CLAIMS framework above (they're integer point-ranges in prose,
# not JSON-comparable floats), so guard them as a simple regression check instead:
# fail if the retracted numbers ever reappear in the same files CLAIMS already scans.
BANNED_LITERALS = [
    {"pattern": r"13 to 21 points", "why": "retracted C4 overstatement figure — see key_numbers.md 2026-07-07"},
    {"pattern": r"42-{1,2}45\\?%", "why": "retracted C4 disjoint-error figure — see key_numbers.md 2026-07-07"},
]


def scalar(v):
    if isinstance(v, (int, float)):
        return v
    if isinstance(v, dict):
        return v.get("macro_f1", v.get("f1"))
    return None


def get(d, path):
    cur = d
    for p in path:
        if not isinstance(cur, dict) or p not in cur:
            return None
        cur = cur[p]
    return scalar(cur)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--add", nargs="*", default=[], help="extra globs (relative to repo)")
    args = ap.parse_args()

    if not os.path.exists(JSON_PATH):
        sys.exit(f"ground-truth json not found: {JSON_PATH}")

    # load each unique JSON once
    _loaded = {}
    def load_json(path):
        if path not in _loaded:
            _loaded[path] = json.load(open(path)) if os.path.exists(path) else None
        return _loaded[path]

    # resolve each claim's expected 2dp value from its own json (skip if json absent)
    active_claims = []
    for c in CLAIMS:
        json_path = c.get("json", JSON_PATH)
        data = load_json(json_path)
        if data is None:
            continue  # optional JSON not yet committed — skip silently
        v = c["resolver"](data) if "resolver" in c else get(data, c["path"])
        c["expected"] = f"{v:.2f}" if isinstance(v, (int, float)) else None
        c["needs_re"] = [re.compile(n, re.I) for n in c.get("needs", [])]
        c["value_re_c"] = re.compile(c["value_re"], re.I) if "value_re" in c else None
        active_claims.append(c)
    CLAIMS[:] = active_claims

    files = []
    for pat in DEFAULT_TARGETS + args.add:
        files += glob.glob(os.path.join(REPO, pat))
    for pat in PAPER_TARGETS:
        files += glob.glob(pat)
    # also scan memory markdown
    files += glob.glob(os.path.join(MEM, "*.md"))

    TABLE_START_RE = re.compile(r"\\begin\{table\*?\}|^##\s")
    TABLE_END_RE = re.compile(r"\\end\{table\*?\}")

    flags = []
    for f in sorted(set(files)):
        base = os.path.basename(f)
        try:
            lines = open(f, encoding="utf-8").read().splitlines()
        except Exception:
            continue
        # Precompute each line's enclosing block start (1-indexed), so context
        # checks below are scoped to the CURRENT table/section only, not a fixed
        # line-count window that can bleed into an adjacent table's leftover
        # marker (e.g. the previous table's \label{...} or caption). .tex files
        # scope by \begin{table}/\end{table}; .md files scope by "## " headings
        # (headings don't have an explicit end, so a new heading just resets it).
        block_start = [0] * (len(lines) + 1)
        cur_start = 0
        for idx, ln in enumerate(lines, 1):
            if TABLE_START_RE.search(ln):
                cur_start = idx
            block_start[idx] = cur_start
            if TABLE_END_RE.search(ln):
                cur_start = 0
        for i, line in enumerate(lines, 1):
            if "metric-drift:ok" in line:  # intentional debunk / historical quote
                continue
            for c in CLAIMS:
                if c["expected"] is None:
                    continue
                if "files" in c and not any(fnmatch.fnmatch(base, p) for p in c["files"]):
                    continue
                # Table-scoping: when a file has multiple structurally-identical tables
                # (e.g. one French/German row per LLM comparator, 2026-07-08), a claim can
                # require or forbid a marker earlier in the SAME table/section block
                # (found via block_start above) to pin it to the right one -- each
                # table's column-header row (naming its comparator, e.g.
                # "diff (mBERT$-$Llama)") precedes its data rows in that same block.
                if "context_exclude_above" in c or "context_require_above" in c:
                    scope_start = block_start[i]
                    window = "\n".join(lines[scope_start:i - 1]) if scope_start else ""
                    if "context_exclude_above" in c:
                        pat, _ = c["context_exclude_above"]
                        if re.search(pat, window, re.I):
                            continue
                    if "context_require_above" in c:
                        pat, _ = c["context_require_above"]
                        if not re.search(pat, window, re.I):
                            continue
                if c["value_re_c"] is not None:
                    # prose-safe: compare only the value pinned to its own context
                    lits = c["value_re_c"].findall(line)
                    if not lits:
                        continue
                else:
                    # needs-style: all context regexes hit, then any decimal on the line
                    if not all(r.search(line) for r in c["needs_re"]):
                        continue
                    lits = DECIMAL.findall(line)
                    if not lits:
                        continue
                # pass if any captured literal equals expected at 2dp
                ok = any(f"{float(t):.2f}" == c["expected"] for t in lits)
                if not ok:
                    flags.append((os.path.relpath(f, REPO) if f.startswith(REPO)
                                  else os.path.relpath(f, PROJECT_ROOT),
                                  i, c["name"], c["expected"], sorted(set(lits)),
                                  line.strip()[:80]))
            for b in BANNED_LITERALS:
                if re.search(b["pattern"], line, re.I):
                    flags.append((os.path.relpath(f, REPO) if f.startswith(REPO)
                                  else os.path.relpath(f, PROJECT_ROOT),
                                  i, f"BANNED LITERAL: {b['why']}", None, None,
                                  line.strip()[:80]))

    if not flags:
        print(f"✓ no metric drift across {len(CLAIMS)} active claims "
              f"+ {len(BANNED_LITERALS)} banned-literal checks.")
        return 0
    print(f"⚠ {len(flags)} stale metric claim(s) — fix to match ground-truth json:\n")
    for path, ln, name, exp, lits, ctx in flags:
        print(f"  {path}:{ln}")
        if exp is None:
            print(f"     claim: {name}")
        else:
            print(f"     claim: {name} — expected {exp}, found {lits}")
        print(f"     line:  {ctx}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
