#!/usr/bin/env python3
"""Report the batch length profile of a training JSONL.

When you generate in fixed-size batches with ranked word-count allocation
(longest row for the most important scene, shortest for the least), two failure
modes creep in over a long run: batches flatten (every row lands near the same
length) and totals drift below the planning center. This reports both, plus an
exponential moving average of batch totals so slow drift is visible early.

    python3 scripts/check_length_profile.py output/training.jsonl
    python3 scripts/check_length_profile.py output/training.jsonl --rows 1-100
    python3 scripts/check_length_profile.py output/training.jsonl --batch 17
    python3 scripts/check_length_profile.py output/training.jsonl --style
"""

import argparse
import re
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

FLAT_RATIO = 1.5      # max/min per-row words below this => batch is flat
VARIED_RATIO = 2.5    # ...at or above this => healthy ranked spread
EMA_ALPHA = 0.30


def assistant_words(row):
    return sum(
        len(m["content"].split()) for m in row["messages"] if m["role"] == "assistant"
    )


def load(path, rows_spec=None):
    rows = [json.loads(line) for line in open(path)]
    if rows_spec:
        lo, hi = (int(x) for x in rows_spec.split("-", 1))
        rows = rows[lo - 1 : hi]
    return [assistant_words(r) for r in rows]


def batches(words, batch_size):
    for start in range(0, len(words), batch_size):
        group = words[start : start + batch_size]
        if group:
            yield start + 1, group


def verdict(group, low_warn, high_warn):
    total, ratio = sum(group), max(group) / min(group)
    flags = []
    if ratio < FLAT_RATIO:
        flags.append("FLAT")
    elif ratio >= VARIED_RATIO:
        flags.append("varied")
    if total < low_warn:
        flags.append("short")
    elif total > high_warn:
        flags.append("long")
    return total, ratio, flags


# Thesis-ending detection. A scene that ends on a concrete image ends short; one
# that ends on a stated theme needs a long paragraph to explain itself.
ABSTRACT = (
    r"\b(mortality|memory|memories|history|truth|meaning|mercy|cruelty|grief|hope"
    r"|despair|fate|destiny|innocence|humanity|faith|loyalty|sacrifice|survival"
    r"|the price|the cost|the lesson|the answer|the question|the difference)\b"
)
GENERAL = r"\b(everyone|everything|all men|all things|always|never again|each of them|no one ever)\b"
FUTURE = r"\b(would (learn|understand|remember|come to|know|discover)|had yet to|one day)\b"
THESIS_FLAG = 2


def thesis_score(text):
    """Heuristic only. Flags candidates for human reading, never a verdict."""
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    final = paras[-1] if paras else ""
    score = (
        len(re.findall(ABSTRACT, final, re.I)) * 2
        + len(re.findall(GENERAL, final, re.I)) * 2
        + len(re.findall(FUTURE, final, re.I)) * 3
    )
    return score, len(final.split()), final


def style_report(rows):
    print(f"\n{'row':>5}  {'score':>5}  {'final para':>10}  ending")
    flagged = []
    lengths = []
    for n, row in enumerate(rows, 1):
        text = "".join(
            m["content"] for m in row["messages"] if m["role"] == "assistant"
        )
        score, words, final = thesis_score(text)
        lengths.append(words)
        if score >= THESIS_FLAG:
            flagged.append(n)
            print(f"{n:5}  {score:5}  {words:10}  {final[:90]}...")
    print(f"\nrows flagged for a thesis-like ending: {len(flagged)}/{len(rows)}")
    print(f"mean final-paragraph words           : {st.mean(lengths):.1f}")
    if flagged:
        print(f"rows to read                         : {flagged}")
    print("\nHeuristic only - read the flagged rows before acting on them.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jsonl")
    ap.add_argument("--rows", help="1-indexed row slice, e.g. 1-100")
    ap.add_argument("--batch", type=int, help="show only this 1-indexed batch")
    ap.add_argument("--batch-size", type=int, default=5, help="rows per generation batch")
    ap.add_argument("--center", type=int, default=6000, help="planning center for batch total assistant words")
    ap.add_argument("--low-warn", type=int, help="batch total below this is short (default 80%% of center)")
    ap.add_argument("--high-warn", type=int, help="batch total above this is long (default ~108%% of center)")
    ap.add_argument(
        "--style",
        action="store_true",
        help="scan for thesis-like endings instead of length",
    )
    args = ap.parse_args()

    low_warn = args.low_warn if args.low_warn is not None else round(args.center * 0.80)
    high_warn = args.high_warn if args.high_warn is not None else round(args.center * 1.085)

    path = Path(args.jsonl)
    if not path.is_absolute():
        path = ROOT / path

    if args.style:
        rows = [json.loads(line) for line in open(path)]
        style_report(rows)
        return

    words = load(path, args.rows)

    print(f"{path.name}: {len(words)} rows, {sum(words)} assistant words")
    print(f"{'batch':>5}  {'rows':<9} {'per-row':<28} {'total':>6} {'ratio':>6}  flags")

    ema = None
    problems = []
    for num, (start, group) in enumerate(batches(words, args.batch_size), 1):
        total, ratio, flags = verdict(group, low_warn, high_warn)
        if len(group) == args.batch_size:
            ema = total if ema is None else EMA_ALPHA * total + (1 - EMA_ALPHA) * ema
        if args.batch and num != args.batch:
            continue
        rows = f"{start}-{start + len(group) - 1}"
        print(
            f"{num:5}  {rows:<9} {str(group):<28} {total:6} {ratio:6.2f}  "
            f"{' '.join(flags) or 'ok'}"
        )
        if "FLAT" in flags or "short" in flags or "long" in flags:
            problems.append(num)

    if args.batch:
        return

    ratios = [max(g) / min(g) for _, g in batches(words, args.batch_size) if len(g) >= 4]
    totals = [sum(g) for _, g in batches(words, args.batch_size) if len(g) == args.batch_size]
    if not totals:
        print("\nnot enough complete batches for summary statistics")
        return
    print()
    if ratios:
        print(f"median within-batch ratio : {st.median(ratios):.2f}")
        print(f"flat batches (<{FLAT_RATIO})      : {sum(1 for r in ratios if r < FLAT_RATIO)}/{len(ratios)}")
        print(f"varied batches (>={VARIED_RATIO})  : {sum(1 for r in ratios if r >= VARIED_RATIO)}/{len(ratios)}")
    print(f"mean batch total          : {st.mean(totals):.0f}  (center {args.center})")
    print(f"drift EMA                 : {ema:.1f}", end="")
    print("  DRIFT WARNING" if ema and not low_warn <= ema <= high_warn else "")
    if problems:
        print(f"\nbatches needing attention : {problems}")


if __name__ == "__main__":
    main()
