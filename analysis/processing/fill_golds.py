"""Step 2: fill in the gold labels that match_golds.py left as null.

Reads data/gold_hashes/{dataset}.jsonl and writes data/gold_full/{dataset}.jsonl
with the same rows. A null gold is filled only if every check passes. "match"
then says how:

- "same_position": the original file is in commonlid's order (udhr, commonlid),
  so the label comes from the same line. The text hash must be the same.
- "neighbours": the label of the nearest labelled rows (the datasets are grouped
  by language). It must also be one of the "candidates" (if any) and the same
  language as commonlid's gold. For "no_text_match" rows, it must use up one
  original line with that label whose text matched nothing.

Rows that fail a check keep a null gold and are listed in the output.

Usage, from the langid-eval folder:
    uv run python analysis/processing/fill_golds.py
"""

from collections import Counter

from common import (
    DATA_DIR,
    GOLD_FILES,
    GOLDS_DIR,
    load_commonlid,
    read_jsonl,
    read_lines,
    same_language,
    text_hash,
    write_jsonl,
)

SAME_ORDER = {"udhr", "commonlid"}  # found by match_golds.py
MAX_STEPS = 5  # how far to look for a labelled row on each side


def nearest_gold(rows: list[dict], i: int, step: int) -> str | None:
    """Return the gold of the nearest labelled row before (step=-1) or after (1) i."""
    for k in range(1, MAX_STEPS + 1):
        j = i + step * k
        if not 0 <= j < len(rows):
            return None
        if rows[j]["gold"] is not None:
            return rows[j]["gold"]
    return None


def neighbour_gold(rows: list[dict], i: int, cl_gold: str | None) -> str | None:
    """Return the label of the labelled rows around row i, if there is one.

    At a boundary between two languages, keep the one in commonlid's language.
    """
    sides = {g for g in (nearest_gold(rows, i, -1), nearest_gold(rows, i, 1)) if g}
    if len(sides) == 2:
        sides = {g for g in sides if same_language(g, cl_gold)}
    return sides.pop() if len(sides) == 1 else None


for dataset, name in GOLD_FILES.items():
    rows = read_jsonl(DATA_DIR / "gold_hashes" / f"{dataset}.jsonl")
    _, cl_golds = load_commonlid(dataset)
    texts = read_lines(GOLDS_DIR / f"{name}.text")
    golds = read_lines(GOLDS_DIR / f"{name}.gold")

    # original lines whose text isn't in commonlid, counted by label
    cl_hashes = {r["text_hash"] for r in rows}
    unused = Counter(
        g for t, g in zip(texts, golds, strict=True) if text_hash(t) not in cl_hashes
    )

    filled, not_filled = [], []
    for i, row in enumerate(rows):
        gold, how = None, None
        if row["gold"] is not None:
            filled.append(row)
            continue
        if dataset in SAME_ORDER:
            if text_hash(texts[i]) == row["text_hash"]:
                gold, how = golds[i], "same_position"
        else:
            candidate = neighbour_gold(rows, i, cl_golds[i])
            if (
                candidate is not None
                and candidate in row.get("candidates", [candidate])
                and same_language(candidate, cl_golds[i])
                and (row["match"] != "no_text_match" or unused[candidate] > 0)
            ):
                gold, how = candidate, "neighbours"
                if row["match"] == "no_text_match":
                    unused[candidate] -= 1
        if gold is None:
            not_filled.append(row)
            filled.append(row)
        else:
            filled.append({**row, "gold": gold, "match": how})
            filled[-1].pop("candidates", None)

    print(f"{dataset}: {dict(Counter(r['match'] for r in filled))}")
    for row in not_filled:
        print(f"    NOT FILLED: {row}")

    write_jsonl(DATA_DIR / "gold_full" / f"{dataset}.jsonl", filled)
