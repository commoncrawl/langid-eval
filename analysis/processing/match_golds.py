"""Step 1: match the original gold labels to commonlid's output rows by text hash.

Writes data/gold_hashes/{dataset}.jsonl, one row per commonlid row:
{"idx", "text_hash", "gold", "match"}. "match" is one of:

- "unique": the text has one gold label in the original files.
- "resolved_by_language": the text has several gold labels, and only one is in
  the same language as commonlid's gold.
- "ambiguous": the text has several gold labels and none can be picked. gold is
  null, and the options are in "candidates".
- "no_text_match": the text isn't in the original files. gold is null.

Run fill_golds.py next, to fill in the nulls.

Usage, from the langid-eval folder:
    uv run python analysis/processing/match_golds.py
"""

from collections import Counter, defaultdict

from common import (
    DATA_DIR,
    GOLD_FILES,
    GOLDS_DIR,
    load_commonlid,
    read_lines,
    same_language,
    text_hash,
    write_jsonl,
)


def match_row(h: str, cl_gold: str | None, golds_by_hash: dict[str, list[str]]) -> dict:
    """Pick the original gold label for one commonlid row."""
    if h not in golds_by_hash:
        return {"gold": None, "match": "no_text_match"}
    options = sorted(set(golds_by_hash[h]))
    if len(options) == 1:
        return {"gold": options[0], "match": "unique"}
    same = [g for g in options if same_language(g, cl_gold)]
    if len(same) == 1:
        return {"gold": same[0], "match": "resolved_by_language"}
    return {"gold": None, "match": "ambiguous", "candidates": options}


for dataset, name in GOLD_FILES.items():
    cl_hashes, cl_golds = load_commonlid(dataset)
    hashes = [text_hash(t) for t in read_lines(GOLDS_DIR / f"{name}.text")]
    golds = read_lines(GOLDS_DIR / f"{name}.gold")

    golds_by_hash: dict[str, list[str]] = defaultdict(list)
    for h, g in zip(hashes, golds, strict=True):
        golds_by_hash[h].append(g)

    rows = [
        {"idx": i, "text_hash": h, **match_row(h, cl_gold, golds_by_hash)}
        for i, (h, cl_gold) in enumerate(zip(cl_hashes, cl_golds, strict=True))
    ]

    # checks: matched labels should always be the same language as commonlid's
    cl_hash_set = set(cl_hashes)
    unused_lines = sum(h not in cl_hash_set for h in hashes)
    wrong_language = sum(
        None not in (r["gold"], cl_gold) and not same_language(r["gold"], cl_gold)
        for r, cl_gold in zip(rows, cl_golds, strict=True)
    )
    print(
        f"{dataset}: same order as commonlid: {hashes == cl_hashes}, "
        f"original lines not in commonlid: {unused_lines}, "
        f"labels in a different language: {wrong_language}, "
        f"rows where commonlid has no gold: {cl_golds.count(None)}"
    )
    print(f"    {dict(Counter(r['match'] for r in rows))}")

    write_jsonl(DATA_DIR / "gold_hashes" / f"{dataset}.jsonl", rows)
