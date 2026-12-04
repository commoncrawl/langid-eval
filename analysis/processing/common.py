"""Paths and helpers shared by match_golds.py and fill_golds.py."""

import hashlib
import json
import sys
from pathlib import Path

from langcodes import Language, LanguageTagError

# analysis/data by default, or another folder given on the command line
DEFAULT_DATA_DIR = Path(__file__).parents[1] / "data"
DATA_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DATA_DIR
GOLDS_DIR = DATA_DIR / "golds"
RAW_DIR = DATA_DIR / "commonlid-raw"
MODELS = ["cld2", "funlangid", "GlotLID", "OpenLID-v2"]

# commonlid dataset id -> name of the original .gold and .text files
GOLD_FILES = {
    "flores_dev": "flores_plus_dev",
    "udhr": "udhr_lid",
    "smolsent_300": "smol",
    "bibles_300": "bible",
    "social_media_300": "twitter",
    "commonlid": "commonlid",
}


def text_hash(text: str) -> str:
    """Hash text as commonlid does: the first 16 hex characters of SHA-256."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def read_lines(path: Path) -> list[str]:
    """Read a text file's lines without their final newline."""
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]


def read_jsonl(path: Path) -> list[dict]:
    """Read a JSON Lines file."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    """Write rows to a new JSON Lines file. If the file exists, skip it."""
    path.parent.mkdir(exist_ok=True)
    try:
        with open(path, "x", encoding="utf-8") as f:  # "x" never overwrites
            f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        print(f"    wrote {path}")
    except FileExistsError:
        print(f"    skipped: {path} already exists")


def load_commonlid(dataset: str) -> tuple[list[str], list[str | None]]:
    """Return commonlid's text hashes and gold labels for a dataset, in idx order.

    Also checks that all four models' outputs have the same texts in the same order.
    """
    hashes, golds = None, None
    for model in MODELS:
        rows = read_jsonl(RAW_DIR / dataset / model / "predictions.jsonl")
        model_hashes = [r["text_hash"] for r in rows]
        if hashes is None:
            hashes, golds = model_hashes, [r["gold"] for r in rows]
        assert model_hashes == hashes, f"{dataset}: {model} has a different text order"
    return hashes, golds


def language(label: str | None) -> str | None:
    """Return a label's normalised language, e.g. 'zh' for both 'cmn' and 'zho_Hant'.

    Anything after the script (such as a glottocode) is ignored.
    """
    if label is None:
        return None
    try:
        return Language.get("_".join(label.replace("-", "_").split("_")[:2])).language
    except LanguageTagError:
        return None


def same_language(a: str | None, b: str | None) -> bool:
    """Check whether two labels are the same language, ignoring script and region.

    tag_match isn't used: at distance 0 it doesn't match e.g. 'cjs' and 'cjs_Cyrl'
    (checklist task 1.6).
    """
    lang_a = language(a)
    return lang_a is not None and lang_a == language(b)
