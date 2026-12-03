"""Tuneable fuzzy matching for evaluating language identification."""

import argparse
from .language_stats import LangStats
from .evaluator import LangIdEval, tag_match

__all__ = ["LangStats", "LangIdEval", "tag_match"]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for `main`."""
    parser = argparse.ArgumentParser()
    parser.add_argument("golds_file", help="file containing gold labels, one per line")
    parser.add_argument(
        "preds_file", help="file containing predicted labels, one per line"
    )
    parser.add_argument(
        "--supported_langs_file",
        "-s",
        help="file listing the labels that the evaluated model supports, one per line",
    )
    parser.add_argument(
        "--max_tag_distance",
        type=int,
        default=5,
        help="maximum tag distance for a match, must be less than 20 (default: 5)",
    )
    parser.add_argument(
        "--match_script",
        action="store_true",
        help="take script into account when matching (default: script is ignored)",
    )
    return parser.parse_args()


def main() -> None:
    """Print a report for fuzzy evaluation of language identification predictions.

    This is intended as an example of usage. See README for further information.
    Reads these command-line arguments:

    - `golds_file`: path to file containing gold language labels, one per line.
    - `preds_file`: path to file containing predicted language labels, one per
      line.
    - `--supported_langs_file`, `-s` (optional): path to file of language
      labels supported by the LID model, one per line. Results are filtered
      to these languages.
    - `--max_tag_distance` (optional): maximum tag distance for a match.
      Must be less than 20. Defaults to 5.
    - `--match_script` (optional): take script into account when matching.
      Without this flag, script is ignored.
    """
    args = parse_args()
    with open(args.golds_file) as f, open(args.preds_file) as g:
        golds = [x.strip() for x in f.readlines()]
        preds = [x.strip() for x in g.readlines()]
    assert len(golds) == len(preds)
    supported_list = []
    if args.supported_langs_file:
        with open(args.supported_langs_file) as f:
            supported_list = [x.strip() for x in f.readlines()]
    lideval = LangIdEval(
        golds,
        preds,
        ignore_script=not args.match_script,
        max_tag_distance=args.max_tag_distance,
        supported_languages=supported_list,
    )
    print(
        lideval.classification_report(
            supported_languages_only=bool(args.supported_langs_file)
        )
    )


if __name__ == "__main__":
    main()
