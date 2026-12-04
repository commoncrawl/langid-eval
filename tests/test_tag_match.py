"""Tests for tag_match."""

import pytest
from langid_eval.evaluator import tag_match
from langid_eval import LangIdEval


@pytest.mark.parametrize(
    "desired, available, max_tag_distance, expected",
    [
        # 0: equivalent codes after normalisation
        ("en", "eng", 0, True),
        ("es", "spa", 0, True),
        ("eng_Latn", "en", 0, True),
        # 5 (default): regional differences
        ("en-GB", "en-US", 5, True),
        ("es-MX", "es-AR", 5, True),
        # ...but not at 0
        ("en-GB", "en-US", 0, False),
        ("es-MX", "es-AR", 0, False),
        # 10-15: individual language to macrolanguage
        ("arz", "ar", 15, True),
        ("arz", "ar", 5, False),
        # different languages never match
        ("en", "fr", 19, False),
        ("eu", "es", 19, False),
        ("zxx", "en", 19, False),
    ],
)
def test_known_pairs(desired, available, max_tag_distance, expected):
    """Check pairs from the README."""
    assert tag_match(desired, available, True, max_tag_distance) == expected


@pytest.mark.parametrize("max_tag_distance", [0, 19])
@pytest.mark.parametrize(
    "desired, available, ignore_script, expected",
    [
        # ignore_script=True: any 'und' matches any 'und'
        ("und", "und", True, True),
        ("und", "und-Latn", True, True),
        ("und-Latn", "und-Latn", True, True),
        ("und-Latn", "und-Cyrl", True, True),
        ("und", "en", True, False),
        ("en", "und", True, False),
        ("und-Latn", "en", True, False),
        # ignore_script=False: scripts must be identical
        ("und", "und", False, True),
        ("und", "und-Latn", False, False),
        ("und-Latn", "und-Latn", False, True),
        ("und-Latn", "und-Cyrl", False, False),
        ("und", "gd", False, False),
        ("gd", "und", False, False),
        ("und-Latn", "gd", False, False),
    ],
)
def test_und_matching(desired, available, ignore_script, max_tag_distance, expected):
    """Check und handling."""
    assert tag_match(desired, available, ignore_script, max_tag_distance) == expected


@pytest.mark.parametrize("max_tag_distance", [5, 10, 15, 19])
@pytest.mark.parametrize("ignore_script", [True, False])
@pytest.mark.parametrize(
    "desired, available",
    [
        ("eu", "es"),
        ("arz", "ar"),
        ("zho_Hant", "zho_Hans"),
        ("bos_Latn", "srp_Cyrl"),
        ("bos", "srp"),
    ],
)
def test_matching_is_symmetric(desired, available, ignore_script, max_tag_distance):
    """Argument order doesn't affect the match."""
    forward = tag_match(desired, available, ignore_script, max_tag_distance)
    backward = tag_match(available, desired, ignore_script, max_tag_distance)
    assert forward == backward


@pytest.mark.parametrize(
    "desired, available, ignore_script, expected",
    [
        # same language, different explicit scripts
        ("sr-Latn", "sr-Cyrl", True, True),
        ("sr-Latn", "sr-Cyrl", False, False),
        ("zh-Hans", "zh-Hant", True, True),
        ("zh-Hans", "zh-Hant", False, False),  # locale difference
        ("ar-Latn", "ar-Arab", True, True),
        ("ar-Latn", "ar-Arab", False, False),
        # implied script same as explicit
        ("sr", "sr-Cyrl", True, True),
        ("sr", "sr-Cyrl", False, True),
        # implied script differs from explicit
        ("sr", "sr-Latn", True, True),
        ("sr", "sr-Latn", False, False),
    ],
)
def test_ignore_script_when_required(desired, available, ignore_script, expected):
    """Check the ignore_script flag."""
    assert tag_match(desired, available, ignore_script, 5) == expected


@pytest.mark.parametrize(
    "desired, available",
    [
        ("cjs", "cjs_Cyrl"),
        ("cmn", "cmn_Hant"),
        ("zho", "zho_Hant"),
        ("azb", "azb_Arab"),
        ("pbt", "pbt_Arab"),
    ],
)
def test_pairs_should_match_when_ignore_script_is_true(desired, available):
    """Check that ignore script works with specified non-default scripts."""
    assert tag_match(desired, available, ignore_script=True, max_tag_distance=0)


def test_closest_match_assigns_false_positive_correctly():
    """Check that _closest_match assigns the false positive to the correct label."""
    golds = ["cmn_Hant", "zh", "en"]
    preds = ["cmn_Hant", "zh", "cmn"]
    # ignoring script, so pred 'cmn' should be closest to gold 'cmn_Hant'
    lideval = LangIdEval(golds, preds, ignore_script=True, max_tag_distance=0)
    assert lideval.stats_lookup["cmn_Hant"].false_positive_count == 1
    assert lideval.stats_lookup["zh"].false_positive_count == 0
