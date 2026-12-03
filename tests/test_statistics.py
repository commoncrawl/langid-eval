"""Tests for LangIdEval metrics."""

import pytest
from langid_eval import LangIdEval


@pytest.fixture
def example_langid_eval():
    """Small mixed example with a supported-language subset."""
    inputs_dict = {
        "golds": ["en", "en", "es", "ar", "zh", "fr", "fr", "es"],
        "preds": ["en-GB", "fr", "es-MX", "arb", "cmn", "fr", "fra", "fr"],
    }
    lideval = LangIdEval(
        inputs_dict["golds"],
        inputs_dict["preds"],
        ignore_script=True,
        max_tag_distance=3,
        # fra and cmn test fuzzy matching; de isn't in the golds;
        # en and ar items are dropped, taking the en->fr false positive with them,
        # while the es->fr false positive survives
        supported_languages=["fra", "cmn", "es", "de"],
    )
    return lideval


# supported_only=False uses all 8 items; True uses the 5 with supported golds
SUBSET_IDS = ["all", "supported"]


@pytest.mark.parametrize(
    "supported_only, expected", [(False, 1 / 2), (True, 5 / 9)], ids=SUBSET_IDS
)
def test_precision_example(example_langid_eval, supported_only, expected):
    """Check precision."""
    lideval = example_langid_eval
    result = lideval.precision(supported_languages_only=supported_only)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "supported_only, expected", [(False, 3 / 5), (True, 2 / 3)], ids=SUBSET_IDS
)
def test_recall_example(example_langid_eval, supported_only, expected):
    """Check recall."""
    lideval = example_langid_eval
    result = lideval.recall(supported_languages_only=supported_only)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "supported_only, expected", [(False, 8 / 15), (True, 3 / 5)], ids=SUBSET_IDS
)
def test_f1_example(example_langid_eval, supported_only, expected):
    """Check F1."""
    lideval = example_langid_eval
    result = lideval.f1(supported_languages_only=supported_only)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "supported_only, expected", [(False, 1 / 15), (True, 1 / 9)], ids=SUBSET_IDS
)
def test_fpr_example(example_langid_eval, supported_only, expected):
    """Check false positive rate."""
    lideval = example_langid_eval
    result = lideval.fpr(supported_languages_only=supported_only)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "supported_only, av_name, av_value",
    [
        (False, "weighted", 5 / 12),
        (False, "micro", 4 / 7),
        (False, "macro", 8 / 15),
        (True, "weighted", 13 / 25),
        (True, "micro", 2 / 3),
        (True, "macro", 3 / 5),
    ],
    ids=[
        f"{subset}-{av}"
        for subset in SUBSET_IDS
        for av in ["weighted", "micro", "macro"]
    ],
)
def test_different_averages(example_langid_eval, supported_only, av_name, av_value):
    """Check F1 under each averaging method."""
    result = example_langid_eval.f1(
        average=av_name, supported_languages_only=supported_only
    )
    assert result == pytest.approx(av_value)


@pytest.mark.parametrize(
    "supported_only, expected", [(False, 1 / 2), (True, 2 / 3)], ids=SUBSET_IDS
)
def test_filtering_drops_false_positives_from_unsupported_items(
    example_langid_eval, supported_only, expected
):
    """Unsupported items' false positives are filtered out."""
    # fr gets false positives from the en and es items; only the es one
    # survives filtering, because en isn't supported
    result = example_langid_eval.precision(
        by_class=True, supported_languages_only=supported_only
    )
    assert result["fr"] == pytest.approx(expected)


def test_wrong_pred_is_not_false_positive_for_its_own_gold():
    """A wrong pred is not a false positive for its own gold."""
    # sr-Cyrl doesn't match sr-Latn when scripts count, but langcodes puts them
    # within tag distance 5, so the wrong pred must not be charged back to sr-Latn
    lideval = LangIdEval(
        ["sr-Latn", "en"],
        ["sr-Cyrl", "en"],
        ignore_script=False,
        max_tag_distance=5,
    )
    sr_stats = lideval.stats_lookup["sr-Latn"]
    assert sr_stats.false_negative_count == 1
    assert sr_stats.false_positive_count == 0


def test_script_mismatch_does_not_affect_false_positives_for_later_items():
    """A script mismatch does not leak into later items."""
    # the first item has a script mismatch; the second is a genuine
    # false positive for sr-Latn and must still be attributed to it
    lideval = LangIdEval(
        ["sr-Latn", "en"],
        ["sr-Cyrl", "sr-Latn"],
        ignore_script=False,
        max_tag_distance=5,
    )
    assert lideval.stats_lookup["sr-Latn"].false_positive_count == 1
    assert lideval.stats_lookup["en"].false_positive_count == 0


@pytest.mark.parametrize(
    "supported_only, expected_classes",
    [(False, ["ar", "en", "es", "fr", "zh"]), (True, ["es", "fr", "zh"])],
    ids=SUBSET_IDS,
)
def test_report_includes_all_classes_and_averages(
    example_langid_eval, supported_only, expected_classes
):
    """Report lists every class plus the averages."""
    lideval = example_langid_eval
    expected_keys = expected_classes + ["macro avg", "micro avg", "weighted avg"]
    report = lideval.classification_report(
        supported_languages_only=supported_only, output_dict=True
    )
    assert list(report.keys()) == expected_keys


@pytest.mark.parametrize(
    "gold, supported, ignore_script, max_tag_distance, expected_kept",
    [
        # regional variant of a supported language is kept
        ("en-GB", "en", True, 5, True),
        # scripts must match when they count, as in tag_match
        ("sr-Latn", "sr-Cyrl", False, 5, False),
        ("sr-Latn", "sr-Cyrl", True, 5, True),
        # langcodes treats und-Latn as close to English, but tag_match doesn't
        ("en", "und-Latn", True, 15, False),
        # distance is taken in both directions, as in tag_match
        ("arb", "arz", True, 10, True),
        ("de", "gsw", True, 10, True),
        # und matches und
        ("und", "und", True, 0, True),
    ],
)
def test_supported_filter_agrees_with_tag_match(
    gold, supported, ignore_script, max_tag_distance, expected_kept
):
    """Supported-language filter matches tag_match."""
    # "fr" is padding so the filtered lookup is never empty
    lideval = LangIdEval(
        [gold, "fr"],
        [gold, "fr"],
        ignore_script=ignore_script,
        max_tag_distance=max_tag_distance,
        supported_languages=[supported, "fr"],
    )
    assert (gold in lideval.supported_stats_lookup) == expected_kept


def test_supported_only_with_no_supported_golds_raises():
    """No supported golds raises ValueError."""
    # construction is inside the block so the error can be raised either
    # when building the filtered lookup or when asking for a metric;
    # match is needed because StatisticsError (from fmean) is a ValueError too
    with pytest.raises(ValueError, match="supported"):
        lideval = LangIdEval(["en"], ["en"], supported_languages=["fr"])
        lideval.precision(supported_languages_only=True)


def test_unattributed_counts_wrong_preds_with_no_false_positive():
    """A wrong pred close to no gold label is counted as unattributed."""
    # ja is not close to any gold label, so no class gets the false positive
    lideval = LangIdEval(["en", "en"], ["en", "ja"])
    assert lideval.stats_lookup["en"].unattributed_count == 1


def test_attributed_wrong_pred_is_not_unattributed():
    """A wrong pred that becomes a false positive is not unattributed."""
    # fr is a gold label, so the wrong fr pred is a false positive for fr
    lideval = LangIdEval(["en", "fr"], ["fr", "fr"])
    assert lideval.stats_lookup["en"].unattributed_count == 0
    assert lideval.stats_lookup["fr"].false_positive_count == 1
