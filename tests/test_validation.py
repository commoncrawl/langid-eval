"""Tests for LangIdEval input validation."""

import pytest
from langid_eval import LangIdEval


def test_different_lengths_golds_preds_raises():
    """Mismatched golds/preds lengths raise."""
    golds = ["en", "en", "es", "ar", "zh", "fr", "fr"]
    preds = ["en-GB", "fr", "es-MX", "arb", "cmn"]
    with pytest.raises(ValueError, match="same length"):
        LangIdEval(golds, preds)


def test_max_tag_distance_over_20_raises():
    """max_tag_distance of 20 or more raises."""
    golds = ["en", "en", "es", "ar", "zh"]
    preds = ["en-GB", "fr", "es-MX", "arb", "cmn"]
    with pytest.raises(ValueError, match="must be less than 20"):
        LangIdEval(golds, preds, max_tag_distance=20)
