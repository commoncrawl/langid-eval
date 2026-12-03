import pytest
from langid_eval import LangIdEval


def test_different_lengths_golds_preds_raises():
    golds = ["en", "en", "es", "ar", "zh", "fr", "fr"]
    preds = ["en-GB", "fr", "es-MX", "arb", "cmn"]
    # match, because zip(strict=True) would raise an unrelated ValueError too
    with pytest.raises(ValueError, match="same length"):
        LangIdEval(golds, preds)

def test_max_tag_distance_over_20_raises():
    # equal lengths, so only the distance can be invalid
    golds = ["en", "en", "es", "ar", "zh"]
    preds = ["en-GB", "fr", "es-MX", "arb", "cmn"]
    with pytest.raises(ValueError, match="must be less than 20"):
        LangIdEval(golds, preds, max_tag_distance=20)
