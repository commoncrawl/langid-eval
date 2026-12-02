import pytest
from langid_eval.evaluator import tag_match

def test_different_schemes_match():
    # with no locale, different schemes should match exactly
    assert tag_match("spa", "es", ignore_script=True, max_tag_distance=0)
    assert tag_match("en", "eng", ignore_script=True, max_tag_distance=0)
    assert tag_match("gd", "gla", ignore_script=True, max_tag_distance=0)

def test_regional_variants_match():
    # different locales should have a tag distance <= 5
    assert tag_match("en-GB", "en", ignore_script=True, max_tag_distance=5)
    assert not tag_match("en-GB", "en", ignore_script=True, max_tag_distance=0)
    assert tag_match("es-MX", "es-AR", ignore_script=True, max_tag_distance=5)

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
        ("und", "uni", False, False),
        ("uni", "und", False, False),
        ("und-Latn", "en", False, False),
    ],
)
def test_und_matching(desired, available, ignore_script, max_tag_distance, expected):
    assert tag_match(desired, available, ignore_script, max_tag_distance) == expected


@pytest.mark.parametrize("max_tag_distance", [5, 10, 15, 19])
@pytest.mark.parametrize("ignore_script", [True, False])
@pytest.mark.parametrize(
    "desired, available",
    [
        ("eu", "eu"),
        ("arz", "ar"),
        ("zho_Hant", "zho_Hans"),
        ("bos_Latn", "srp_Cyrl"),
        ("bos", "srp"),
    ],
)
def test_matching_is_symmetric(desired, available, ignore_script, max_tag_distance):
    # the match shouldn't depend on the order of the arguments
    forward = tag_match(desired, available, ignore_script, max_tag_distance) 
    backward = tag_match(available, desired, ignore_script, max_tag_distance)
    assert forward == backward

def test_threshold_boundaries():
