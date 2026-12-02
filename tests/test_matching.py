from langid_eval.evaluator import tag_match

def test_different_schemes_match():
    assert tag_match("spa", "es", ignore_script=True, max_tag_distance=0)
    assert tag_match("en", "eng", ignore_script=True, max_tag_distance=0)