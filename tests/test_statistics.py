import pytest
from langid_eval import LangIdEval

# @pytest.fixture
# def inputs_dict() -> dict:
#     d = {'golds': ["en", "en", "es", "ar", "zh", "fr", "fr"],
#          'preds': ["en-GB", "fr", "es-MX", "arb", "cmn", "fr", "fra"]}
#     return d

@pytest.fixture
def example_langid_eval():
    inputs_dict = {'golds': ["en", "en", "es", "ar", "zh", "fr", "fr"],
             'preds': ["en-GB", "fr", "es-MX", "arb", "cmn", "fr", "fra"]}
    lideval = LangIdEval(
        inputs_dict["golds"],
        inputs_dict["preds"],
        ignore_script=True,
        max_tag_distance=3)
    return lideval


def test_precision_example(example_langid_eval):
    lideval = example_langid_eval
    assert lideval.precision() == pytest.approx(8/15)

def test_recall_example(example_langid_eval):
    lideval = example_langid_eval
    assert lideval.recall() == pytest.approx(0.6)

def test_f1_example(example_langid_eval):
    lideval = example_langid_eval
    assert lideval.f1() == pytest.approx(14/25)

def test_fpr_example(example_langid_eval):
    lideval = example_langid_eval
    assert lideval.fpr() == pytest.approx(0.04)

@pytest.mark.parametrize(
        "av_name, av_value",
        [
            ("weighted", 18/35),
            ("micro", 2/3),
            ("macro", 14/25),
        ]
)

def test_different_averages(example_langid_eval, av_name, av_value):
    lideval = example_langid_eval
    assert example_langid_eval.f1(average=av_name) == pytest.approx(av_value)


def test_report_includes_all_classes_and_averages(example_langid_eval):
    lideval = example_langid_eval
    expected_keys = [
        'ar', 'en', 'es', 'fr', 'zh', 'macro avg', 'micro avg', 'weighted avg'
        ]
    assert list(lideval.classification_report(output_dict=True).keys()) == expected_keys

def test_same_pairs_in_different_order_gives_same_results():
    pass

