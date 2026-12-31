import marimo

__generated_with = "0.25.2"
app = marimo.App()

with app.setup:
    # Initialization code that runs before all other cells
    import marimo as mo
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator, AutoMinorLocator, PercentFormatter
    from pathlib import Path
    import pandas as pd
    from langcodes import Language
    from langid_eval import LangIdEval, tag_match

    DATASETS = {
        "flores_dev": "FLORES+",
        "smolsent_300": "SmolSent",
        "udhr": "UDHR-LID",
        "bibles_300": "Bibles",
        "social_media_300": "Social Media",
        "commonlid": "CommonLID",
    }
    MODELS = {
        "cld2": "CLD2",
        "funlangid": "FUN-LangID",
        "GlotLID": "GlotLID",
        "OpenLID-v2": "OpenLID-v2",
    }


@app.cell
def _():
    mo.md(r"""
    # langid-eval

    This notebook replicates the analysis in the paper.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Set up
    We use the CommonLID-eval library to obtain the the raw predictions for all models as well as the converted gold labels used in the original paper (see section 5.4 of Ortiz Suarez et al. (2026) for the conversion process).

    ```bash
    uvx --python 3.13 --from "git+https://github.com/commoncrawl/commonlid-eval@ad3a0b474787f61c75f6a705ace8a3bd5ea594c8" commonlid run \
      --model cld2 --model funlangid --model GlotLID --model OpenLID-v2 \
      --dataset flores_dev --dataset smolsent_300 --dataset udhr \
      --dataset bibles_300 --dataset social_media_300 --dataset commonlid \
      --output-dir analysis/data/commonlid-raw
    ```

    We obtain the unconverted gold labels from the original datasts.

    ### Models

    All four models are run with their default settings.

    - FUN-LangID
    - GlotLID
    - CLD2
    - OpenLID-v2

    FUN-LangID and CLD2 can return `und` in the case that no language reaches their default score threshold, whereas GlotLID and OpenLID-v2 default to always returning a predicted language. See Appendix D of Ortiz Suarez et al. (2026) for further information on the models.

    ### Test sets

    - Bibles
    - UDHR-LID
    - FLORES+
    - CommonLID
    - SmolSent
    - Social Media

    See Appendix F of Ortiz Suarez et al. (2026) for further information on the test sets.
    """)
    return


@app.cell
def _():
    # load evaluation data from commonlid-eval
    RAW_DIR = Path("data/commonlid-raw")
    _columns = ["idx", "text_hash", "correct", "pred", "pred_raw", "gold"]
    _frames = []
    for path in sorted(RAW_DIR.glob("*/*/predictions.jsonl")):
        _df = pd.read_json(path, lines=True, dtype=False)[_columns]
        _df["dataset"] = path.parts[-3]  # e.g. bibles_300
        _df["model"] = path.parts[-2]  # e.g. cld2
        _frames.append(_df)
    raw_eval_data = pd.concat(_frames, ignore_index=True)

    # join original, unprocessed gold labels (obtained from original datasets) to commonlid-eval
    gold = pd.concat(
        pd.read_json(_p, lines=True, dtype=False).assign(dataset=_p.stem)
        for _p in Path("data/gold_full").glob("*.jsonl")
    )
    _n_before = len(raw_eval_data)
    raw_eval_data = raw_eval_data.merge(
        gold[["dataset", "idx", "gold"]],
        on=["dataset", "idx"],
        suffixes=("", "_raw"),
        validate="many_to_one",
    )
    assert len(raw_eval_data) == _n_before, "rows lost in merge"
    return (raw_eval_data,)


@app.cell
def _(raw_eval_data):
    # remove fasttext prefix from raw predictions
    raw_eval_data["pred_raw"] = raw_eval_data["pred_raw"].str.removeprefix("__label__")
    # pandas mistook `nan` (Min Nan Chinese) for `NaN` (not a number) - fix gold labels
    raw_eval_data.loc[raw_eval_data["gold_raw"].str.startswith("nan"), "gold"] = "nan"

    # CLD2 `und` is expressed either as 'un' or 'xx-'
    raw_eval_data.loc[
        (raw_eval_data["pred_raw"] == "un")
        | (raw_eval_data["pred_raw"].str.startswith("xx-")),
        "pred",
    ] = "und"
    # commonlid eval converts undefined predictions to NaN, convert back
    raw_eval_data.loc[raw_eval_data["pred_raw"].isna(), "pred_raw"] = "und"
    # sometimes `und` is not copied to pred
    raw_eval_data.loc[raw_eval_data["pred_raw"] == "und", "pred"] = "und"

    # why are there still NaN predictions?
    _remaining_nan_counts = raw_eval_data[raw_eval_data["pred"].isna()][
        ["model", "pred", "pred_raw"]
    ].value_counts(dropna=False)
    if len(_remaining_nan_counts):
        print("Among the predictions where the raw label is NaN...")
        for (_model, _pred, _pred_raw), _n in _remaining_nan_counts.items():
            print(
                f"\t- {_n} raw predictions of {Language.get(_pred_raw).display_name()} ({_pred_raw}, {_model})."
            )
        print(
            "All of these labels will be replaced with `und`, to match what the original paper did."
        )

    raw_eval_data.loc[raw_eval_data["pred"].isna(), "pred"] = "und"
    assert len(raw_eval_data.loc[raw_eval_data["pred"].isna()]) == 0, (
        "still NaNs left in pred"
    )
    return


@app.cell
def _(raw_eval_data):
    raw_eval_data.sample(10)  # it is meet and right to look at the data
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Macro-averaged F1 for each model over unfiltered test sets

    - Using the original match data from Ortiz Suarez et al. (2026)
    - Using langid_eval with max_tag_distance = 0
    - Using langid_eval with max_tag_distance = 5

    Each macroaverage should be accompanied by the number of classes used to compute it.
    """)
    return


@app.cell
def _():
    # functions to calculate F1 from original results and using langid-eval to calculate directly from (gold, preds) lists
    # then a function to put the results into a table for LaTeX export

    def calc_f1_os(df):
        """Calculates the macroaverage F1 score manually for a (dataset, model) group."""
        gold_langs = df["gold"].value_counts().index
        tp = df.loc[df["correct"], "gold"].value_counts()  # counted by gold
        fp = df.loc[~df["correct"], "pred"].value_counts()  # counted by pred
        fn = df.loc[~df["correct"], "gold"].value_counts()  # counted by gold
        # line up entries and add zeros for missing counts
        tp, fp, fn = (s.reindex(gold_langs, fill_value=0) for s in (tp, fp, fn))
        f1 = 2 * tp / (2 * tp + fp + fn)
        return pd.Series({"f1": f1.mean(), "n_classes": len(f1)})

    def calc_f1_langid_eval(df, max_tag_distance):
        """Calculates the macroaverage F1 score using langid_eval for a (dataset, model) group."""
        e = LangIdEval(
            df["gold_raw"],
            df["pred_raw"],
            max_tag_distance=max_tag_distance,
        )
        return pd.Series({"f1": e.f1(), "n_classes": len(e.stats_lookup)})

    def build_combined_f1_table(my_results, og_results):
        """Build a table comparing my results' F1 with the original results."""
        _me = (my_results["f1"] * 100).unstack()
        _og = (og_results["f1"] * 100).unstack()

        # two column levels: dataset on top, F1/diff underneath
        # # f1 table with diffs
        # f1_table = (
        #     pd.concat({"F1": _me, "diff": _me - _og}, axis=1)
        #     .swaplevel(axis=1)[DATASETS.keys()]
        #     .loc[MODELS.keys()]
        #     .round(1)
        # )

        # f1 table with raw values
        f1_table = (
            pd.concat({"F1_ours": _me, "F1_og": _og}, axis=1)
            .swaplevel(axis=1)[DATASETS.keys()]
            .loc[MODELS.keys()]
            .round(1)
        )

        print("for latex export...\n")
        # count classes used to calculate macroaverage
        _n_me = my_results["n_classes"].unstack()
        _n_og = og_results["n_classes"].unstack()
        assert (_n_me.nunique() == 1).all(), "langid-eval counts differ between models"
        assert (_n_og.nunique() == 1).all(), "original counts differ between models"
        _cells = []
        for _d in DATASETS.keys():
            _me, _og = int(_n_me[_d].iloc[0]), int(_n_og[_d].iloc[0])
            _text = f"{_me} langs." if _me == _og else f"{_me}/{_og} langs."
            _cells.append(f"& \\multicolumn{{2}}{{c}}{{{_text}}}")
        print(" ".join(_cells) + " \\\\\n")

        for _model, _row in f1_table.iterrows():
            _cells = " & ".join(f"{_v:.1f}" for _v in _row)
            print(f"{MODELS[_model]} & {_cells} \\\\")

        return f1_table

    return build_combined_f1_table, calc_f1_langid_eval, calc_f1_os


@app.cell
def _(calc_f1_os, raw_eval_data):
    # want statistics for each (model, dataset) combination
    groups = raw_eval_data.groupby(["model", "dataset"])

    # f1 results based on original match decisions
    os_f1_results = groups.apply(calc_f1_os)
    os_f1_results
    return groups, os_f1_results


@app.cell
def _(build_combined_f1_table, calc_f1_langid_eval, groups, os_f1_results):
    # build combined F1 table for original results and those with max_tag_distance=5
    langid_eval_mtd_5_f1_results = groups.apply(calc_f1_langid_eval, max_tag_distance=5)
    build_combined_f1_table(langid_eval_mtd_5_f1_results, os_f1_results)
    return


@app.cell
def _(raw_eval_data):
    # find what new labels in CommonLID match for OpenLID-v2
    _openlid_og_misses = raw_eval_data.loc[
        (raw_eval_data["model"] == "OpenLID-v2")
        & (~raw_eval_data["correct"])
        & (raw_eval_data["dataset"] == "commonlid"),
        ["correct", "pred", "pred_raw", "gold", "gold_raw"],
    ]
    _openlid_og_misses["lideval_match"] = _openlid_og_misses.apply(
        lambda row: tag_match(
            row["gold_raw"], row["pred_raw"], ignore_script=True, max_tag_distance=5
        ),
        axis=1,
    )
    _openlid_og_misses[_openlid_og_misses["lideval_match"]][
        ["gold_raw", "pred_raw"]
    ].value_counts()
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    - The scores calculated using `langid-eval` and from the original analysis rank the models the same, but some scores differ significantly.
    - Mostly the scores calculated using `langid-eval` are higher because the tool finds matches missed by the manual mapping in the original analysis. Looking at the largest increase (OpenLID-v2 on CommonLID, 12.0 points), the top 5 gold/pred pairs that match under lideval are uzb/uzn_Latn, msa/zsm_Latn, fas/pes_Arab, ara/arb_Arab, zho/cmn_Hans. In each case, the gold is labelled at the macrolanguage level and the prediciton is the most prominent microlanguage in the family. In practice, models and classifiers make different decisions about the granularity at which they choose to match so the distinction in labels does not necessarily signify a difference in language. There are 14 gold/pred pairs overall which now match, all of which are due to this macro/micro language distinction.
    - The original analysis collapsed gold classes with different scripts into one class (e.g. the Bibles dataset contains 16 different scripts for Sanskirt). This means that the average is taken over fewer classes, making them not directly comparable.
    """)
    return


@app.cell
def _(build_combined_f1_table, calc_f1_langid_eval, groups, os_f1_results):
    # build combined F1 table for original results and those with max_tag_distance=0 (for appendix?)
    langid_eval_mtd_0_f1_results = groups.apply(calc_f1_langid_eval, max_tag_distance=0)
    build_combined_f1_table(langid_eval_mtd_0_f1_results, os_f1_results)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The differences in macro-average F1 monotonically increases when `max_tag_distance=5` compared to when `max_tag_distance=0`. This is as expected, since matches are more permissive. The differences however are small, showing there are few predictions on the borderline where fuzzy matching would make a large difference.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Macro-averaged F1 and FPR for each model over the "Core" languages in each dataset

    The original analysis intended to compare the models only on the set of languages that were covered by all models. This was to avoid testing models on languages on which they were not trained, meaning that they would necessarily score zero on these languages. The intention was to allow a fair head-to-head comparison where higher-coverage models were not advantaged solely because of their coverage.

    We repeat the analysis using the 76 languages that the Ortiz Suarez et al. (2026) defined as the "Core" set of languages. As part of this, we compare the impact on scores of their method which scores languages and then filters, with our method which filters languages and then scores.
    """)
    return


@app.cell(hide_code=True)
def _():
    # their 76 'core' languages: we obtain this from the original analysis using their gold labels
    CORE_76_LANGS = [
        "afr",
        "amh",
        "ben",
        "bos",
        "bul",
        "cat",
        "ceb",
        "ces",
        "cym",
        "deu",
        "ell",
        "eng",
        "epo",
        "eus",
        "fin",
        "fra",
        "gla",
        "gle",
        "glg",
        "guj",
        "hat",
        "hau",
        "hin",
        "hrv",
        "hun",
        "hye",
        "ibo",
        "ind",
        "isl",
        "ita",
        "jav",
        "jpn",
        "kan",
        "kat",
        "kaz",
        "khm",
        "kir",
        "kor",
        "lao",
        "lit",
        "ltz",
        "mal",
        "mar",
        "mkd",
        "mlt",
        "mri",
        "mya",
        "nld",
        "nya",
        "pan",
        "pol",
        "por",
        "ron",
        "rus",
        "sin",
        "slk",
        "slv",
        "smo",
        "sna",
        "som",
        "sot",
        "spa",
        "srp",
        "sun",
        "swe",
        "tam",
        "tel",
        "tgk",
        "tha",
        "tur",
        "ukr",
        "urd",
        "vie",
        "xho",
        "yor",
        "zul",
    ]
    assert len(CORE_76_LANGS) == 76, "core language set not equal to 76"
    return (CORE_76_LANGS,)


@app.cell
def _():
    mo.md(r"""
    ### Filter then score (`langid-eval` default)
    """)
    return


@app.function
def calc_filtered_stats_langid_eval(df, max_tag_distance, supported_languages):
    """Returns summary statistics using langid_eval for a (dataset, model) group, filtered to the supported languages."""
    e = LangIdEval(
        df["gold_raw"],
        df["pred_raw"],
        max_tag_distance=max_tag_distance,
        supported_languages=supported_languages,
    )
    results = {
        "macro_avg_f1": e.f1(supported_languages_only=True),
        "macro_avg_fpr": e.fpr(supported_languages_only=True),
        "total_support": len(e.supported_stats_lookup)
        if e.supported_stats_lookup
        else 0,
    }
    return pd.Series(results)


@app.cell
def _(CORE_76_LANGS, groups):
    # calculate for max_tag_distance = 5
    langid_eval_mtd_5_filtered_results = groups.apply(
        calc_filtered_stats_langid_eval,
        max_tag_distance=5,
        supported_languages=CORE_76_LANGS,
    )
    langid_eval_mtd_5_filtered_results.groupby("model").mean()
    return (langid_eval_mtd_5_filtered_results,)


@app.cell
def _(CORE_76_LANGS, groups):
    # calculate for max_tag_distance = 0
    langid_eval_mtd_0_filtered_results = groups.apply(
        calc_filtered_stats_langid_eval,
        max_tag_distance=0,
        supported_languages=CORE_76_LANGS,
    )
    langid_eval_mtd_0_filtered_results.groupby("model").mean()
    return (langid_eval_mtd_0_filtered_results,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Score then filter

    There was a mistake in the original calculation for false positive rate, so we recalculate the results.
    """)
    return


@app.function
# replicate analysis from Ortiz Suarez et al. (2026)
def calc_og_filtered_stats(df, supported_languages):
    """Calculate filtered statistics to replicate Ortiz Suarez et al. (2026)"""
    gold_langs = df["gold"].value_counts().index
    tp = df.loc[df["correct"], "gold"].value_counts()  # counted by gold
    fp = df["pred"][~df["correct"]].value_counts()  # counted by pred
    fn = df.loc[~df["correct"], "gold"].value_counts()  # counted by gold
    # average over gold languages only (not und), with 0 for missing counts
    tp, fp, fn = (s.reindex(gold_langs, fill_value=0) for s in (tp, fp, fn))
    tn = len(df) - tp - fp - fn  # remaining rows are true negatives
    f1 = 2 * tp / (2 * tp + fp + fn)
    fpr = fp / (fp + tn)

    lang_filter = gold_langs[gold_langs.isin(supported_languages)]
    return pd.Series(
        {
            "macro_avg_f1": f1[lang_filter].mean(),
            "macro_avg_fpr": fpr[lang_filter].mean(),
            "total_support": len(lang_filter),
        }
    )


@app.cell
def _(CORE_76_LANGS):
    def calc_score_then_filter_stats(df, max_tag_distance):
        """Returns summary statistics using langid_eval for a (dataset, model) group, scoring and then filtering."""

        e = LangIdEval(
            df["gold_raw"],
            df["pred_raw"],
            max_tag_distance=max_tag_distance,
        )

        # filter classification report dict just to supported languages using "_closest_tag_match"
        subset_report_dict = e.classification_report(output_dict=True)
        filtered_dict = dict()
        tag_cache = dict()  # needed for method
        fp_count = 0
        tn_count = 0

        for g in subset_report_dict:
            # check for a match...
            if not g.endswith("avg"):
                if e._closest_tag_match(g, CORE_76_LANGS, tag_cache):
                    filtered_dict[g] = subset_report_dict[
                        g
                    ]  # put stats in filtered dict
                    fp_count += e.stats_lookup[g].false_positive_count
                    tn_count += e.stats_lookup[g].true_negative_count

        # get macro-averages and totals from the filtered dict
        num_filtered_golds = len(filtered_dict)  # how many gold labels are left?
        macro_avg_precision = (
            sum([filtered_dict[g]["precision"] for g in filtered_dict])
            / num_filtered_golds
        )
        macro_avg_recall = (
            sum([filtered_dict[g]["recall"] for g in filtered_dict])
            / num_filtered_golds
        )
        macro_avg_f1 = (
            sum([filtered_dict[g]["f1-score"] for g in filtered_dict])
            / num_filtered_golds
        )
        macro_avg_fpr = (
            sum([filtered_dict[g]["fpr"] for g in filtered_dict]) / num_filtered_golds
        )
        total_support = sum([filtered_dict[g]["support"] for g in filtered_dict])

        d = {
            "macro_avg_f1": macro_avg_f1,
            "macro_avg_fpr": macro_avg_fpr,
            "num_filtered_gold_labels": num_filtered_golds,
            "macro_avg_precision": macro_avg_precision,
            "macro_avg_recall": macro_avg_recall,
            "fp_count": fp_count,
            "tn_count": tn_count,
            "total_support": total_support,
        }

        return pd.Series(d)

    return (calc_score_then_filter_stats,)


@app.cell
def _(CORE_76_LANGS, groups):
    og_filtered_results = groups.apply(
        calc_og_filtered_stats, supported_languages=CORE_76_LANGS
    )
    og_filtered_results
    return (og_filtered_results,)


@app.cell
def _(CORE_76_LANGS, calc_score_then_filter_stats, groups):
    score_then_filter_mtd5_results = groups.apply(
        calc_score_then_filter_stats,
        max_tag_distance=5,
        supported_languages=CORE_76_LANGS,
    )
    score_then_filter_mtd5_results.groupby("model").mean()
    return (score_then_filter_mtd5_results,)


@app.cell
def _(CORE_76_LANGS, calc_score_then_filter_stats, groups):
    score_then_filter_mtd0_results = groups.apply(
        calc_score_then_filter_stats,
        max_tag_distance=0,
        supported_languages=CORE_76_LANGS,
    )
    score_then_filter_mtd0_results
    return (score_then_filter_mtd0_results,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Replicate comparison table
    """)
    return


@app.cell
def _(
    langid_eval_mtd_5_filtered_results,
    og_filtered_results,
    score_then_filter_mtd5_results,
):
    # with max_tag_distance = 5
    _settings = {
        "fs": langid_eval_mtd_5_filtered_results,  # langid-eval, filter → score
        "sf": score_then_filter_mtd5_results,  # langid-eval, score → filter
        "os": og_filtered_results,  # Ortiz Suárez et al. match decisions
    }

    core_table = pd.concat(
        {
            _k: _v.groupby("model")[["macro_avg_f1", "macro_avg_fpr"]].mean()
            for _k, _v in _settings.items()
        },
        axis=1,
    ).loc[MODELS.keys()]

    for _model, _row in core_table.iterrows():
        _cells = []
        for _k in ["fs", "sf", "os"]:
            _cells.append(f"{_row[(_k, 'macro_avg_f1')] * 100:.1f}")
            _cells.append(f"{_row[(_k, 'macro_avg_fpr')] * 100:.3f}")
        print(f"{MODELS[_model]} & {' & '.join(_cells)} \\\\")
    return


@app.cell
def _(
    langid_eval_mtd_0_filtered_results,
    og_filtered_results,
    score_then_filter_mtd0_results,
):
    # with max_tag_distance = 0
    _settings = {
        "fs": langid_eval_mtd_0_filtered_results,  # langid-eval, filter → score
        "sf": score_then_filter_mtd0_results,  # langid-eval, score → filter
        "os": og_filtered_results,  # Ortiz Suárez et al. match decisions
    }

    core_table_0 = pd.concat(
        {
            _k: _v.groupby("model")[["macro_avg_f1", "macro_avg_fpr"]].mean()
            for _k, _v in _settings.items()
        },
        axis=1,
    ).loc[MODELS.keys()]

    for _model, _row in core_table_0.iterrows():
        _cells = []
        for _k in ["fs", "sf", "os"]:
            _cells.append(f"{_row[(_k, 'macro_avg_f1')] * 100:.1f}")
            _cells.append(f"{_row[(_k, 'macro_avg_fpr')] * 100:.3f}")
        print(f"{MODELS[_model]} & {' & '.join(_cells)} \\\\")

    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    #### What classes cause OpenLID-v2's F1 score to jump so much under filter then score?
    """)
    return


@app.cell
def _(CORE_76_LANGS, raw_eval_data):
    # compare class differences for filter then score versus score then filter
    openlid_grouped_data = raw_eval_data[raw_eval_data["model"]=="OpenLID-v2"].groupby(["dataset"])

    def filter_then_score_by_language(df, supported_languages, max_tag_distance=5):
        """Returns summary statistics by language using langid_eval for a dataset group, filtered to the supported languages."""
        e = LangIdEval(
            df["gold_raw"],
            df["pred_raw"],
            max_tag_distance=max_tag_distance,
            supported_languages=supported_languages,
        )
        return pd.DataFrame({
            "f1": pd.Series(e.f1(supported_languages_only=True, by_class=True)),
            "fpr": pd.Series(e.fpr(supported_languages_only=True, by_class=True)),
        })

    def score_then_filter_by_language(df, supported_languages, max_tag_distance=5):
        """Returns F1 and FPR per language using langid_eval, scoring first and then filtering."""
        e = LangIdEval(
            df["gold_raw"],
            df["pred_raw"],
            max_tag_distance=max_tag_distance,
        )
        report = e.classification_report(output_dict=True)
        tag_cache = {}

        # keep only gold labels that match a supported language
        rows = {
            g: {"f1": report[g]["f1-score"], "fpr": report[g]["fpr"]}
            for g in report
            if not g.endswith("avg")
            and e._closest_tag_match(g, supported_languages, tag_cache)
        }
        return pd.DataFrame.from_dict(rows, orient="index")

    openlid_filter_then_score_results = openlid_grouped_data.apply(filter_then_score_by_language, supported_languages=CORE_76_LANGS)
    openlid_score_then_filter_results = openlid_grouped_data.apply(score_then_filter_by_language, supported_languages=CORE_76_LANGS)
    return openlid_filter_then_score_results, openlid_score_then_filter_results


@app.cell
def _(openlid_filter_then_score_results, openlid_score_then_filter_results):
    openlid_filtered_cmp = openlid_filter_then_score_results.join(
        openlid_score_then_filter_results, lsuffix="_fs", rsuffix="_sf"
    )

    # what does the mean dataset difference look like? 
    openlid_filtered_cmp.groupby("dataset").mean()

    return (openlid_filtered_cmp,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    F1 scores for filter then score (`fs`) are higher than for score then filter (`sf`), markedly so for the highest coverage datasets (Bibles and UDHR). Recall:

    $$ F1 = \frac{2TP}{2TP + FP + FN} $$

    The counts of true positives and false negatives are not affected by the order of scoring and filtering. However, if scoring occurs before filtering, examples in languages outside of the core set can be counted as false positives against classes which are in the core languages. OpenLID-v2 covers a relatively small set of languages and is not set to return `und` as a prediction, therefore if it sees an example in a language it does not cover, it will often count as false positive for one of the languages it does cover. UDHR and Bibles have the largest number of languages outside of the core set, so the change in F1 is largest for these datasets.

    The effect on FPR is less straightforward. Recall:

    $$ FPR = \frac{FP}{FP+TN} $$

    If scoring occurs before filtering, the false positive count per class is higher as described above. However, the true negative count also rises, as it includes classes outside of the core languages as well. This means that the change in FPR can go in either direction, depending on the relative rises between the counts for FP and TN. In our results, FPR was lower when filtering then scoring for all datasets but social media.
    """)
    return


@app.cell
def _(openlid_filtered_cmp):
    # what language classes have the biggest change in F1?
    openlid_filtered_cmp["f1_diff"] = openlid_filtered_cmp["f1_fs"] - openlid_filtered_cmp["f1_sf"]
    openlid_filtered_cmp[["f1_diff", "f1_fs", "f1_sf"]].sort_values("f1_diff", ascending=False).head(10)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The language classes with the biggest changes are Yoruba, Hausa, Vietnamese, Shona, and Cebuano in the Bibles dataset. The false positive counts for each of these languages are affected by the model predicting that other examples in languages which aren't covered by the model are one of the languages it does cover.
    """)
    return


@app.cell
def _(raw_eval_data):
    # yoruba
    raw_eval_data[
        (raw_eval_data["model"]=="OpenLID-v2") 
        & raw_eval_data["dataset"].str.startswith("bible") 
        & (raw_eval_data["pred"].str.startswith("yor"))][["dataset", "model", "gold_raw", "pred_raw"]].value_counts()
    return


@app.cell
def _(raw_eval_data):
    # hausa
    raw_eval_data[
        (raw_eval_data["model"]=="OpenLID-v2") 
        & raw_eval_data["dataset"].str.startswith("bible") 
        & (raw_eval_data["pred"].str.startswith("hau"))][["dataset", "model", "gold_raw", "pred_raw"]].value_counts()
    return


@app.cell
def _(raw_eval_data):
    # vietnamese
    raw_eval_data[
        (raw_eval_data["model"]=="OpenLID-v2") 
        & raw_eval_data["dataset"].str.startswith("bible") 
        & (raw_eval_data["pred"].str.startswith("vie"))][["dataset", "model", "gold_raw", "pred_raw"]].value_counts()
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### How do the metrics change with `max_tag_distance`?

    The `max_tag_distance` hyper-parameter allows the user to tune the strictness of the match. To understand the impact of this hyper-parameter on reported metrics, we run a sweep over max_tag_distance values between 0 and 19.
    """)
    return


@app.function
@mo.persistent_cache
def sweep_one_group(gold, pred, max_tag_distances):
    """Runs langid-eval at each max_tag_distance for one (model, dataset) group."""
    rows = []
    for dist in max_tag_distances:
        e = LangIdEval(list(gold), list(pred), max_tag_distance=dist, ignore_script=True)
        stats = e.stats_lookup.values()
        rows.append({
            "max_tag_distance": dist,
            "num_gold_labels": len(e.stats_lookup),
            "macro_avg_f1": e.f1(),
            "macro_avg_fpr": e.fpr(),
            "fp_count": sum(s.false_positive_count for s in stats),
            "unattributed_count": sum(s.unattributed_count for s in stats),
            "total_support": sum(s.support for s in stats),
        })
    return pd.DataFrame(rows)


@app.cell
def _(raw_eval_data):
    MAX_TAG_DISTANCES = tuple(range(20))

    sweep_df = pd.concat(
        {
            (_model, _dataset): sweep_one_group(
                tuple(_g["gold_raw"]), tuple(_g["pred_raw"]), MAX_TAG_DISTANCES
            )
            for (_model, _dataset), _g in raw_eval_data.groupby(["model", "dataset"])
        },
        names=["model", "dataset", None],
    ).reset_index(level=[0, 1])

    sweep_df
    return (sweep_df,)


@app.cell
def _(sweep_df):
    _means = (
        sweep_df.groupby(["dataset", "max_tag_distance"])[["macro_avg_f1", "macro_avg_fpr"]]
        .mean()
        .sort_index()
    )
    # change from each dataset's value at distance 0
    _delta = _means.groupby(level="dataset").transform(lambda s: s - s.iloc[0])

    _COLOURS = ["#E69F00", "#56B4E9", "#009E73", "#000000", "#0072B2", "#D55E00"]  # Okabe–Ito, black instead of yellow
    _STYLES = ["-", "--", "-.", ":", "-", "--"]

    _fig, _axes = plt.subplots(2, 1, sharex=True, figsize=(3.3, 4))
    for _i, (_d, _g) in enumerate(_delta.groupby(level="dataset")):
        _x = _g.index.get_level_values("max_tag_distance")
        _kw = {"color": _COLOURS[_i], "linestyle": _STYLES[_i], "label": DATASETS[_d]}
        _axes[0].step(_x, _g["macro_avg_f1"] * 100, where="post", **_kw)
        _axes[1].step(_x, _g["macro_avg_fpr"] * 100, where="post", **_kw)
        # _axes[0].plot(_x, _g["macro_avg_f1"] * 100, **_kw)
        # _axes[1].plot(_x, _g["macro_avg_fpr"] * 100, **_kw)

    for _ax in _axes:
        _ax.axvline(5, linestyle=":", color="grey", linewidth=0.8)
    _axes[0].set_ylabel("Δ macro F1")
    _axes[1].set_ylabel("Δ macro FPR (%p)")
    _axes[1].set_xlabel("max_tag_distance")

    _axes[1].xaxis.set_major_locator(MultipleLocator(5))
    _axes[1].xaxis.set_minor_locator(MultipleLocator(1))

    # one shared legend below both plots
    _handles, _labels = _axes[0].get_legend_handles_labels()
    _fig.legend(_handles, _labels, loc="lower center", ncol=3, fontsize="small", frameon=False)
    _fig.tight_layout(rect=(0, 0.10, 1, 1))

    _fig
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    For all datasets, F1 increases monotonically with `max_tag_distance` as expected. The jumps in F1 at `max_tag_distance`=10 and `max_tag_distance`=14 are caused by Arabic languages and Malaysian/Indonesian now counting as matching respectively.

    Conversely, there is not a monotonic relationship between `max_tag_distance` and FPR. This is because changing the hyper-parameter has two concurrent, opposing effects. As `max_tag_distance`increases, more predictions match their own gold label rather than being counted as a false positive against another class, lowering the FPR. At the same time, more incorrect predictions are within match distance of some gold label and so are counted as a FP rather than being dropped, raising the FPR. The overall effect on the FPR varies by dataset, as seen in the figure.
    """)
    return


@app.cell
def _(raw_eval_data):
    from langid_eval.evaluator import min_tag_distance

    # every gold/pred pair, with counts, per model and dataset
    _pairs = (
        raw_eval_data.value_counts(["model", "dataset", "gold_raw", "pred_raw"])
        .reset_index(name="count")
    )

    # compute each distinct pair's distance only once
    _unique = _pairs[["gold_raw", "pred_raw"]].drop_duplicates()
    _unique = _unique[(_unique["gold_raw"] != "und") & (_unique["pred_raw"] != "und")]
    _unique["distance"] = [
        min_tag_distance(_g, _p, ignore_script=True) for _g, _p in zip(_unique["gold_raw"], _unique["pred_raw"])
    ]

    pair_distances = _pairs.merge(_unique, on=["gold_raw", "pred_raw"])

    # pairs that flip somewhere between 1 and 19
    flips = pair_distances[pair_distances["distance"].between(1, 19)]
    flips = flips.assign(
        gold_name=flips["gold_raw"].map(lambda c: Language.get(c).display_name()),
        pred_name=flips["pred_raw"].map(lambda c: Language.get(c).display_name()),
    )
    return (flips,)


@app.cell
def _(flips):
    # which pairs flip at each threshold?
    flips.sort_values("count", ascending=False).groupby("distance").head(3)
    return


@app.cell
def _(flips):
    # what causes the FPR spike in smolsent when max_tag_distance = 10? (Arabic)
    flips[(flips["dataset"]=="smolsent_300")].sort_values("distance")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### How many predictions are unattributed to a count?

    If a prediction is not correct (TP) and does not match with another gold class to count as a false positive, it is unattributed.
    """)
    return


@app.cell
def _(sweep_df):
    sweep_df.groupby(["dataset", "max_tag_distance"])["unattributed_count"].sum().unstack("dataset")
    return


@app.cell
def _(sweep_df):
    _totals = sweep_df.groupby(["dataset", "max_tag_distance"])[["unattributed_count", "total_support"]].sum()
    _share = (_totals["unattributed_count"] / _totals["total_support"] * 100).sort_index()

    _COLOURS = ["#E69F00", "#56B4E9", "#009E73", "#000000", "#0072B2", "#D55E00"]  # Okabe–Ito, black instead of yellow
    _STYLES = ["-", "--", "-.", ":", "-", "--"]

    _df = sweep_df.assign(
        unattributed_share=sweep_df["unattributed_count"] / sweep_df["total_support"]
    )

    with plt.rc_context({
        "font.size": 8,              # close to ACL caption size
        "axes.spines.top": False,    # remove the box's top and right edges
        "axes.spines.right": False,
    }):
        _fig, _axes = plt.subplots(2, 3, figsize=(6.3, 3.8), sharex=True)

        for _ax, (_dataset, _dataset_name) in zip(_axes.flat, DATASETS.items()):
            _sub = _df[_df["dataset"] == _dataset]
            for _i, (_model, _model_name) in enumerate(MODELS.items()):
                _m = _sub[_sub["model"] == _model].sort_values("max_tag_distance")
                _ax.step(
                    _m["max_tag_distance"], _m["unattributed_share"], where="post",
                    color=_COLOURS[_i], linestyle=_STYLES[_i], linewidth=1.2, label=_model_name,
                )
            _ax.set_title(_dataset_name, loc="left")
            _ax.axvline(5, linestyle=":", color="grey", linewidth=0.8)
            _ax.set_xlim(0, 19)
            _ax.xaxis.set_major_locator(MultipleLocator(5))
            _ax.xaxis.set_minor_locator(MultipleLocator(1))
            _ax.yaxis.set_minor_locator(AutoMinorLocator())
            _ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))

        for _ax in _axes[-1]:
            _ax.set_xlabel("max_tag_distance")
        for _ax in _axes[:, 0]:
            _ax.set_ylabel("Unattributed share")

        _handles, _labels = _axes[0, 0].get_legend_handles_labels()
        _fig.legend(_handles, _labels, loc="lower center", bbox_to_anchor=(0.5, 0),
                    ncol=4, frameon=False)
        _fig.tight_layout(rect=(0, 0.06, 1, 1))

    _fig
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The plots show that the number of unattributed labels is suprisingly high, meaning that an incorrect prediction does not count towards the false positive count. There are three drivers of this phenomenon:

    1) und predictions (signifying the language is unknown) would only count as a false positive if und were in the gold labels. CLD2 covers a small number of languages and often predicts und, meaning many of its predictions are unattributed.
    2) Models (especially high-coverage ones) can predict a language which is not similar to any language present in the dataset, and so they are not assigned as false positives for any class.
    3) Some predictions are close but not close enough to a gold label, so they match at higher max_tag_distance thresholds. This causes the step changes at 10 and 14 (e.g. bjn (Banjar), mfp (Makassar Malay), meo (Kedah Malay), ayl (Libyan Arabic) in CommonLID, qu (Quechua) and gn (Guarani) for CLD2 on Bibles).

    In essence, unattributed predictions are driven to a large extent by how closely the model's language coverage matches the benchmark. This is why OpenLID-v2 has no unattributed predictions for FLORES+: its labels were chosen to match those available in FLORES+.

    These results show that FPR, like other statistics, must be interpreted carefully. It does not measure how often the model is wrong, but rather how often it misattributes an example to another class. This means that models with high coverage, or which can predict und, can make mistaken predictions without increasing the FPR for the classes in the benchmark. Similarly, models whose coverage matches a particular benchmark can end up with higher FPRs, since every error can be assigned to the false positive count for a gold class.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Which predictions now match?
    """)
    return


@app.cell
def _(raw_eval_data):
    # CommonLID pairs that langid-eval matches but the original analysis didn't (tasks 2.8/2.9)

    def lang_name(tag):
        """Readable language name for a tag, or '?' if langcodes can't parse it."""
        try:
            return Language.get(tag).display_name()
        except Exception:
            return "?"

    # 1. every (gold, pred) pair the original analysis marked wrong, per model and dataset
    _wrong = raw_eval_data[~raw_eval_data["correct"]]
    _pairs = (
        _wrong.value_counts(["model", "dataset", "gold_raw", "pred_raw"])
        .reset_index(name="count")
    )

    # 2. langid-eval's decision for each distinct pair, computed once
    #    (distance 5 = Table 1 setting; distance 0 = normalisation only)
    _unique = _pairs[["gold_raw", "pred_raw"]].drop_duplicates()
    for _d in (5, 0):
        _unique[f"match_d{_d}"] = [
            tag_match(g, p, ignore_script=True, max_tag_distance=_d)
            for g, p in zip(_unique["gold_raw"], _unique["pred_raw"])
        ]

    newly_matched = _pairs.merge(_unique, on=["gold_raw", "pred_raw"])
    newly_matched = newly_matched[newly_matched["match_d5"]]

    # 3. overview for every dataset: how much of the gain is normalisation (distance 0)?
    _summary = (
        newly_matched
        .assign(d0_count=newly_matched["count"].where(newly_matched["match_d0"], 0))
        .groupby("dataset")[["count", "d0_count"]]
        .sum()
    )
    _summary["share_d0"] = (_summary["d0_count"] / _summary["count"]).round(3)

    # 4. CommonLID, pooled over models: top 50 for the manual check (task 2.9)
    _cl = newly_matched[newly_matched["dataset"] == "commonlid"]
    commonlid_new_matches = (
        _cl.groupby(["gold_raw", "pred_raw"])
        .agg(
            count=("count", "sum"),
            models=("model", lambda m: ", ".join(sorted(set(m)))),
            match_d0=("match_d0", "first"),
        )
        .reset_index()
        .sort_values("count", ascending=False)
        .head(50)
    )
    commonlid_new_matches["gold_name"] = commonlid_new_matches["gold_raw"].map(lang_name)
    commonlid_new_matches["pred_name"] = commonlid_new_matches["pred_raw"].map(lang_name)
    commonlid_new_matches["verdict"] = ""  # "granularity" or "real distinction"
    commonlid_new_matches = commonlid_new_matches[
        ["gold_raw", "gold_name", "pred_raw", "pred_name", "count", "models", "match_d0", "verdict"]
    ]
    commonlid_new_matches.to_csv("data/commonlid_new_matches.csv", index=False)

    # 5. CommonLID, top 5 per model: examples for the paper
    _top5 = (
        _cl.sort_values("count", ascending=False)
        .groupby("model")
        .head(5)
        .assign(
            gold_name=lambda df: df["gold_raw"].map(lang_name),
            pred_name=lambda df: df["pred_raw"].map(lang_name),
        )
        [["model", "gold_raw", "gold_name", "pred_raw", "pred_name", "count", "match_d0"]]
    )

    mo.vstack([
        mo.md("### Newly matched rows by dataset (share at distance 0 = normalisation)"),
        _summary,
        mo.md(f"### CommonLID: top {len(commonlid_new_matches)} pairs over all models "
              f"({commonlid_new_matches['count'].sum()} rows), saved for the manual check"),
        commonlid_new_matches,
        mo.md("### CommonLID: top 5 pairs per model (paper examples)"),
        _top5,
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Looking at the predictions, in all but one case, the difference is caused by a mismatch of granularity: one label is the macrolanguage and the other is a member individual language. The only exceptions to this are swh/swc which mark individual languages (Swahili individual language vs. Swahili (Congo - Kinshasa)) and potentially Persian/Dari. Neither of these match at max_tag_distance=0.

    Most CommonLID pairs that langid-eval newly matches differ only in how specific the code is: a macrolanguage and its main individual language (e.g. ara/arb, msa/zsm), or an ISO 639-1 code and its ISO 639-3 equivalent (e.g. ar/arb). We do not think these mark a real difference in the text, for two reasons. First, CommonLID's gold labels are not consistent in this respect: nine languages appear under two such codes (e.g. 26,152 texts labelled arb and 16,306 labelled ara). Second, the predicted code reflects each model's labelling policy: CLD2 and FUN-LangID predict ar, while GlotLID and OpenLID-v2 predict arb_Arab. We checked the 34 most frequent pairs by hand (Appendix X). Four pairs which match only at a tag distance of 5, may blur a real distinction: Persian/Dari (fas/prs) and Swahili/Congo Swahili (swa, swh/swc).
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
 
    """)
    return


if __name__ == "__main__":
    app.run()
