import marimo

__generated_with = "0.25.2"
app = marimo.App()

with app.setup:
    # Initialization code that runs before all other cells
    import marimo as mo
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
    mo.accordion(
        {
            "Task list": mo.md(
                rf"""
    All with the current code (symmetric distance, max_tag_distance < 20).
    Table 2 uses the original 76 core languages throughout.

    #### 1. Load data
    - [x] Load golds and predictions for one model on one dataset; check the first rows
    - [x] Load golds and predictions for all models × datasets
    - [x] Load the original Ortiz Suárez et al. results

    #### 2. Table 1: full test sets, no filtering
    - [x] Macro F1 per model × dataset: langid-eval, max_tag_distance = 0
    - [x] Macro F1 per model × dataset: langid-eval, max_tag_distance = 5
    - [x] Differences from the original results

    #### 3. Table 2: filtered to 76 core languages
    - [ ] F1 and FPR: langid-eval, filter then score (default), max_tag_distance = 5
    - [ ] F1 and FPR: langid-eval, score then filter, max_tag_distance = 5
    - [ ] F1 and FPR: langid-eval, filter then score, max_tag_distance = 0
    - [ ] Compare with the original results
    - [ ] Number of classes contributing to each macro-average, per model

    #### 4. max_tag_distance sweep (0 to 19)
    - [ ] Per model × dataset at each threshold: F1, FPR, FP counts, unattributed incorrect predictions
    - [ ] Gold/prediction pairs that flip match status at each threshold
    - [ ] Per-dataset plots: F1 vs threshold
    - [ ] Per-dataset plots: FPR vs threshold

    #### 5. CommonLID
    - [ ] Gold labels treated as the same language at max_tag_distance = 0 and 5
    - [ ] Most common newly matched gold/predicted pairs (vs original), with codes, e.g. GlotLID top 5

    #### 6. Core language set
    - [ ] Collect the language sets for all models in Ortiz Suárez et al.
    - [ ] Calculate what the core (shared) set should be, and compare with the original 76

            """
            )
        }
    )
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
    # pandas mistook `nan` language code (Min Nan Chinese) as `NaN` (not a number) - fix gold labels
    raw_eval_data.loc[raw_eval_data["gold_raw"].str.startswith("nan"), "gold"] = "nan"

    ## preprocess `nan`
    # CLD2 `und` is expressed either as 'un' or 'xx-'
    raw_eval_data.loc[
        (raw_eval_data["pred_raw"] == "un")
        | (raw_eval_data["pred_raw"].str.startswith("xx-")),
        "pred",
    ] = "und"
    # commonlid eval converts undefined predictions to NaN - convert back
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
    raw_eval_data.head()  # an example of the data
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Macro-averaged F1 for each model over unfiltered test sets

    - Using the original match data from Ortiz Suarez et al. (2026)
        - `unfiltered_results_os`
        - `raw_eval_data[["model", "dataset", "gold", "pred", "correct"]]`
    - Using langid_eval with max_tag_distance = 0 (`raw_eval_data[["model", "dataset", "gold_raw", "pred_raw"]]`)
    - Using langid_eval with max_tag_distance = 5 (`raw_eval_data[["model", "dataset", "gold_raw", "pred_raw"]]`)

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
        """Build a table giving my results' F1 and the difference with the original results."""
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
        (raw_eval_data["model"]=="OpenLID-v2") & (~raw_eval_data["correct"]) & (raw_eval_data["dataset"]=="commonlid"), ["correct", "pred", "pred_raw", "gold", "gold_raw"]]
    _openlid_og_misses["lideval_match"] = _openlid_og_misses.apply(
        lambda row: tag_match(row["gold_raw"], row["pred_raw"], ignore_script=True, max_tag_distance=5), axis=1)
    _openlid_og_misses[_openlid_og_misses["lideval_match"]][["gold_raw", "pred_raw"]].value_counts()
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
    ##
    """)
    return


if __name__ == "__main__":
    app.run()
