import marimo

__generated_with = "0.25.2"
app = marimo.App()

with app.setup:
    # Initialization code that runs before all other cells
    import marimo as mo
    from pathlib import Path
    import pandas as pd
    from langcodes import Language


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
    mo.accordion({
        "Task list": mo.md(
            rf"""
    All with the current code (symmetric distance, max_tag_distance < 20).
    Table 2 uses the original 76 core languages throughout.

    #### 1. Load data
    - [x] Load golds and predictions for one model on one dataset; check the first rows
    - [x] Load golds and predictions for all models × datasets
    - [x] Load the original Ortiz Suárez et al. results

    #### 2. Table 1: full test sets, no filtering
    - [ ] Macro F1 per model × dataset: langid-eval, max_tag_distance = 0
    - [ ] Macro F1 per model × dataset: langid-eval, max_tag_distance = 5
    - [ ] Differences from the original results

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
    })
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

    # preprocess `nan` in preds (leave "pred_raw" unchanged)

    # CLD2 `und` is expressed either as 'un' or 'xx-'
    raw_eval_data.loc[(raw_eval_data["pred_raw"]=="un") | (raw_eval_data["pred_raw"].str.startswith("xx-")), "pred"] = "und"
    # commonlid eval converts undefined predictions to NaN - convert back
    raw_eval_data.loc[raw_eval_data["pred_raw"].isna(), "pred"] = "und"
    # sometimes `und` is not copied to pred
    raw_eval_data.loc[raw_eval_data["pred_raw"]=="und", "pred"] = "und"

    # why are there still NaN predictions?
    _remaining_nan_counts = raw_eval_data[raw_eval_data["pred"].isna()][["model", "pred", "pred_raw"]].value_counts(dropna=False)
    if len(_remaining_nan_counts):
        print("Among the predictions where the label is NaN...")
        for (_model, _pred, _pred_raw), _n in _remaining_nan_counts.items():
            print(f"\t- {_n} raw predictions of {Language.get(_pred_raw).display_name()} ({_pred_raw}, {_model}).")
        print("All of these labels will be replaced with `und`, to match what the original paper did.")

    raw_eval_data.loc[raw_eval_data["pred"].isna(), "pred"] = "und"
    assert len(raw_eval_data.loc[raw_eval_data["pred"].isna()]) == 0, "still NaNs left in pred"
    return


@app.cell
def _(raw_eval_data):
    raw_eval_data
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
