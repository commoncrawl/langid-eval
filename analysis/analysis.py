import marimo

__generated_with = "0.25.2"
app = marimo.App()

with app.setup:
    # Initialization code that runs before all other cells
    import marimo as mo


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
    - [ ] Load golds and predictions for one model on one dataset; check the first rows
    - [ ] Load golds and predictions for all models × datasets
    - [ ] Load the original Ortiz Suárez et al. results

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
    # load and preprocess data

    return


if __name__ == "__main__":
    app.run()
