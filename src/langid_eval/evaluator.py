"""Define matches and provide language identification evaluation."""

from functools import lru_cache
from langcodes import tag_distance, Language
from typing import List, Literal, Sequence, overload

from .language_stats import LangStats, average_lang_stats
from .report import build_report_dict, format_report

MAX_TAG_DISTANCE_LIMIT = 20


@lru_cache(maxsize=None)
def min_tag_distance(tag_a: str, tag_b: str, ignore_script: bool = True) -> int:
    """Return the smaller of the two `langcodes` tag distances between two tags.

    If `ignore_script` is True, scripts are removed first, as otherwise langcodes
    fills in defaults which can cause bugs when calculating matches.
    """
    a, b = Language.get(tag_a), Language.get(tag_b)
    if ignore_script:
        a, b = a.update_dict({"script": None}), b.update_dict({"script": None})
    return min(tag_distance(a, b), tag_distance(b, a))


@lru_cache(maxsize=None)  # fine to have global cache here
def tag_match(
    desired: str,
    available: str,
    max_tag_distance: int = 5,
    ignore_script: bool = True,
) -> bool:
    """Check if two language tags are close enough to count as the same language.

    Matches do not depend on the order of `desired`/`available`.

    Parameters
    ----------
    desired : str
        The language which needs a match.
    available : str
        The language proposed as a match.
    max_tag_distance : int, optional
        The maximum distance between languages allowed for matches. Defaults to 5.
    ignore_script : bool, optional
        If True, ignore script subtags when matching (experimental). Defaults to True.

    Returns
    -------
    bool
        True if the tags are within `max_tag_distance` of each other. Always
        False if only one of them is undetermined (`und`).
    """
    desired_obj = Language.get(desired)
    available_obj = Language.get(available)

    # "und" as a prediction never matches unless the gold is also "und"
    if desired_obj.language is None or available_obj.language is None:
        if (desired_obj.language is None) ^ (available_obj.language is None):
            return False  # only one is und, so no match
        elif ignore_script:
            return True  # both should be und
        else:
            return desired_obj.script == available_obj.script

    # differences in script cause unexpected behaviour in tag_distance
    # solution: we handle script separately, with no match between different scripts
    if not ignore_script:
        # standardise tags and get the most likely script if not given
        desired_script = desired_obj.maximize().script
        available_script = available_obj.maximize().script
        if desired_script != available_script:
            return False

    return min_tag_distance(desired, available, ignore_script) <= max_tag_distance


class LangIdEval:
    """Evaluate language identification with fuzzy matching of language tags.

    Matches are calculated based on the `langcodes` tag distance in both directions.
    Tags match if the minimum of the two distances is at most `max_tag_distance`.

    Parameters
    ----------
    golds : List[str]
        Gold language labels.
    preds : List[str]
        Predicted language labels.
    max_tag_distance : int, optional
        Maximum tag distance for a match. Defaults to 5 ("a significant but
        unproblematic regional difference").
    supported_languages : Sequence[str], optional
        Languages the model supports. If given, metrics can be calculated for
        these languages only with `supported_languages_only=True`. Defaults to ().
    ignore_script : bool, optional
        Ignore script subtags when matching (experimental). Defaults to True.

    Raises
    ------
    ValueError
        If `golds` and `preds` have different lengths.
    """

    def __init__(
        self,
        golds: List[str],
        preds: List[str],
        # 5 = "a significant but unproblematic regional difference"
        max_tag_distance: int = 5,
        supported_languages: Sequence[str] = (),
        ignore_script: bool = True,
    ) -> None:

        if len(golds) == 0 or len(preds) == 0:
            raise ValueError("gold and prediction lists cannot be empty")
        if len(golds) != len(preds):
            raise ValueError(
                "golds and preds must be the same length "
                f"(received {len(golds)} and {len(preds)})"
            )
        # too high tag_distances allow matches which aren't really "the same"
        if max_tag_distance >= MAX_TAG_DISTANCE_LIMIT:
            raise ValueError(
                f"max_tag_distance must be less than {MAX_TAG_DISTANCE_LIMIT} "
                f"(received {max_tag_distance})"
            )
        self.max_tag_distance = max_tag_distance
        self.supported_languages = supported_languages
        self.ignore_script = ignore_script
        # calculate both full and filtered lookups because need separate false positives
        self.stats_lookup = self._build_stats_lookup(golds, preds)
        self.supported_stats_lookup = None
        if self.supported_languages:
            supported_golds, supported_preds = self._filter_to_supported(golds, preds)
            self.supported_stats_lookup = self._build_stats_lookup(
                supported_golds, supported_preds
            )

    def _build_stats_lookup(
        self, golds: List[str], preds: List[str]
    ) -> dict[str, LangStats]:
        """Build look-up for language-level statistics from gold and predicted labels.

        Parameters
        ----------
        golds : List[str]
            List of gold language labels.
        preds : List[str]
            List of predicted language labels.

        Returns
        -------
        dict[str, LangStats]
            Per-language statistics keyed by gold label.
        """
        # initialise lookup with gold labels as keys
        lookup: dict[str, LangStats] = dict()
        for g in golds:
            # increment gold count, initialising label entry if absent
            if g not in lookup:
                lookup[g] = LangStats(g)
            lookup[g].support += 1
        gold_labels = sorted(lookup.keys())
        # lookup is initialised, now counts can be calculated
        # local to this call, unlike lru_cache
        fp_cache: dict[str, str | None] = dict()
        for g, p in zip(golds, preds, strict=True):
            # true positive: the tags are close enough to match
            if tag_match(p, g, self.max_tag_distance, self.ignore_script):
                lookup[g].true_positive_count += 1
                lookup[g].matching_preds.update([p])

            # false positive: charge the closest gold label the pred *does* match
            # (never g itself, because the pred didn't match g)
            else:
                matched_gold = self._closest_tag_match(p, gold_labels, fp_cache)
                if matched_gold is None:
                    lookup[g].unattributed_count += 1
                else:
                    lookup[matched_gold].false_positive_count += 1
                lookup[g].wrong_preds.update([p])

        # iterate over stats for each gold class to calculate true and false negatives
        n_items = len(golds)
        for stats in lookup.values():
            # true negatives:
            # (total overall) - (total in class) - (times it shouldn't have predicted)
            stats.true_negative_count = (
                n_items - stats.support - stats.false_positive_count
            )
            # false negatives: (total in class) - (times model was right)
            stats.false_negative_count = stats.support - stats.true_positive_count

        # counts are done, now update each lookup entry with summary statistics
        for stats in lookup.values():
            stats.precision = stats.calc_precision()
            stats.recall = stats.calc_recall()
            stats.f1 = stats.calc_f1()
            stats.fpr = stats.calc_fpr()
        return lookup

    def _closest_tag_match(
        self, tag: str, candidates: Sequence[str], cache: dict[str, str | None]
    ) -> str | None:
        """Find the candidate that `tag` matches most closely, if any.

        Candidate languages must be considered a match by tag_match function.

        Parameters
        ----------
        tag : str
            The language tag which needs a match.
        candidates : Sequence[str]
            The language tags available as matches.
        cache : dict[str, str | None]
            Prior results (changed in place).

        Returns
        -------
        str | None
            The closest matching candidate, or None if nothing matches. Ties go
            to an exact string match, then to the earliest in `candidates`.
        """
        # store all matches which tag_match considers viable
        if tag not in cache:
            matches = [
                c
                for c in candidates
                if tag_match(tag, c, self.max_tag_distance, self.ignore_script)
            ]
            cache[tag] = min(
                matches,
                key=lambda c: (
                    min_tag_distance(tag, c, self.ignore_script),
                    # ties: exact string match first, then earliest candidate
                    # (min keeps the first of equal keys)
                    c != tag,
                ),
                default=None,
            )
        return cache[tag]

    def _filter_to_supported(
        self, golds: List[str], preds: List[str]
    ) -> tuple[List[str], List[str]]:
        """Filter results to those where the gold matches a supported language.

        Items are kept or dropped by their gold label only, so a wrong
        prediction on a dropped item is never counted as a false positive.

        Parameters
        ----------
        golds : List[str]
            List of gold language labels.
        preds : List[str]
            List of predicted language labels.

        Returns
        -------
        tuple[List[str], List[str]]
            Equal-length lists of filtered gold and predicted labels.
        """
        filtered_golds, filtered_preds = [], []
        # local to this call, unlike lru_cache
        supported_cache: dict[str, str | None] = dict()
        for g, p in zip(golds, preds, strict=True):
            # logic here: we only want gold labels with a supported match
            if (
                self._closest_tag_match(g, self.supported_languages, supported_cache)
                is not None
            ):
                filtered_golds.append(g)
                filtered_preds.append(p)
        assert len(filtered_golds) == len(filtered_preds)  # I am paranoid
        return filtered_golds, filtered_preds

    def _get_lookup(self, supported_languages_only: bool) -> dict[str, LangStats]:
        """Return the per-class statistics to report on.

        Parameters
        ----------
        supported_languages_only : bool
            Use only items whose gold label matches a supported language.

        Returns
        -------
        dict[str, LangStats]
            Per-language statistics keyed by gold label.

        Raises
        ------
        ValueError
            If `supported_languages_only` is True but no `supported_languages`
            were given when constructing `LangIdEval`, or none of the gold
            labels match a supported language.
        """
        if not supported_languages_only:
            return self.stats_lookup
        if self.supported_stats_lookup is None:
            raise ValueError(
                "No supported_languages given when constructing LangIdEval()"
            )
        if not self.supported_stats_lookup:
            raise ValueError(
                "No gold labels match the supported_languages given when "
                "constructing LangIdEval()"
            )
        return self.supported_stats_lookup

    def _compute_metric(
        self,
        metric: str,
        average: str,
        by_class: bool,
        supported_languages_only: bool,
    ) -> dict[str, float] | float:
        """Resolve the metric to return.

        Parameters
        ----------
        metric : str
            One of "precision", "recall", "f1" or "fpr".
        average : str
            Type of average ("macro", "micro", or "weighted").
        by_class : bool
            Give metrics by class rather than overall.
        supported_languages_only : bool
            Use only items whose gold label matches a supported language.
            Requires `supported_languages` at construction.

        Returns
        -------
        dict[str, float] | float
            Metric by class as a dict, or metric calculated overall.

        Raises
        ------
        ValueError
            If `supported_languages_only` is True but no `supported_languages`
            were given when constructing `LangIdEval`, or none of the gold
            labels match a supported language.
        NotImplementedError
            If `by_class` is False and `average` is not "macro", "micro" or
            "weighted".
        """
        stats = list(self._get_lookup(supported_languages_only).values())
        # returning stats by class means that no average need be calculated
        if by_class:
            return {s.gold_label: getattr(s, metric) for s in stats}
        return average_lang_stats(metric, stats, average)

    # these overloads are necessary for the type checker because of polymorphism
    @overload
    def precision(
        self,
        average: str = ...,
        by_class: Literal[False] = ...,
        supported_languages_only: bool = ...,
    ) -> float: ...

    @overload
    def precision(
        self,
        average: str = ...,
        *,
        by_class: Literal[True],
        supported_languages_only: bool = ...,
    ) -> dict[str, float]: ...

    def precision(
        self,
        average: str = "macro",
        by_class: bool = False,
        supported_languages_only: bool = False,
    ) -> dict[str, float] | float:
        """Return precision, either by class or averaged.

        Parameters
        ----------
        average : str, optional
            Type of average ("macro", "micro", or "weighted"). Defaults to "macro".
        by_class : bool, optional
            Give metrics by class rather than overall. Defaults to False.
        supported_languages_only : bool, optional
            Use only items whose gold label matches a supported language.
            Requires `supported_languages` at construction. Defaults to False.

        Returns
        -------
        dict[str, float] | float
            Precision by class as a dict or overall precision.

        Raises
        ------
        ValueError
            If `supported_languages_only` is True but no `supported_languages`
            were given when constructing `LangIdEval`, or none of the gold
            labels match a supported language.
        NotImplementedError
            If `by_class` is False and `average` is not "macro", "micro" or
            "weighted".
        """
        return self._compute_metric(
            "precision", average, by_class, supported_languages_only
        )

    @overload
    def recall(
        self,
        average: str = ...,
        by_class: Literal[False] = ...,
        supported_languages_only: bool = ...,
    ) -> float: ...

    @overload
    def recall(
        self,
        average: str = ...,
        *,
        by_class: Literal[True],
        supported_languages_only: bool = ...,
    ) -> dict[str, float]: ...

    def recall(
        self,
        average: str = "macro",
        by_class: bool = False,
        supported_languages_only: bool = False,
    ) -> dict[str, float] | float:
        """Return recall, either by class or averaged.

        Parameters
        ----------
        average : str, optional
            Type of average ("macro", "micro", or "weighted"). Defaults to "macro".
        by_class : bool, optional
            Give metrics by class rather than overall. Defaults to False.
        supported_languages_only : bool, optional
            Use only items whose gold label matches a supported language.
            Requires `supported_languages` at construction. Defaults to False.

        Returns
        -------
        dict[str, float] | float
            Recall by class as a dict, or overall recall.

        Raises
        ------
        ValueError
            If `supported_languages_only` is True but no `supported_languages`
            were given when constructing `LangIdEval`, or none of the gold
            labels match a supported language.
        NotImplementedError
            If `by_class` is False and `average` is not "macro", "micro" or
            "weighted".
        """
        return self._compute_metric(
            "recall", average, by_class, supported_languages_only
        )

    @overload
    def f1(
        self,
        average: str = ...,
        by_class: Literal[False] = ...,
        supported_languages_only: bool = ...,
    ) -> float: ...

    @overload
    def f1(
        self,
        average: str = ...,
        *,
        by_class: Literal[True],
        supported_languages_only: bool = ...,
    ) -> dict[str, float]: ...

    def f1(
        self,
        average: str = "macro",
        by_class: bool = False,
        supported_languages_only: bool = False,
    ) -> dict[str, float] | float:
        """Return F1 score, either by class or averaged.

        Parameters
        ----------
        average : str, optional
            Type of average ("macro", "micro", or "weighted"). Defaults to "macro".
        by_class : bool, optional
            Give metrics by class rather than overall. Defaults to False.
        supported_languages_only : bool, optional
            Use only items whose gold label matches a supported language.
            Requires `supported_languages` at construction. Defaults to False.

        Returns
        -------
        dict[str, float] | float
            F1 by class as a dict, or overall F1.

        Raises
        ------
        ValueError
            If `supported_languages_only` is True but no `supported_languages`
            were given when constructing `LangIdEval`, or none of the gold
            labels match a supported language.
        NotImplementedError
            If `by_class` is False and `average` is not "macro", "micro" or
            "weighted".
        """
        return self._compute_metric("f1", average, by_class, supported_languages_only)

    @overload
    def fpr(
        self,
        average: str = ...,
        by_class: Literal[False] = ...,
        supported_languages_only: bool = ...,
    ) -> float: ...

    @overload
    def fpr(
        self,
        average: str = ...,
        *,
        by_class: Literal[True],
        supported_languages_only: bool = ...,
    ) -> dict[str, float]: ...

    def fpr(
        self,
        average: str = "macro",
        by_class: bool = False,
        supported_languages_only: bool = False,
    ) -> dict[str, float] | float:
        """Return false positive rate, either by class or averaged.

        Parameters
        ----------
        average : str, optional
            Type of average ("macro", "micro", or "weighted"). Defaults to "macro".
        by_class : bool, optional
            Give metrics by class rather than overall. Defaults to False.
        supported_languages_only : bool, optional
            Use only items whose gold label matches a supported language.
            Requires `supported_languages` at construction. Defaults to False.

        Returns
        -------
        dict[str, float] | float
            FPR by class as a dict, or overall FPR.

        Raises
        ------
        ValueError
            If `supported_languages_only` is True but no `supported_languages`
            were given when constructing `LangIdEval`, or none of the gold
            labels match a supported language.
        NotImplementedError
            If `by_class` is False and `average` is not "macro", "micro" or
            "weighted".
        """
        return self._compute_metric("fpr", average, by_class, supported_languages_only)

    @overload
    def classification_report(
        self,
        supported_languages_only: bool = ...,
        output_dict: Literal[False] = ...,
        digits: int = ...,
    ) -> str: ...

    @overload
    def classification_report(
        self,
        supported_languages_only: bool = ...,
        *,
        output_dict: Literal[True],
        digits: int = ...,
    ) -> dict[str, dict[str, float]]: ...

    def classification_report(
        self,
        supported_languages_only: bool = False,
        output_dict: bool = False,
        digits: int = 4,
    ) -> dict[str, dict[str, float]] | str:
        """Build a report giving the main metrics per class.

        Parameters
        ----------
        supported_languages_only : bool, optional
            Use only items whose gold label matches a supported language.
            Requires `supported_languages` at construction. Defaults to False.
        output_dict : bool, optional
            Return the report as a dict instead of a formatted string.
            Defaults to False.
        digits : int, optional
            Decimal places in the string report. Ignored if `output_dict` is
            True. Defaults to 4.

        Returns
        -------
        dict[str, dict[str, float]] | str
            sklearn-style classification report.

        Raises
        ------
        ValueError
            If `supported_languages_only` is True but no `supported_languages`
            were given when constructing `LangIdEval`, or none of the gold
            labels match a supported language.
        """
        lookup = self._get_lookup(supported_languages_only)
        report_dict = build_report_dict(list(lookup.values()))
        if output_dict:
            return report_dict
        else:
            return format_report(report_dict, digits=digits)
