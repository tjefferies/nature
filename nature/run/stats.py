"""A unit's aggregates: counts and fixed-bin histograms that add across units.

Every field adds when two units' stats merge, so the merge's totals, and the
percentiles it reads from the histograms, are the same however the dataset was cut
into units. Percentiles are exact to a histogram bin: KS to 0.001, Feasible
iterations to 1 (up to ITERATION_BINS), group sizes to a power of two.
"""

import dataclasses
from typing import Any

import numpy as np

from ..fit.fallback import METHOD_FALLBACK, Certification, Fits
from ..fit.prepare import Prepared, Rows, Skip

KS_BINS = 1000
ITERATION_BINS = 64
SIZE_BINS = 24
# Days of a month with values, 0 to 31; values per such day, 0 to 24 (hourly)
DAY_BINS, PER_DAY_BINS = 32, 25
STEPS = ("read", "prepare", "fit", "write")
SKIPS = {int(s): s.name.lower() for s in Skip if s != Skip.FITTED and s != Skip.PADDING}
SKIPS[int(Certification.NOT_CERTIFIED)] = "not_certified"
# Each real group's outcome: fitted, or why not
OUTCOMES = ("fitted", *SKIPS.values())


def _histograms(keys, bins: int) -> dict[str, list[int]]:
    return {k: [0] * bins for k in keys}


def _size_bins(n: np.ndarray) -> np.ndarray:
    """Each value count's histogram bin: its power of two, rounded up."""
    return np.minimum(np.ceil(np.log2(np.maximum(n, 1))).astype(int), SIZE_BINS - 1)


@dataclasses.dataclass
class VariableStats:
    """One variable's aggregates, within a unit or summed over many.

    Attributes:
        groups: Location-months seen, with or without values.
        fitted: Groups fit.
        skipped: Groups not fit, by reason.
        fallback_chosen: Fitted groups whose chosen fit came from the fallback.
        no_ols_eligible: Fitted groups with no eligible term count whose OLS fit
            was kept, so the fallback was needed whatever the selection.
        fallback_by_terms: Fitted groups that needed the fallback at each term count.
        terms: Fitted groups by chosen term count.
        ks: A histogram of the chosen fits' KS distances, KS_BINS bins on [0, 1].
        iterations: A histogram of Feasible iterations at the chosen term count.
        sizes: A histogram of fitted groups' value counts, by power of two.
        sizes_skipped: The same, for groups not fit, by reason.
        days: For dense data, a histogram of groups' days with values (0 to 31),
            by outcome: "fitted", or a reason the group wasn't fit.
        per_day: For dense data, a histogram of groups' values per day with
            values, rounded (0 to 24), by outcome. For hourly data, 24 is a station
            reporting every hour, 8 every 3 hours, 4 every 6.
        values: Values in fitted groups.
        kept: Values after the read filter, in every group.
        raw_values: Values before the read filter, in every group.
        at_floor: Values at the variable's floor, by year.
        usable: Fitted groups, by year.
        seen: Groups with any values, by year.
    """

    groups: int = 0
    fitted: int = 0
    skipped: dict[str, int] = dataclasses.field(
        default_factory=lambda: dict.fromkeys(SKIPS.values(), 0)
    )
    fallback_chosen: int = 0
    no_ols_eligible: int = 0
    fallback_by_terms: list[int] = dataclasses.field(default_factory=list)
    terms: dict[str, int] = dataclasses.field(default_factory=dict)
    ks: list[int] = dataclasses.field(default_factory=lambda: [0] * KS_BINS)
    iterations: list[int] = dataclasses.field(
        default_factory=lambda: [0] * (ITERATION_BINS + 1)
    )
    sizes: list[int] = dataclasses.field(default_factory=lambda: [0] * SIZE_BINS)
    sizes_skipped: dict[str, list[int]] = dataclasses.field(
        default_factory=lambda: _histograms(SKIPS.values(), SIZE_BINS)
    )
    days: dict[str, list[int]] = dataclasses.field(
        default_factory=lambda: _histograms(OUTCOMES, DAY_BINS)
    )
    per_day: dict[str, list[int]] = dataclasses.field(
        default_factory=lambda: _histograms(OUTCOMES, PER_DAY_BINS)
    )
    values: int = 0
    kept: int = 0
    raw_values: int = 0
    at_floor: dict[str, int] = dataclasses.field(default_factory=dict)
    usable: dict[str, int] = dataclasses.field(default_factory=dict)
    seen: dict[str, int] = dataclasses.field(default_factory=dict)

    def add_batch(
        self,
        rows: Rows,
        prepared: Prepared,
        fits: Fits,
        term_counts: tuple[int, ...],
        first_year: int,
    ) -> np.ndarray:
        """Add one fitted batch.

        Args:
            rows: The batch's rows, with filler.
            prepared: Its ``prepare`` output.
            fits: Its Fits, from ``fit_batches``.
            term_counts: The run's term counts.
            first_year: The store's first year, for per-year counts.

        Returns:
            np.ndarray: The rows that were fit, as a boolean mask.
        """
        real = np.arange(len(rows.group_id)) < rows.rows
        skip = np.asarray(fits.skip)
        fitted = real & (skip == Skip.FITTED)
        n = np.asarray(prepared.n)
        self.groups += int(real.sum())
        self.fitted += int(fitted.sum())
        for code, name in SKIPS.items():
            self.skipped[name] += int((real & (skip == code)).sum())
        if not self.fallback_by_terms:
            self.fallback_by_terms = [0] * len(term_counts)
        index = np.searchsorted(term_counts, fits.num_terms)
        chosen_iterations = fits.iterations[np.arange(len(index)), index]
        eligible = np.asarray(prepared.eligible)
        self.fallback_chosen += int((fitted & (fits.method == METHOD_FALLBACK)).sum())
        self.no_ols_eligible += int(
            (fitted & ~(fits.ols_feasible & eligible).any(axis=1)).sum()
        )
        needed = (fits.iterations > 0) & fitted[:, None]
        self.fallback_by_terms = [
            a + int(b)
            for a, b in zip(self.fallback_by_terms, needed.sum(axis=0), strict=True)
        ]
        for k, count in zip(
            *np.unique(fits.num_terms[fitted], return_counts=True), strict=True
        ):
            self.terms[str(int(k))] = self.terms.get(str(int(k)), 0) + int(count)
        self.ks = _add(
            self.ks, np.histogram(fits.ks[fitted], bins=KS_BINS, range=(0, 1))[0]
        )
        clipped = np.minimum(chosen_iterations[fitted], ITERATION_BINS)
        self.iterations = _add(
            self.iterations, np.bincount(clipped, minlength=ITERATION_BINS + 1)
        )
        self.sizes = _add(
            self.sizes, np.bincount(_size_bins(n[fitted]), minlength=SIZE_BINS)
        )
        days = np.asarray(prepared.days)
        timed = real & (days >= 0)
        per_day = np.minimum(
            np.rint(n / np.maximum(days, 1)).astype(int), PER_DAY_BINS - 1
        )
        for code, name in ((int(Skip.FITTED), "fitted"), *SKIPS.items()):
            mine = real & (skip == code)
            if code != Skip.FITTED:
                self.sizes_skipped[name] = _add(
                    self.sizes_skipped[name],
                    np.bincount(_size_bins(n[mine]), minlength=SIZE_BINS),
                )
            self.days[name] = _add(
                self.days[name], np.bincount(days[mine & timed], minlength=DAY_BINS)
            )
            self.per_day[name] = _add(
                self.per_day[name],
                np.bincount(per_day[mine & timed & (days > 0)], minlength=PER_DAY_BINS),
            )
        self.values += int(n[fitted].sum())
        self.kept += int(n[real].sum())
        self.raw_values += int(rows.raw_count[real].sum())
        year = (first_year + rows.month // 12).astype(int)
        at_floor = np.asarray(prepared.at_floor)
        for y in np.unique(year[real]):
            here = real & (year == y)
            key = str(int(y))
            self.usable[key] = self.usable.get(key, 0) + int((here & fitted).sum())
            self.seen[key] = self.seen.get(key, 0) + int((here & (n > 0)).sum())
            floor = int(at_floor[here].sum())
            if floor:
                self.at_floor[key] = self.at_floor.get(key, 0) + floor
        return fitted

    def merge(self, other: "VariableStats") -> "VariableStats":
        """The sum of two stats."""
        merged = VariableStats()
        for field in dataclasses.fields(self):
            a, b = getattr(self, field.name), getattr(other, field.name)
            if isinstance(a, int):
                value = a + b
            elif isinstance(a, dict):
                # Counts, or histograms (lists), by key; a key one side lacks is zero
                value = {k: _plus(a.get(k), b.get(k)) for k in sorted(set(a) | set(b))}
            else:
                value = _add(a, b) if a and b else list(a or b)
            setattr(merged, field.name, value)
        return merged

    def to_json(self) -> dict[str, Any]:
        """The stats as plain JSON."""
        return dataclasses.asdict(self)

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "VariableStats":
        """Stats from ``to_json``'s output."""
        return cls(**data)


def _add(a, b) -> list[int]:
    return [int(x) + int(y) for x, y in zip(a, b, strict=True)]


def _plus(a, b):
    """Two counts' or two histograms' sum, where either may be missing (None)."""
    if a is None or b is None:
        only = b if a is None else a
        return list(only) if isinstance(only, list) else only
    return _add(a, b) if isinstance(a, list) else a + b


def percentile(
    histogram: list[int], q: float, low: float = 0.0, high: float = 1.0
) -> float | None:
    """A percentile from a fixed-bin histogram on [low, high]: the bin's upper edge.

    Args:
        histogram: Counts per bin.
        q: The percentile, 0-100.
        low: The histogram's lower edge.
        high: Its upper edge.

    Returns:
        float | None: The upper edge of the bin holding the percentile, or None if
        the histogram is empty.
    """
    counts = np.asarray(histogram, dtype=np.int64)
    total = int(counts.sum())
    if not total:
        return None
    rank = int(np.searchsorted(np.cumsum(counts), q / 100 * total, side="left"))
    return low + (high - low) * (rank + 1) / len(counts)


def merge_all(documents: list[dict[str, dict]]) -> dict[str, VariableStats]:
    """Sum many units' per-variable stats.

    Args:
        documents: Each unit's ``variables`` mapping (name to ``to_json`` output).

    Returns:
        dict: Each variable's total.
    """
    totals: dict[str, VariableStats] = {}
    for doc in documents:
        for name, data in doc.items():
            stats = VariableStats.from_json(data)
            totals[name] = totals[name].merge(stats) if name in totals else stats
    return totals
