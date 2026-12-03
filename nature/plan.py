"""The run plan: per-variable settings, batch sizes and estimates, from plan.json.

A plan is checked when it's loaded, so that a mistake fails on the laptop before any
pod starts. Its SHA-256 is of its canonical JSON (sorted keys, no spaces), so the
plan a pod receives as one line of JSON has the same digest as the file.

Importing this module doesn't import JAX; ``VariablePlan.params`` does, when a pod
fits.
"""

import dataclasses
import hashlib
import itertools
import json
import re
from pathlib import Path
from typing import Any

DEFAULT_PLAN = Path(__file__).with_name("plan.json")
BOUNDEDNESS = ("UNBOUNDED", "STRICTLY_LOWER_BOUND", "STRICTLY_UPPER_BOUND", "BOUNDED")
MONTH = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


@dataclasses.dataclass(frozen=True)
class VariablePlan:
    """How one variable is fit.

    Attributes:
        name: The variable's name in its store.
        boundedness: A MetalogBoundedness name.
        lower_bound: The lower bound, for lower-bounded and bounded variables.
        upper_bound: The upper bound, for upper-bounded and bounded variables.
        resolution: The values' storage step (δ), the width of dequantization noise.
        min_count: The fewest values a group needs to be fit.
        floor: A value that marks a point mass, such as OISST's -1.8 °C under sea
            ice; groups at it are counted.
        min_days: For hourly data, the fewest days of the month with values that a
            group needs (the plan's ``coverage.min_days``), or None.
        max_gap_hours: For hourly data, the longest stretch of the day, in hours,
            that may have no values on any day of the month (``coverage.max_gap_hours``),
            or None. 6 lets in stations that report every 6 hours, and keeps out
            months observed only in daytime.
    """

    name: str
    boundedness: str
    lower_bound: float
    upper_bound: float
    resolution: float
    min_count: int
    floor: float | None
    min_days: int | None = None
    max_gap_hours: int | None = None

    @property
    def coverage(self) -> bool:
        """Whether a group must also cover its month: hourly data only."""
        return self.min_days is not None or self.max_gap_hours is not None

    @property
    def lower_bounded(self) -> bool:
        """Whether the variable has a lower bound."""
        return self.boundedness in ("STRICTLY_LOWER_BOUND", "BOUNDED")

    @property
    def upper_bounded(self) -> bool:
        """Whether the variable has an upper bound."""
        return self.boundedness in ("STRICTLY_UPPER_BOUND", "BOUNDED")

    def params(self, num_terms: int):
        """MetalogParameters for the Feasible grid (OLS first, Feasible fallback).

        Args:
            num_terms: The term count; fit_grid's ``num_terms`` overrides it.

        Returns:
            MetalogParameters: Feasible, with this variable's boundedness and bounds.
        """
        from metalog_jax.base import (
            MetalogBoundedness,
            MetalogFitMethod,
            MetalogParameters,
        )

        return MetalogParameters(
            boundedness=MetalogBoundedness[self.boundedness],
            lower_bound=self.lower_bound,
            upper_bound=self.upper_bound,
            method=MetalogFitMethod.Feasible,
            num_terms=num_terms,
        )


@dataclasses.dataclass(frozen=True)
class DatasetPlan:
    """One dataset: its store, relative to the data volume, and its variables."""

    name: str
    store: str
    variables: dict[str, VariablePlan]


@dataclasses.dataclass(frozen=True)
class Plan:
    """A checked plan.

    Attributes:
        raw: The plan as loaded.
        sha256: The SHA-256 of its canonical JSON.
        term_counts: The term counts every group is fit at, ascending.
        seed: The seed for dequantization noise.
        batch_groups: Groups per dense batch (B), which every dense batch is padded
            to; also the most groups in one fit batch.
        chunk_size: The most fits the Feasible solver runs in one call (fit_grid's
            ``chunk_size``), a power of two; None for metalog-jax's default. The
            solver compiles the powers of two from 64 up to it, once per term count.
        value_budget: Values per ragged batch.
        min_distinct: The fewest distinct values a group needs to be fit at all.
        distinct_per_term: Distinct values needed per term for a term count to be
            eligible.
        unit_target_s: About how long one work unit should take.
        estimates: Microseconds per group by GPU type, the fallback rate, and each
            pod's start-up seconds, for dry runs.
        datasets: Each dataset's plan.
        report_sample: Each dataset's sample group for the report.
    """

    raw: dict
    sha256: str
    term_counts: tuple[int, ...]
    seed: int
    batch_groups: int
    chunk_size: int | None
    value_budget: int
    min_distinct: int
    distinct_per_term: int
    unit_target_s: float
    estimates: dict
    datasets: dict[str, DatasetPlan]
    report_sample: dict[str, dict]

    def canonical(self) -> str:
        """The plan as one line of canonical JSON, as pods receive it."""
        return canonical_json(self.raw)


def canonical_json(value: Any) -> str:
    """JSON with sorted keys and no spaces, so that equal plans hash alike."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"plan: {message}")


def _variable(dataset: str, name: str, spec: dict) -> VariablePlan:
    where = f"{dataset}.{name}"
    boundedness = spec.get("boundedness")
    _require(
        boundedness in BOUNDEDNESS,
        f"{where}: boundedness must be one of {', '.join(BOUNDEDNESS)}",
    )
    coverage = spec.get("coverage") or {}
    _require(
        isinstance(coverage, dict) and set(coverage) <= {"min_days", "max_gap_hours"},
        f"{where}: coverage takes min_days and max_gap_hours",
    )
    min_days, max_gap = coverage.get("min_days"), coverage.get("max_gap_hours")
    _require(
        min_days is None or (type(min_days) is int and 1 <= min_days <= 31),
        f"{where}: coverage.min_days must be 1 to 31",
    )
    _require(
        max_gap is None or (type(max_gap) is int and 0 <= max_gap <= 23),
        f"{where}: coverage.max_gap_hours must be 0 to 23",
    )
    variable = VariablePlan(
        name=name,
        boundedness=boundedness,
        lower_bound=float(spec.get("lower_bound", 0.0)),
        upper_bound=float(spec.get("upper_bound", 0.0)),
        resolution=float(spec.get("resolution", 0.0)),
        min_count=int(spec.get("min_count", 0)),
        floor=None if spec.get("floor") is None else float(spec["floor"]),
        min_days=min_days,
        max_gap_hours=max_gap,
    )
    if variable.lower_bounded:
        _require("lower_bound" in spec, f"{where}: {boundedness} needs a lower_bound")
    if variable.upper_bounded:
        _require("upper_bound" in spec, f"{where}: {boundedness} needs an upper_bound")
    if boundedness == "BOUNDED":
        _require(
            variable.lower_bound < variable.upper_bound,
            f"{where}: lower_bound must be below upper_bound",
        )
    _require(variable.resolution > 0, f"{where}: resolution must be positive")
    _require(variable.min_count > 0, f"{where}: min_count must be positive")
    return variable


def from_dict(raw: dict) -> Plan:
    """Check a plan and build it.

    Args:
        raw: The plan, as parsed JSON.

    Returns:
        Plan: The checked plan.

    Raises:
        ValueError: If any setting is missing or out of range; the message names it.
    """
    terms = tuple(int(k) for k in raw.get("term_counts", ()))
    _require(len(terms) > 0, "term_counts is empty")
    _require(
        all(a < b for a, b in itertools.pairwise(terms)),
        "term_counts must be ascending",
    )
    _require(terms[0] >= 3, "term_counts must start at 3 or more")
    min_distinct, per_term = (
        int(raw.get("min_distinct", 0)),
        int(raw.get("distinct_per_term", 0)),
    )
    _require(per_term >= 1, "distinct_per_term must be 1 or more")
    _require(
        min_distinct >= per_term * terms[0],
        "min_distinct must cover the smallest term count",
    )
    ragged = raw.get("ragged", {})
    for key in ("batch_groups", "unit_target_s", "seed"):
        _require(key in raw, f"{key} is missing")
    _require(int(raw["batch_groups"]) > 0, "batch_groups must be positive")
    chunk = raw.get("chunk_size")
    _require(
        chunk is None
        or (type(chunk) is int and chunk > 0 and chunk & (chunk - 1) == 0),
        "chunk_size must be a power of two",
    )
    _require(
        int(ragged.get("value_budget", 0)) > 0, "ragged.value_budget must be positive"
    )
    datasets = {}
    for name, spec in raw.get("datasets", {}).items():
        _require(bool(spec.get("store")), f"{name}: store is missing")
        variables = {
            v: _variable(name, v, s) for v, s in spec.get("variables", {}).items()
        }
        _require(bool(variables), f"{name}: no variables")
        for variable in variables.values():
            _require(
                variable.min_count >= min_distinct,
                f"{name}.{variable.name}: min_count is below min_distinct",
            )
        datasets[name] = DatasetPlan(name, spec["store"], variables)
    _require(bool(datasets), "no datasets")
    samples = raw.get("report", {}).get("sample", {})
    for name, sample in samples.items():
        _require(name in datasets, f"report.sample.{name}: no such dataset")
        _require(
            sample.get("variable") in datasets[name].variables,
            f"report.sample.{name}: no such variable",
        )
        _require(
            bool(MONTH.match(str(sample.get("month", "")))),
            f"report.sample.{name}: month must be YYYY-MM",
        )
        for key in ("latitude", "longitude"):
            _require(
                isinstance(sample.get(key), int | float),
                f"report.sample.{name}: {key} is missing",
            )
    return Plan(
        raw=raw,
        sha256=hashlib.sha256(canonical_json(raw).encode()).hexdigest(),
        term_counts=terms,
        seed=int(raw["seed"]),
        batch_groups=int(raw["batch_groups"]),
        chunk_size=chunk,
        value_budget=int(ragged["value_budget"]),
        min_distinct=min_distinct,
        distinct_per_term=per_term,
        unit_target_s=float(raw["unit_target_s"]),
        estimates=dict(raw.get("estimates", {})),
        datasets=datasets,
        report_sample=dict(samples),
    )


def load(path: str | Path = DEFAULT_PLAN) -> Plan:
    """Load and check a plan file.

    Args:
        path: A plan file, or the name of one packaged with nature (such as
            ``plan.local.json``), which is how an image refers to them.

    Returns:
        Plan: The checked plan.
    """
    path = Path(path)
    if (
        not path.is_file()
        and path.name == str(path)
        and DEFAULT_PLAN.with_name(path.name).is_file()
    ):
        path = DEFAULT_PLAN.with_name(path.name)
    return from_dict(json.loads(path.read_text()))


def loads(text: str) -> Plan:
    """Load and check a plan from JSON text, such as a pod's environment."""
    return from_dict(json.loads(text))
