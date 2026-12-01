"""Months as one time axis: month indexes, the month table, and local solar time.

A store's month index is ``(year - first_year) * 12 + (month - 1)``: contiguous, so
a location's monthly distributions step through time along one axis. A slot is the
day of the month, 0-30, or for hourly data the hour of the month, 0-743.
"""

import numpy as np

HOURS_PER_DAY = 24
DAY_SLOTS = 31
HOUR_SLOTS = DAY_SLOTS * HOURS_PER_DAY
# Solar time is UTC plus a whole number of hours, at most this many either way
MAX_SOLAR_OFFSET = 12


def n_months(first_year: int, last_year: int) -> int:
    return (last_year - first_year + 1) * 12


def month_index(year, month, first_year: int):
    """The month index of (year, calendar month 1-12); works on numpy arrays."""
    return (np.asarray(year, dtype=np.int64) - first_year) * 12 + (np.asarray(month, dtype=np.int64) - 1)


def month_table(first_year: int, last_year: int) -> dict[str, np.ndarray]:
    """Each month index's year and calendar month."""
    index = np.arange(n_months(first_year, last_year))
    return {
        "year": (first_year + index // 12).astype(np.int16),
        "month": (index % 12 + 1).astype(np.uint8),
    }


def solar_offset_hours(longitude) -> np.ndarray:
    """Hours from UTC to local solar time: round(longitude / 15), within +-12."""
    lon = np.asarray(longitude, dtype=np.float64)
    return np.clip(np.rint(lon / 15.0), -MAX_SOLAR_OFFSET, MAX_SOLAR_OFFSET).astype(np.int64)


def calendar(hours) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(year, month 1-12, day 1-31, hour 0-23) of hours since 1970-01-01T00."""
    t = np.asarray(hours, dtype=np.int64).astype("datetime64[h]")
    month_start = t.astype("datetime64[M]")
    day_start = t.astype("datetime64[D]")
    year = t.astype("datetime64[Y]").astype(np.int64) + 1970
    month = month_start.astype(np.int64) % 12 + 1
    day = (day_start - month_start.astype("datetime64[D]")).astype(np.int64) + 1
    hour = (t - day_start.astype("datetime64[h]")).astype(np.int64)
    return year, month, day, hour


def hours_since_epoch(year, month, day, hour) -> np.ndarray:
    """Hours since 1970-01-01T00 of (year, month, day, hour) arrays, as int64."""
    year, month = np.asarray(year, np.int64), np.asarray(month, np.int64)
    months = ((year - 1970) * 12 + month - 1).astype("datetime64[M]")
    days = months.astype("datetime64[D]") + (np.asarray(day, np.int64) - 1)
    return days.astype("datetime64[h]").astype(np.int64) + np.asarray(hour, np.int64)
