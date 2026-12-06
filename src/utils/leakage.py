"""Calendar grid and zero-leakage date-alignment helpers (Tab 5 Spec)."""

from __future__ import annotations

from datetime import date, timedelta

EXOG_START = date(2023, 7, 24)
RICE_START = date(2023, 8, 21)
STUDY_END_MONDAY = date(2026, 11, 23)

FIRST_ORIGIN = date(2023, 9, 18)
LAST_ORIGIN = date(2026, 11, 2)
INITIAL_TRAIN_END_ORIGIN = date(2025, 9, 8)
TEST_START_ORIGIN = date(2025, 9, 15)

EXPECTED_TARGET_WEEKS = 171
EXPECTED_EXOG_WEEKS = 175
EXPECTED_CANDIDATE_ORIGINS = 164
EXPECTED_TRAIN_ORIGINS = 104
EXPECTED_TEST_ORIGINS = 60


def snap_to_w_mon(d: date) -> date:
    """Snap any calendar date to the Monday of its W-MON week."""
    return d - timedelta(days=d.weekday())


def generate_monday_grid(start: date, end: date) -> list[date]:
    """Return inclusive Monday-anchored weeks between two Mondays."""
    if start.weekday() != 0:
        raise ValueError(f"start date {start.isoformat()} must be a Monday")
    if end.weekday() != 0:
        raise ValueError(f"end date {end.isoformat()} must be a Monday")
    if end < start:
        raise ValueError(f"end date {end.isoformat()} precedes start {start.isoformat()}")

    weeks: list[date] = []
    cur = start
    while cur <= end:
        weeks.append(cur)
        cur += timedelta(weeks=1)
    return weeks


def last_finalized_week(origin_monday: date) -> date:
    """Return week t-1, the latest finalized weekly observation at origin t."""
    if origin_monday.weekday() != 0:
        raise ValueError(f"origin_monday {origin_monday.isoformat()} must be a Monday")
    return origin_monday - timedelta(weeks=1)


def target_week_for_origin(origin_monday: date) -> date:
    """Return week t+3, the 4-week-ahead target week relative to t-1."""
    if origin_monday.weekday() != 0:
        raise ValueError(f"origin_monday {origin_monday.isoformat()} must be a Monday")
    return origin_monday + timedelta(weeks=3)


def is_training_origin_allowed(train_origin: date, eval_origin: date) -> bool:
    """Enforce overlapping-target embargo: target week (s + 3w) must close before eval_origin."""
    return target_week_for_origin(train_origin) < eval_origin


def world_bank_available_month(origin_monday: date) -> tuple[int, int]:
    """Return (year, month) of latest World Bank Pink Sheet available at origin_monday.

    Pink Sheet monthly prices are released during the first week of the next month:
    - Origins on days 1-7 of month M use month M-2.
    - Origins on day 8+ of month M use month M-1.
    """
    if origin_monday.weekday() != 0:
        raise ValueError(f"origin_monday {origin_monday.isoformat()} must be a Monday")

    lag_months = 2 if origin_monday.day <= 7 else 1
    total_months = origin_monday.year * 12 + (origin_monday.month - 1) - lag_months
    year, month_zero_indexed = divmod(total_months, 12)
    return year, month_zero_indexed + 1
