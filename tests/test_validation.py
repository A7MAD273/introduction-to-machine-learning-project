"""Impossible bookings are refused before any model sees them (src/inference/validate.py)."""

import json
from pathlib import Path

import pytest

from src.features.selection import REGRESSION_FEATURES
from src.inference.validate import InvalidBooking, check_booking, possible_weeks, read_booking, valid_booking

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = json.loads((ROOT / "docs" / "sample_booking.json").read_text(encoding="utf-8"))


def test_sample_booking_is_valid():
    _, errors, warnings = check_booking(SAMPLE)
    assert errors == [] and warnings == []


# Each case: the fields changed in the sample booking, and a part of the expected message.
@pytest.mark.parametrize("change, message", [
    ({"Adults": 0, "Children": 3}, "cannot stay alone"),
    ({"Adults": 0, "Babies": 1}, "cannot stay alone"),
    ({"Adults": 0}, "no guests"),
    ({"Adults": 0, "Children": 5}, "Children must be between 0 and 3"),
    ({"Adults": 0, "Children": 5}, "cannot stay alone"),
    ({"Adults": -1}, "Adults must be between"),
    ({"Adults": 2.5}, "whole number"),
    ({"Adults": "two"}, "whole number"),
    ({"Adults": None}, "whole number"),
    ({"LeadTime": float("nan")}, "whole number"),
    ({"LeadTime": 5000}, "Lead time"),
    ({"StaysInWeekendNights": 0, "StaysInWeekNights": 0}, "0 nights"),
    ({"StaysInWeekendNights": 8, "StaysInWeekNights": 0}, "week nights between them"),
    ({"StaysInWeekendNights": 0, "StaysInWeekNights": 20}, "weekend nights between them"),
    ({"ArrivalDateMonth": "February", "ArrivalDateDayOfMonth": 30, "ArrivalDateWeekNumber": 9}, "does not exist"),
    ({"ArrivalDateWeekNumber": 2}, "not week 2"),
    ({"LeadTime": 5, "DaysInWaitingList": 60}, "waited 60 days"),
    ({"ADR": 0}, "price is 0"),
    ({"ADR": -20}, "between 0 and 510"),
    ({"ADR": "cheap"}, "must be a number"),
    ({"Meal": "Pizza"}, "Meal must be one of"),
    ({"Agent": "my uncle"}, "Agent must be"),
    ({"IsRepeatedGuest": 7}, "Repeated guest must be 0"),
])
def test_impossible_booking_is_refused(change, message):
    _, errors, _ = check_booking({**SAMPLE, **change})
    assert any(message in e for e in errors), errors


# Unusual bookings exist in H2, so they get a note but still a prediction.
@pytest.mark.parametrize("change, message", [
    ({"Adults": 4, "Children": 2}, "6 guests"),
    ({"PreviousBookingsNotCanceled": 3}, "not marked as a repeated guest"),
    ({"IsRepeatedGuest": 1}, "no previous bookings"),
    ({"Agent": None}, "travel agent"),
    ({"MarketSegment": "Complementary", "ADR": 0}, "paid bookings only"),
])
def test_unusual_booking_gets_a_warning(change, message):
    _, errors, warnings = check_booking({**SAMPLE, **change})
    assert errors == [] and any(message in w for w in warnings), warnings


def test_every_problem_is_reported_at_once():
    change = {"Adults": 0, "Children": 5, "ArrivalDateWeekNumber": 5, "StaysInWeekendNights": 0, "StaysInWeekNights": 0}
    assert len(check_booking({**SAMPLE, **change})[1]) == 4


def test_missing_field_and_wrong_file(tmp_path):
    booking = {k: v for k, v in SAMPLE.items() if k != "Adults"}
    with pytest.raises(InvalidBooking, match="Missing booking fields: Adults"):
        valid_booking(booking, REGRESSION_FEATURES)
    with pytest.raises(InvalidBooking, match="Cannot read"):
        read_booking(tmp_path / "nothing.json")
    (tmp_path / "bad.json").write_text("{Adults: 2")
    with pytest.raises(InvalidBooking, match="not valid JSON"):
        read_booking(tmp_path / "bad.json")


def test_agent_number_becomes_text():
    # The models learned Agent as text: the number 9 would silently count as an unknown agent.
    assert check_booking({**SAMPLE, "Agent": 9})[0]["Agent"] == "9"


def test_date_and_stay_rules_accept_every_real_booking(prepared):
    # The calendar rules were not guessed: no booking in H2 breaks them.
    for month, day, week in set(zip(prepared["ArrivalDateMonth"], prepared["ArrivalDateDayOfMonth"],
                                    prepared["ArrivalDateWeekNumber"])):
        assert week in possible_weeks(month, day)
    rules = ["week nights between", "weekend nights between", "waited"]
    stays = prepared[["StaysInWeekendNights", "StaysInWeekNights"]].drop_duplicates()
    for weekend, week in stays.itertuples(index=False):
        _, errors, _ = check_booking({**SAMPLE, "StaysInWeekendNights": weekend, "StaysInWeekNights": week})
        assert not any(r in e for r in rules for e in errors), (weekend, week, errors)
    assert (prepared["DaysInWaitingList"] <= prepared["LeadTime"]).all()
