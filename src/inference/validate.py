"""Check that a booking makes sense before any model sees it (used by the GUI and the CLI).

A model returns a number for ANY input, even for 5 children with no adult.
So every booking passes through check_booking() first:
    errors    impossible booking  -> no prediction, the user has to fix it
    warnings  unusual but possible (it exists in H2.csv) -> prediction is shown with a note

The ranges are the smallest and largest values in the cleaned H2.csv: the models learned
nothing outside them, so a prediction there would only be a guess.
"""

import calendar
import json
import math
from datetime import date
from pathlib import Path

from src.features.selection import CLASSIFICATION_FEATURES

MONTHS = list(calendar.month_name)[1:]

# Whole numbers: field -> (name shown to the user, smallest, largest)
NUMBERS = {
    "LeadTime": ("Lead time (days booked in advance)", 0, 629),
    "ArrivalDateWeekNumber": ("Arrival week number", 1, 53),
    "ArrivalDateDayOfMonth": ("Arrival day of month", 1, 31),
    "StaysInWeekendNights": ("Weekend nights", 0, 14),
    "StaysInWeekNights": ("Week nights", 0, 34),
    "Adults": ("Adults", 0, 4),
    "Children": ("Children", 0, 3),
    # Two bookings in H2 have 9 and 10 babies (typing errors); all the others have 0, 1 or 2.
    "Babies": ("Babies", 0, 2),
    "PreviousCancellations": ("Previous cancellations", 0, 21),
    "PreviousBookingsNotCanceled": ("Previous bookings not canceled", 0, 72),
    "DaysInWaitingList": ("Days in waiting list", 0, 391),
}
MAX_ADR = 510.0

# Yes/no fields (0 or 1)
FLAGS = {"IsRepeatedGuest": "Repeated guest", "HasCompany": "Booked through a company"}

# Text fields: the values that exist in the training data
CATEGORIES = {
    "ArrivalDateMonth": MONTHS,
    "Meal": ["BB", "HB", "FB", "SC"],
    "MarketSegment": ["Online TA", "Offline TA/TO", "Direct", "Groups",
                      "Corporate", "Complementary", "Aviation", "Undefined"],
    "ReservedRoomType": ["A", "B", "C", "D", "E", "F", "G"],
    "DepositType": ["No Deposit", "Non Refund", "Refundable"],
    "CustomerType": ["Transient", "Transient-Party", "Contract", "Group"],
}


class InvalidBooking(ValueError):
    """The booking is impossible. .errors holds one message per problem."""

    def __init__(self, errors):
        self.errors = errors
        super().__init__("Invalid booking:\n" + "\n".join(f"  - {e}" for e in errors))


def possible_weeks(month, day):
    """Week numbers this date can have, or [] if the date does not exist (30 February).

    H2 counts weeks from 1 January and starts a new week every Sunday. The year is not an
    input, so the date can fall in one of two weeks, depending on the weekday of 1 January.
    """
    weeks = set()
    for year in range(2000, 2028):  # 28 years = every combination of weekday and leap year
        try:
            day_of_year = date(year, MONTHS.index(month) + 1, day).timetuple().tm_yday
        except ValueError:          # this day does not exist in this year
            continue
        days_before_january_1 = (date(year, 1, 1).weekday() + 1) % 7  # since the last Sunday
        weeks.add(min((day_of_year - 1 + days_before_january_1) // 7 + 1, 53))
    return sorted(weeks)


def is_number(value):
    """True for a real number (not text, True/False, NaN or infinity)."""
    try:
        return not isinstance(value, (bool, str)) and math.isfinite(value)
    except TypeError:
        return False


def clean_agent(agent):
    """Agent as the models saw it: text ID, or "None" when there is no travel agent."""
    if agent is None or agent == "" or agent != agent:  # NaN is not equal to itself
        return "None"
    if is_number(agent) and agent == int(agent):
        return str(int(agent))  # 9 or 9.0 -> "9"
    return str(agent).strip()


def check_fields(b):
    """Each field alone: right type, inside the range, known category. Return {field: error}."""
    errors = {}
    for key, (name, low, high) in NUMBERS.items():
        if key not in b:
            continue
        if not is_number(b[key]) or b[key] != int(b[key]):
            errors[key] = f"{name} must be a whole number (got {b[key]!r})."
        elif not low <= b[key] <= high:
            errors[key] = f"{name} must be between {low} and {high} (got {int(b[key])})."
    for key, name in FLAGS.items():
        if key in b and b[key] not in (0, 1):
            errors[key] = f"{name} must be 0 (no) or 1 (yes) (got {b[key]!r})."
    for key, allowed in CATEGORIES.items():
        if key in b and b[key] not in allowed:
            errors[key] = f"{key} must be one of: {', '.join(allowed)} (got {b[key]!r})."
    if "Agent" in b and not (b["Agent"] == "None" or b["Agent"].isdigit()):
        errors["Agent"] = f"Agent must be a travel-agent number or None (got {b['Agent']!r})."
    if "ADR" in b:
        if not is_number(b["ADR"]):
            errors["ADR"] = f"Price per night (ADR) must be a number (got {b['ADR']!r})."
        elif not 0 <= b["ADR"] <= MAX_ADR:
            errors["ADR"] = f"Price per night (ADR) must be between 0 and {MAX_ADR:.0f} (got {b['ADR']:g})."
    return errors


# --- Rules that compare fields. Each one returns (errors, warnings). ---

def check_guests(b):
    guests = b["Adults"] + b["Children"] + b["Babies"]
    if guests == 0:
        return ["The booking has no guests. Add at least 1 adult."], []
    if b["Adults"] == 0:
        return ["Children or babies cannot stay alone. Add at least 1 adult."], []
    if guests > 5:
        return [], [f"{guests:.0f} guests in one booking: H2 has almost no booking with more than 5, "
                    "so the predictions are less reliable."]
    return [], []


def check_date(b):
    month, day, week = b["ArrivalDateMonth"], b["ArrivalDateDayOfMonth"], b["ArrivalDateWeekNumber"]
    weeks = possible_weeks(month, day)
    if not weeks:
        return [f"{month} {day:.0f} does not exist."], []
    if week not in weeks:
        return [f"{month} {day:.0f} is in week {' or '.join(map(str, weeks))}, not week {week:.0f}."], []
    return [], []


def check_nights(b):
    """Every 7 nights in a row have 2 weekend nights and 5 week nights."""
    weekend, week = b["StaysInWeekendNights"], b["StaysInWeekNights"]
    min_week = 5 * (math.ceil(weekend / 2) - 1)
    min_weekend = 2 * (math.ceil(week / 5) - 1)
    if weekend + week == 0:
        return ["The stay has 0 nights. Add at least 1 weekend night or 1 week night."], []
    if week < min_week:
        return [f"{weekend:.0f} weekend nights need at least {min_week} week nights between them (got {week:.0f})."], []
    if weekend < min_weekend:
        return [f"{week:.0f} week nights need at least {min_weekend} weekend nights between them "
                f"(got {weekend:.0f})."], []
    return [], []


def check_waiting(b):
    if b["DaysInWaitingList"] > b["LeadTime"]:
        return [f"The booking waited {b['DaysInWaitingList']:.0f} days but was made only "
                f"{b['LeadTime']:.0f} days before arrival."], []
    return [], []


def check_price(b):
    free = b["MarketSegment"] == "Complementary"
    if b["ADR"] == 0 and not free:
        return ["The price is 0. Only bookings of the Complementary segment are free."], []
    if b["ADR"] > 0 and free:
        return [], ["Complementary bookings are normally free, but this one has a price."]
    return [], []


def check_segment(b):
    warnings = []
    if b["MarketSegment"] == "Complementary":
        warnings.append("The ADR model learned from paid bookings only, so its price does not apply "
                        "to a Complementary (free) stay.")
    if b["MarketSegment"] in ("Online TA", "Offline TA/TO") and b["Agent"] == "None":
        warnings.append(f"{b['MarketSegment']} bookings normally come from a travel agent, but Agent is None.")
    return [], warnings


def check_history(b):
    """H2 has a few of these bookings, so they are not blocked."""
    if not b["IsRepeatedGuest"] and b["PreviousBookingsNotCanceled"] > 0:
        return [], ["The guest has previous bookings but is not marked as a repeated guest."]
    if b["IsRepeatedGuest"] and b["PreviousBookingsNotCanceled"] + b["PreviousCancellations"] == 0:
        return [], ["The guest is marked as repeated but has no previous bookings."]
    return [], []


# rule -> the fields it compares
RULES = {
    check_guests: ["Adults", "Children", "Babies"],
    check_date: ["ArrivalDateMonth", "ArrivalDateDayOfMonth", "ArrivalDateWeekNumber"],
    check_nights: ["StaysInWeekendNights", "StaysInWeekNights"],
    check_waiting: ["DaysInWaitingList", "LeadTime"],
    check_price: ["ADR", "MarketSegment"],
    check_segment: ["MarketSegment", "Agent"],
    check_history: ["IsRepeatedGuest", "PreviousBookingsNotCanceled", "PreviousCancellations"],
}


def check_booking(booking, features=CLASSIFICATION_FEATURES):
    """Check the fields one task needs. Return (clean booking, errors, warnings)."""
    missing = [c for c in features if c not in booking]
    if missing:
        return booking, [f"Missing booking fields: {', '.join(missing)}."], []
    b = {c: booking[c] for c in features}
    b["Agent"] = clean_agent(b["Agent"])

    field_errors = check_fields(b)
    errors, warnings = list(field_errors.values()), []
    for rule, fields in RULES.items():
        # A rule needs valid single fields. ADR is not an input of the regression, so it can be absent.
        # The number of children may be too high and still be compared with the number of adults.
        if all(f in b and (f not in field_errors or (rule is check_guests and is_number(b[f]))) for f in fields):
            rule_errors, rule_warnings = rule(b)
            errors += rule_errors
            warnings += rule_warnings
    return b, errors, warnings


def valid_booking(booking, features):
    """Return (clean booking, warnings), or raise InvalidBooking with every problem found."""
    b, errors, warnings = check_booking(booking, features)
    if errors:
        raise InvalidBooking(errors)
    return b, warnings


def read_booking(path):
    """Read a booking from a JSON file, with a clear message if the file is wrong."""
    try:
        booking = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except OSError:
        raise InvalidBooking([f"Cannot read the file {path}."]) from None
    except ValueError as error:
        raise InvalidBooking([f"{path} is not valid JSON: {error}"]) from None
    if not isinstance(booking, dict):
        raise InvalidBooking([f"{path} must hold one booking: {{\"LeadTime\": 60, ...}}."])
    return booking
