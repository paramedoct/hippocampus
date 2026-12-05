from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

DATE_PATTERN = re.compile(
    r"(?P<iso>(?<![0-9A-Za-z])\d{4}-\d{2}-\d{2}(?![0-9A-Za-z]))"
    r"|(?P<year>\d{4})년\s*(?P<month>\d{1,2})월\s*(?P<day>\d{1,2})일"
    r"|(?P<relative>오늘(?!날)|내일(?!\s*모레)|(?<!그)어제|\b(?:today|tomorrow|yesterday)\b)",
    re.IGNORECASE,
)
DAY_OFFSETS = {
    "오늘": 0,
    "today": 0,
    "내일": 1,
    "tomorrow": 1,
    "어제": -1,
    "yesterday": -1,
}
CLOCK_PATTERN = re.compile(
    r"(?<!\d)(?:(?P<ko_period>오전|오후)\s*(?P<ko_hour>\d{1,2})\s*시"
    r"(?:\s*(?P<ko_minute>\d{1,2})\s*분)?"
    r"|(?P<en_hour>\d{1,2}):(?P<en_minute>\d{2})\s*(?P<en_period>[ap]\.?m\.?)?"
    r"|(?P<short_hour>\d{1,2})\s*(?P<short_period>[ap]\.?m\.?))(?![\dA-Za-z])",
    re.IGNORECASE,
)
PREVIOUS_VALUE = re.compile(
    r"바뀌기\s*전|변경\s*전|수정\s*전|\b(?:before (?:it|the .+?) changed|"
    r"before the change|prior to the change|previous(?:ly)? scheduled)\b",
    re.IGNORECASE,
)
SPOKEN_DATE = re.compile(
    r"말(?:한|했던|했어|했지)|얘기(?:한|했던|했어|했지)|언급(?:한|했던|했어|했지)"
    r"|\bdid (?:i|we) (?:mention|say|tell)\b|\b(?:i|we) mentioned\b",
    re.IGNORECASE,
)
WEEKDAYS = tuple(
    zip(
        "월화수목금토일",
        ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"),
        strict=True,
    )
)


def mentioned_weekdays(text: str) -> set[str]:
    return {
        english
        for korean, english in WEEKDAYS
        if f"{korean}요일" in text or re.search(rf"\b{english}\b", text, re.IGNORECASE)
    }


def explicit_date(text: str, anchor: date) -> date | None:
    days = {date_from_match(match, anchor) for match in DATE_PATTERN.finditer(text)}
    return next(iter(days)) if len(days) == 1 else None


def memory_timezone() -> ZoneInfo:
    configured = os.getenv("HIPPOCAMPUS_TIMEZONE")
    if configured:
        try:
            return ZoneInfo(configured)
        except KeyError as error:
            raise ValueError(f"Unknown memory time zone: {configured}") from error
    try:
        key = Path("/etc/localtime").resolve().relative_to("/usr/share/zoneinfo")
        return ZoneInfo(str(key))
    except (ValueError, KeyError):
        return ZoneInfo("UTC")


def date_from_match(match: re.Match[str], anchor: date | None) -> date | None:
    try:
        if match["relative"]:
            if anchor is not None:
                return anchor + timedelta(
                    days=DAY_OFFSETS[match["relative"].casefold()]
                )
        elif match["iso"]:
            return date.fromisoformat(match["iso"])
        else:
            return date(int(match["year"]), int(match["month"]), int(match["day"]))
    except (ValueError, OverflowError):
        return None
    return None


def clock_from_match(match: re.Match[str]) -> str | None:
    hour = int(match["ko_hour"] or match["en_hour"] or match["short_hour"])
    minute = int(match["ko_minute"] or match["en_minute"] or 0)
    period = match["ko_period"] or match["en_period"] or match["short_period"]
    if period:
        if not 1 <= hour <= 12:
            return None
        afternoon = period.casefold().startswith("p") or period == "오후"
        hour = hour % 12 + (12 if afternoon else 0)
    try:
        return time(hour, minute).isoformat(timespec="minutes")
    except ValueError:
        return None


@dataclass(frozen=True)
class EventTime:
    event_date: str | None = None
    event_time: str | None = None
    event_timezone: str | None = None


def combine_event_times(first: EventTime, second: EventTime) -> EventTime | None:
    values = (
        (first.event_date, second.event_date),
        (first.event_time, second.event_time),
        (first.event_timezone, second.event_timezone),
    )
    if any(left and right and left != right for left, right in values):
        return None
    return EventTime(*(left or right for left, right in values))


def later_mention(first: str, second: str) -> str | None:
    try:
        left, right = (
            datetime.fromisoformat(value.replace("Z", "+00:00"))
            for value in (first, second)
        )
    except ValueError:
        return None
    if left.tzinfo is None:
        left = left.replace(tzinfo=timezone.utc)
    if right.tzinfo is None:
        right = right.replace(tzinfo=timezone.utc)
    if left == right:
        return None
    return second if right > left else first


def event_time_from_excerpt(
    excerpt: str, spoken_at: str, zone: ZoneInfo, previous: EventTime = EventTime()
) -> EventTime:
    dates = list(DATE_PATTERN.finditer(excerpt))
    clocks = list(CLOCK_PATTERN.finditer(excerpt))
    anchor = None
    try:
        instant = datetime.fromisoformat((spoken_at or "").replace("Z", "+00:00"))
        if instant.tzinfo is not None:
            anchor = instant.astimezone(zone).date()
    except ValueError:
        pass
    day = previous.event_date
    if dates:
        values = {date_from_match(match, anchor) for match in dates}
        selected = next(iter(values)) if len(values) == 1 else None
        day = selected.isoformat() if selected is not None else None
    clock = previous.event_time
    if clocks:
        times = {clock_from_match(match) for match in clocks}
        clock = next(iter(times)) if len(times) == 1 else None
    zone_key = zone.key if dates or clocks else previous.event_timezone
    return EventTime(day, clock, zone_key if day or clock else None)


@dataclass(frozen=True)
class DateFilter:
    basis: Literal["spoken", "event"]
    day: date
    zone: ZoneInfo

    def utc_bounds(self) -> tuple[str, str]:
        start = datetime.combine(self.day, time.min, self.zone)
        end = datetime.combine(self.day + timedelta(days=1), time.min, self.zone)
        return (
            start.astimezone(timezone.utc).isoformat(),
            end.astimezone(timezone.utc).isoformat(),
        )
