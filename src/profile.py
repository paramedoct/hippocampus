from __future__ import annotations

import re

NAME_INTRODUCTION = re.compile(
    r"(?:my name is|i go by|(?:please )?call me)\s+(.+?)[.!]?", re.IGNORECASE
)
NAME = re.compile(r"[^\W\d_]+(?:[-’'][^\W\d_]+)*(?: [^\W\d_]+(?:[-’'][^\W\d_]+)*){0,3}")
NAME_QUESTION = re.compile(
    r"(?:what(?:['’]s| is) my (?:preferred )?name|do you (?:know|remember) my name|"
    r"what (?:do|should) you call me)[?.!]*",
    re.IGNORECASE,
)


def preferred_name_from(text: str) -> str | None:
    match = NAME_INTRODUCTION.fullmatch(text.strip())
    if match is None:
        return None
    name = match[1].strip()
    if not NAME.fullmatch(name) or set(name.casefold().split()) & {
        "not",
        "and",
        "or",
        "back",
        "later",
        "tomorrow",
        "tonight",
        "please",
    }:
        return None
    return name


def asks_preferred_name(text: str) -> bool:
    return NAME_QUESTION.fullmatch(text.strip()) is not None
