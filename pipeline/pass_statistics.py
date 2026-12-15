"""Parses statistics on pass

These statistics are acquired from the output of -mlir-pass-statistics 
if and only if its display flag is set to list. 
Format derived from PassStatistics.cpp:31, 51, 59-100.
"""

from __future__ import annotations
from collections.abc import Iterable
import re

_TITLE = "... Pass statistics report ..."
_RULER: re.Pattern[str] = re.compile(r"===-+===")
_PASS_HEADER: re.Pattern[str] = re.compile(r"  (?P<name>\S+)")
_STAT: re.Pattern[str] = re.compile(r"    \(S\) +(?P<value>\d+) (?P<name>\S+) +- .*")
ONE_SHOT_BUFFERIZE = "OneShotBufferizePass"

class StatisticsError(ValueError):
    pass

def require(stats: dict[str, dict[str, int]], pass_name: str, keys: Iterable[str]) -> dict[str, int]:
    """Specify required field (keys) for a given pass_name. Returns key-value pairs or raises on absence."""

    required = list(keys)
    if not required:
        raise StatisticsError("require() called with no keys")
    if pass_name not in stats:
        present = sorted(stats) or "empty report"
        raise StatisticsError(f"No statistics for pass {pass_name!r}; passes present: {present}")
    
    section = stats[pass_name]
    missing = [k for k in required if k not in section]
    if missing:
        raise StatisticsError(f"{pass_name} does not contain {missing}; Keys found in section: {sorted(section)}")
    
    return {k: section[k] for k in required}

def parse(text: str) -> dict[str, dict[str, int]]:
    """Parse entire report from -mlir-pass-statistics and return info in key, value pairs"""

    result: dict[str, dict[str, int]] = {}
    current: str | None = None
    for line_num, line_text in _get_body(text.splitlines()):
        header = _PASS_HEADER.fullmatch(line_text)
        stat = _STAT.fullmatch(line_text)
        if header:
            current = header["name"]
            if current in result:
                raise StatisticsError(f"duplicate pass detected on line {line_num}: {current!r}")
            result[current] = {}
        elif stat:
            if current is None:
                raise StatisticsError(f"line {line_num}: statistic appears before any pass header: {line_text!r}")
            name = stat["name"]
            if name in result[current]:
                raise StatisticsError(f"line {line_num}: duplicate statistic {current}.{name}")
            result[current][name] = int(stat["value"])
        else:
            raise StatisticsError(f"line {line_num} does not appear to be a list-mode report line: {line_text!r}")

    empty = [p for p, stat in result.items() if not stat]
    if empty:
        raise StatisticsError(f"Could not find any statistics for {empty}")

    return result

def _get_body(lines: list[str]) -> list[tuple[int, str]]:
    "Get content between banner and closing line"
    titles = [i for i, line in enumerate(lines) if line.strip() == _TITLE]
    if not titles:
        raise StatisticsError("No pass statistics report received. Did you run with -mlir-pass-statistics?")
    if len(titles) > 1:
        raise StatisticsError(f"{len(titles)} statistics reports parsed; expected only one.")
    ruler = titles[0] + 1
    if ruler >= len(lines) or not _RULER.fullmatch(lines[ruler]):
        raise StatisticsError(f"line {ruler + 1}: expected closing rule (===) after report title")
    
    body = []
    for i in range(ruler + 1, len(lines)):
        if not lines[i].strip():
            break
        body.append((i + 1, lines[i]))
    return body