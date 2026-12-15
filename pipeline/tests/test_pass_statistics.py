"""Tests for pipeline.pass_statistics.

Run from the repo root:  python -m unittest discover -s pipeline/tests -t .

stats-list.txt and stats-pipeline.txt are mlir-opt stderr, captured as recorded in
fixtures/PROVENANCE.md and never edited. A test that needs a broken report derives it
from the list-mode capture in memory.
"""

from __future__ import annotations

import pathlib
import unittest

from pipeline import pass_statistics

FIXTURES = pathlib.Path(__file__).resolve().parent / "fixtures"
StatisticsError = pass_statistics.StatisticsError
BUFFERIZE = pass_statistics.ONE_SHOT_BUFFERIZE

# Read off stats-list.txt by eye, not through the parser. num-cse'd is 4 for two
# erased duplicates: at the pin, CSE counts each pure duplicate twice (PROVENANCE.md).
LIST_STATS = {
    "CSE": {"num-cse'd": 4, "num-dce'd": 1},
    BUFFERIZE: {
        "num-buffer-alloc": 2,
        "num-tensor-in-place": 6,
        "num-tensor-out-of-place": 1,
    },
}


def fixture(name: str) -> str:
    return (FIXTURES / name).read_text()


def drop_line(text: str, line: str) -> str:
    """Remove the one line equal to `line`."""
    lines = text.splitlines(keepends=True)
    assert lines.count(line + "\n") == 1, f"expected exactly one {line!r}"
    lines.remove(line + "\n")
    return "".join(lines)


def drop_section(text: str, pass_name: str) -> str:
    """Remove a pass header and the (S) lines under it."""
    header = "  " + pass_name + "\n"
    assert header in text, f"no section {pass_name!r}"
    kept, skipping = [], False
    for line in text.splitlines(keepends=True):
        if line == header:
            skipping = True
        elif not (skipping and line.startswith("    (S) ")):
            skipping = False
            kept.append(line)
    return "".join(kept)


class ListModeCapture(unittest.TestCase):
    """Parsing and requirement checks on a real two-pass list-mode report."""

    def setUp(self):
        self.text = fixture("stats-list.txt")

    def test_parses_both_passes_exactly(self):
        # Exact equality: no pass or counter missing, extra, or moved, and the
        # apostrophe in num-cse'd survives.
        self.assertEqual(pass_statistics.parse(self.text), LIST_STATS)

    def test_require_returns_the_bufferize_counters_flat(self):
        stats = pass_statistics.parse(self.text)
        got = pass_statistics.require(stats, BUFFERIZE, LIST_STATS[BUFFERIZE])
        self.assertEqual(got, LIST_STATS[BUFFERIZE])

    def test_require_raises_once_bufferize_section_is_deleted(self):
        stats = pass_statistics.parse(drop_section(self.text, BUFFERIZE))
        self.assertEqual(stats, {"CSE": LIST_STATS["CSE"]})
        with self.assertRaisesRegex(StatisticsError, f"No statistics for pass '{BUFFERIZE}'"):
            pass_statistics.require(stats, BUFFERIZE, ["num-buffer-alloc"])

    def test_statistic_before_any_pass_header_raises(self):
        with self.assertRaisesRegex(StatisticsError, "before any pass header"):
            pass_statistics.parse(drop_line(self.text, "  CSE"))

    def test_require_does_not_take_a_counter_from_another_pass(self):
        stats = pass_statistics.parse(self.text)
        with self.assertRaisesRegex(StatisticsError, r"CSE does not contain \['num-buffer-alloc'\]"):
            pass_statistics.require(stats, "CSE", ["num-buffer-alloc"])

    def test_require_with_no_keys_raises(self):
        stats = pass_statistics.parse(self.text)
        with self.assertRaisesRegex(StatisticsError, "no keys"):
            pass_statistics.require(stats, BUFFERIZE, [])

    def test_duplicate_statistic_raises(self):
        line = "    (S) 1 num-dce'd - Number of operations DCE'd\n"
        with self.assertRaisesRegex(StatisticsError, r"duplicate statistic CSE\.num-dce'd"):
            pass_statistics.parse(self.text.replace(line, line + line))

    def test_duplicate_pass_raises(self):
        text = self.text.replace(f"  {BUFFERIZE}\n", "  CSE\n")
        with self.assertRaisesRegex(StatisticsError, "duplicate pass"):
            pass_statistics.parse(text)

    def test_pass_header_without_statistics_raises(self):
        text = self.text
        for line in ("    (S) 4 num-cse'd - Number of operations CSE'd",
                     "    (S) 1 num-dce'd - Number of operations DCE'd"):
            text = drop_line(text, line)
        with self.assertRaisesRegex(StatisticsError, r"any statistics for \['CSE'\]"):
            pass_statistics.parse(text)

    def test_empty_report_parses_empty_and_require_raises(self):
        # A build without LLVM_ENABLE_STATS prints the banner and no body
        # (PassStatistics.cpp:65): absence must surface in require().
        banner = "".join(self.text.splitlines(keepends=True)[:3])
        stats = pass_statistics.parse(banner + "\n")
        self.assertEqual(stats, {})
        with self.assertRaisesRegex(StatisticsError, "empty report"):
            pass_statistics.require(stats, BUFFERIZE, ["num-buffer-alloc"])

    def test_missing_report_raises(self):
        for text in ("", "error: something else went wrong\n"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(StatisticsError, "No pass statistics report"):
                    pass_statistics.parse(text)

    def test_two_reports_raise(self):
        with self.assertRaisesRegex(StatisticsError, "2 statistics reports"):
            pass_statistics.parse(self.text + self.text)

    def test_right_aligned_values_parse(self):
        # The capture's values are all one digit. With a two-digit value,
        # "(S) %*u" (PassStatistics.cpp:51) right-aligns the others.
        text = (self.text
                .replace("    (S) 2 num-buffer-alloc", "    (S)  2 num-buffer-alloc")
                .replace("    (S) 6 num-tensor-in-place", "    (S) 16 num-tensor-in-place")
                .replace("    (S) 1 num-tensor-out-of-place", "    (S)  1 num-tensor-out-of-place"))
        self.assertEqual(pass_statistics.parse(text)[BUFFERIZE], {
            "num-buffer-alloc": 2,
            "num-tensor-in-place": 16,
            "num-tensor-out-of-place": 1,
        })


class PipelineModeCapture(unittest.TestCase):
    """The parser reads list mode only. The same run in pipeline mode prints pass
    headers at column 0, and must not parse."""

    def test_rejected(self):
        with self.assertRaisesRegex(StatisticsError, "list-mode report line"):
            pass_statistics.parse(fixture("stats-pipeline.txt"))


if __name__ == "__main__":
    unittest.main()
