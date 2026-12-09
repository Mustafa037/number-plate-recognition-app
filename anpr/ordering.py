"""Turns detected character boxes into plate text.

Sorting by x alone breaks two-row plates (motorcycle and square plates): the
characters of both rows get interleaved. Here boxes are first split into rows
when their vertical centres form two clearly separated groups, then each row
is read left to right.
"""
from __future__ import annotations

from dataclasses import dataclass
from statistics import median


@dataclass(frozen=True)
class CharBox:
    char: str
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float = 1.0

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2

    @property
    def h(self) -> float:
        return self.y2 - self.y1


# A gap between rows larger than this fraction of the median character height
# means the plate has two rows. Characters on one row differ in centre height by
# a few pixels; two rows are separated by roughly a full character height.
ROW_GAP_RATIO = 0.6


def split_rows(boxes: list[CharBox]) -> list[list[CharBox]]:
    """Returns the boxes grouped into one or two rows, top row first."""
    if len(boxes) < 2:
        return [list(boxes)] if boxes else []
    by_y = sorted(boxes, key=lambda b: b.cy)
    gaps = [(by_y[i + 1].cy - by_y[i].cy, i) for i in range(len(by_y) - 1)]
    gap, idx = max(gaps)
    if gap <= ROW_GAP_RATIO * median(b.h for b in boxes):
        return [list(boxes)]
    return [by_y[: idx + 1], by_y[idx + 1:]]


def order_text(boxes: list[CharBox]) -> str:
    """Reads the plate: rows top to bottom, each row left to right."""
    return "".join(b.char for row in split_rows(boxes) for b in sorted(row, key=lambda b: b.cx))
