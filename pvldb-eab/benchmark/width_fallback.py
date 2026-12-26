"""Verify a proposed width and search alternatives within a deployment budget."""
from bisect import bisect_left
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import chain
from operator import index


@dataclass(frozen=True)
class WidthDecision:
    width: int | None
    checked: tuple[int, ...]


def select_width(
    proposal: int | None,
    allowed_widths: Sequence[int],
    passes: Callable[[int], bool],
) -> WidthDecision:
    """Choose the first width that passes measured quality on the fallback set.

    The caller supplies widths in increasing order and filters them to the
    allowed deployment budget. The callback may check multiple task floors.
    Any final evaluation queries must stay outside the callback.
    """
    widths = tuple(map(index, allowed_widths))
    if any(w <= 0 for w in widths) or any(a >= b for a, b in zip(widths, widths[1:])):
        raise ValueError('allowed widths must be positive and strictly increasing')
    start = bisect_left(widths, index(proposal)) if proposal is not None else 0
    checked = []
    for width in chain(widths[start:], widths[:start]):
        checked.append(width)
        if passes(width):
            return WidthDecision(width, tuple(checked))
    return WidthDecision(None, tuple(checked))
