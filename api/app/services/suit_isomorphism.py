"""Board-relative suit isomorphism for the live re-solve hand grid (dose ISO).

WHY. ``NEXUS_GRID_K=ALL`` holds every physical combo (1128 rows
per player on a turn) so the re-solve can see suits; the cost is a 2p turn
solve of 8-10 s on 8 cores against a 6 s decision window, and both
the leaf fill and the CFR scale with rows. Two combos that differ only by a
relabelling of suits that can never make a flush are strategically
identical, so one row can stand for all of them with the summed weight.

THE RULE. A suit is *flush-relevant* on a board when a flush in that suit is
still reachable by the river: a 5-card board needs at least 3 cards of the
suit, a 4-card board at least 2, a 3-card board at least 1. Flush-relevant
suits are never relabelled. Every other suit is *pooled*; pooled suits are
interchangeable. Two live combos are ISO-equivalent when a permutation of the
pooled suits maps one onto the other with a live image (no board card). The
canonical form of a combo is the lexicographically smallest live image over
all pooled-suit permutations.

EXACTNESS. Showdown strength never depends on a pooled suit (it cannot
complete a flush by the river), and card removal is symmetric under the
class-weight seeding (a class's weight is split evenly over its live combos),
so a row's value is the value of every combo it stands for. The one stated
approximation: a pooled suit with one board card on the turn differs from
another pooled suit only in WHICH specific card is dead, which the symmetric
seeding makes immaterial.

A strict board-preserving permutation rule was considered first and rejected:
on a typical turn (9d 2d 7s Jh) every suit has a distinct board signature and
nothing collapses.

Card ints are ``rank * 4 + suit`` with the suit order c, d, h, s
(``app.services.hand_grid._SUIT_ORDER``).
"""
from __future__ import annotations

import functools
import itertools
from typing import Dict, FrozenSet, List, Sequence, Tuple

Combo = Tuple[int, int]

DEAD = 52  # above every card, so it sorts last

# Board cards of a suit needed for a flush to remain reachable by the river,
# by board length. Shorter boards (never used for a postflop grid) fall back
# to "any board card of the suit keeps it relevant".
_FLUSH_RELEVANT_MIN_BY_BOARD_LEN: Dict[int, int] = {5: 3, 4: 2, 3: 1}


def flush_relevant_suits(board: Sequence[int]) -> FrozenSet[int]:
    """Suits in which a flush is still reachable by the river."""
    counts = [0, 0, 0, 0]
    for card in board:
        counts[int(card) & 3] += 1
    need = _FLUSH_RELEVANT_MIN_BY_BOARD_LEN.get(len(board), 1)
    return frozenset(suit for suit in range(4) if counts[suit] >= need)


def pooled_suits(board: Sequence[int]) -> Tuple[int, ...]:
    """The interchangeable (flush-irrelevant) suits, ascending."""
    relevant = flush_relevant_suits(board)
    return tuple(suit for suit in range(4) if suit not in relevant)


@functools.lru_cache(maxsize=256)
def _board_images(board: Tuple[int, ...]) -> Tuple[Tuple[int, ...], ...]:
    """For each permutation of the pooled suits, the image of every card.

    ``images[i][card]`` is the relabelled card, or ``DEAD`` when the image is a
    board card.
    """
    blocked = frozenset(board)
    pooled = pooled_suits(board)
    images = []
    for permutation in itertools.permutations(pooled):
        suit_map = dict(zip(pooled, permutation))
        cards = (((card >> 2) << 2) | suit_map.get(card & 3, card & 3) for card in range(52))
        images.append(tuple(DEAD if card in blocked else card for card in cards))
    return tuple(images)


def canonical_combo(c0: int, c1: int, board: Sequence[int]) -> Combo:
    """Canonical ``(c0, c1)`` with ``c0 < c1`` under the ISO rule.

    Lexicographically smallest live image of the combo over every permutation
    of the pooled suits; flush-relevant suits are never touched. Idempotent,
    and equal for exactly the combos that are ISO-equivalent.
    """
    cards = tuple(int(card) for card in board)
    combo: Combo = (int(c0), int(c1)) if c0 < c1 else (int(c1), int(c0))
    if combo[0] in cards or combo[1] in cards:
        raise ValueError(f"combo {combo} collides with the board")
    best = combo
    for image in _board_images(cards):
        a, b = image[combo[0]], image[combo[1]]
        if a > b:
            a, b = b, a
        if b != DEAD and (a, b) < best:
            best = (a, b)
    return best


def group_by_canonical(
    combos: Sequence[Combo], board: Sequence[int],
) -> List[Tuple[Combo, List[Combo]]]:
    """Group live combos by canonical form, in ascending canonical order.

    Returns ``[(canonical, [members...]), ...]``; members keep their input
    order. The canonical combo is always one of its own members.
    """
    groups: Dict[Combo, List[Combo]] = {}
    for combo in combos:
        key = canonical_combo(combo[0], combo[1], board)
        groups.setdefault(key, []).append((int(combo[0]), int(combo[1])))
    return [(key, groups[key]) for key in sorted(groups)]
