"""Frozen byte-level binding diagnostic, independent of training and the DCP gate."""
from __future__ import annotations

from random import Random

LENGTH = 4096
# (name A, name B, byte offset of B). At each depth B precedes A twice.
# Every name occurs once in each role. Trials 0 and 3 share letters, 1 and 2 do not.
_CASES = {
    10: (("acorn", "birch", 171), ("maple", "fjord", 2656),
         ("basil", "comet", 89), ("cedar", "raven", 1329)),
    50: (("grove", "acorn", 3472), ("birch", "plume", 485),
         ("flint", "cedar", 2701), ("raven", "basil", 1362)),
    90: (("plume", "maple", 880), ("peach", "flint", 3871),
         ("fjord", "peach", 2277), ("comet", "grove", 3942)),
}
HELD_OUT_NAMES = tuple(sorted(a for group in _CASES.values() for a, _, _ in group))
_TEMPLATES = (
    ("The locker marked {} uses the code {}.\n", "Which code opens {}?\nAnswer: "),
    ("The passcode for {} is {}.\n", "Give the passcode for {}.\nPasscode: "),
    ("The clerk assigned {} the key {}.\n", "Look up {} in the log.\nKey: "),
)
_FILLER = (
    "The morning ferry carried fresh bread across the bay.",
    "Rain left small pools on the garden path.",
    "A boat drifted past the old stone bridge.",
    "The children tied ribbons to their baskets.",
    "Warm light fell across the kitchen table.",
    "The baker washed the mixing bowls before lunch.",
    "Several birds settled on the roof of the shed.",
    "A blue chair stood beside the open window.",
    "The wind eased.",
    "A bell rang.",
)


def _filler(rng: Random, size: int) -> str:
    """Fill a fixed span with complete sentences and end on a fresh line."""
    parts = []
    remaining = size
    while choices := [line for line in _FILLER if len(line) < remaining]:
        sentence = rng.choice(choices)
        parts.append(sentence)
        remaining -= len(sentence) + 1
    return " ".join(parts).ljust(size - 1) + "\n"


def binding_case(depth: int, trial: int) -> tuple[list[list[int]], tuple[str, ...]]:
    """Return single A, paired A/B, and value-swapped A/B for a fixed 4K case."""
    if depth not in _CASES or trial not in range(4):
        raise ValueError("Expected depth 10, 50 or 90 and trial 0 through 3")
    left, right, peer = _CASES[depth][trial]
    record, query = _TEMPLATES[(tuple(_CASES).index(depth) + trial) % 3]
    rng = Random(f"viesi-binding-v1/{depth}/{trial}")
    a, b = map(str, rng.sample(range(1_000_000, 10_000_000), 2))
    if trial >= 2:
        b = a[:2] + b[2:]

    anchor = LENGTH * depth // 100
    width = len(record.format(left, a))
    first, last = sorted((anchor, peer))
    prefix = _filler(rng, first)
    gap = _filler(rng, last - first - width)
    suffix = _filler(rng, LENGTH - last - width - len(query.format(left)))
    blank = _filler(rng, width)

    def render(name, value, other=None):
        one = record.format(left, value)
        two = record.format(right, other) if other is not None else blank
        if peer < anchor:
            one, two = two, one
        return list((prefix + one + gap + two + suffix + query.format(name)).encode("ascii"))

    prompts = [render(left, a), render(left, a, b), render(right, a, b),
               render(left, b, a), render(right, b, a)]
    return prompts, (a, a, b, b, a)
