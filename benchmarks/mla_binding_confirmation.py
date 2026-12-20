"""Independent, frozen 4K confirmation prompts. No model or training dependencies."""
from __future__ import annotations

from itertools import product
from random import Random


LENGTH = 4096
# Each row specifies two equal-width words, whether B comes first, and the
# exact number of shared leading digits. Each word is used in only one case.
_CASES = {
    10: (("atlas", "crown", True, 0), ("castle", "meadow", False, 2),
         ("compass", "freight", False, 0), ("bluebell", "magazine", True, 3)),
    50: (("planet", "ripple", False, 3), ("cricket", "mariner", True, 0),
         ("painting", "fountain", True, 2), ("bison", "flute", False, 0)),
    90: (("blanket", "gravity", False, 0), ("airplane", "goldfish", True, 2),
         ("guise", "radar", True, 0), ("beacon", "island", False, 3)),
}
HELD_OUT_NAMES = tuple(word for group in _CASES.values() for a, b, _, _ in group for word in (a, b))
_TEMPLATES = (
    ("At the shelter, {} was given {}.\n", "What number did {} get?\nNumber: "),
    ("The slip under {} reads {}.\n", "Read the slip under {}.\nReference: "),
    ("Cabinet {} unlocks with {}.\n", "How do I unlock {}?\nPIN: "),
    ("The badge for {} bears {}.\n", "Copy the number on {}'s badge.\nDigits: "),
    ("On the roster, {} has ID {}.\n", "What ID appears by {} on the roster?\nID: "),
    ("The museum logged {} as {}.\n", "Find the entry for {}.\nCatalogue number: "),
)


def _sentences():
    subjects = ("We", "A guide", "The staff", "An intern", "The curators", "My colleague",
                "The volunteers", "The new assistants")
    actions = ("sat down", "worked", "took a break", "had lunch", "checked the schedule",
               "looked around", "paused for tea", "unpacked the boxes", "printed the handouts",
               "reviewed the exhibition plans", "rearranged the display cases")
    endings = ("", " at noon", " on Friday", " in the lobby", " during the festival",
               " before the lecture", " after the talk", " near the entrance", " on a quiet afternoon")
    by_width = {}
    for subject, action, ending in product(subjects, actions, endings):
        line = f"{subject} {action}{ending}."
        by_width.setdefault(len(line) + 1, []).append(line)
    return by_width


_FILLER = _sentences()


def _paragraph(rng, size):
    """Choose whole sentences to fit the byte budget, including the final newline."""
    sentences = []
    while size not in _FILLER:
        width = rng.choice([n for n in _FILLER if n <= size - 24])
        sentences.append(rng.choice(_FILLER[width]))
        size -= width
    sentences.append(rng.choice(_FILLER[size]))
    return " ".join(sentences) + "\n"


def binding_case(depth: int, trial: int) -> tuple[list[list[int]], tuple[str, ...]]:
    """Return single A, original A/B, swapped A/B and each expected seven-digit string."""
    if depth not in _CASES or trial not in range(4):
        raise ValueError("Expected depth 10, 50 or 90 and trial 0 through 3")
    left, right, peer_first, shared = _CASES[depth][trial]
    record, query = _TEMPLATES[(4 * tuple(_CASES).index(depth) + trial) % len(_TEMPLATES)]
    rng = Random(f"confirmation-39127:{depth}:{trial}")
    a = str(rng.randrange(1_000_000, 10_000_000))
    b = a
    while a[shared] == b[shared]:
        b = a[:shared] + str(rng.randrange(1_000_000, 10_000_000))[shared:]

    anchor = LENGTH * depth // 100
    # Leave room for a complete paragraph on either side of each record.
    peer = rng.randint(120, anchor - 128) if peer_first else rng.randint(anchor + 128, LENGTH - 196)
    first, last = sorted((anchor, peer))
    width = len(record.format(left, a))
    prefix = _paragraph(rng, first)
    middle = _paragraph(rng, last - first - width)
    suffix = _paragraph(rng, LENGTH - last - width - len(query.format(left)))
    neutral = _paragraph(rng, width)

    def render(word, primary, secondary=None):
        x = record.format(left, primary)
        y = neutral if secondary is None else record.format(right, secondary)
        if peer_first:
            x, y = y, x
        return list((prefix + x + middle + y + suffix + query.format(word)).encode("ascii"))

    return [render(left, a), render(left, a, b), render(right, a, b),
            render(left, b, a), render(right, b, a)], (a, a, b, b, a)
