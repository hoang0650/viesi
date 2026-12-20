"""Frozen 4K minimal pairs. Each question changes a single ASCII letter."""
from random import Random

from benchmarks.mla_four_confirmation import _gap


LENGTHS, TRIALS = (4096,), 12
_WORDS = (
    # Same prefix, different last letter.
    ("stare", "stark", "stars", "start"), ("plane", "plank", "plans", "plant"),
    ("shard", "share", "shark", "sharp"), ("stead", "steak", "steal", "steam"),
    # Same suffix, different first letter.
    ("fight", "might", "night", "sight"), ("bound", "found", "round", "sound"),
    ("batch", "catch", "match", "watch"), ("beach", "leach", "reach", "teach"),
    # Same prefix and suffix, different interior letter.
    ("balls", "bells", "bills", "bulls"), ("cakes", "capes", "cases", "caves"),
    ("beads", "beams", "beans", "bears"), ("skill", "spill", "still", "swill"),
)
_TEMPLATES = (
    ("The programme puts {} in slot {}.\n", "Which slot is for {}?\nSlot: "),
    ("Rehearsal {} uses room {}.\n", "Where is {} rehearsed?\nRoom: "),
    ("Script {} has number {}.\n", "Give the number for {}.\nScript: "),
    ("For scene {}, select cue {}.\n", "Which cue goes with {}?\nCue: "),
)


def four_record_case(length: int, trial: int) -> tuple[list[list[int]], tuple[str, ...]]:
    """Four questions per register. Odd trials share the first two answer digits."""
    if length not in LENGTHS or trial not in range(TRIALS):
        raise ValueError("Expected length 4096 and trial 0 through 11")
    names = _WORDS[trial]
    record, question = _TEMPLATES[(trial + trial // 4) % 4]
    rng = Random(f"theatre-minimal-pairs:397523:{trial}")
    prefix = str(rng.randrange(10, 100)) if trial % 2 else ""
    digits = rng.sample(range(1, 10), 4)
    codes = tuple(prefix + str(d) + "".join(rng.choices("0123456789", k=6 - len(prefix))) for d in digits)
    text = ""
    bands = ((150, 560), (930, 1660), (2070, 2980), (3420, 3860))
    for i, (lo, hi) in zip(rng.sample(range(4), 4), bands, strict=True):
        text += _gap(rng, rng.randint(lo, hi) - len(text)) + record.format(names[i], codes[i])
    text += _gap(rng, length - len(text) - len(question.format(names[0])))
    return [list((text + question.format(name)).encode("ascii")) for name in names], codes
