"""Frozen 4K theatre-register confirmation. Score the seven digits exactly."""
from itertools import permutations
from random import Random


LENGTHS, TRIALS = (4096,), 12
_WORDS = (
    ("apple", "blade", "charm", "frost"), ("apron", "berry", "cello", "globe"),
    ("piano", "river", "magic", "coral"), ("arrow", "brick", "glove", "prism"),
    ("artist", "beaver", "candle", "forest"), ("anchor", "bridge", "guitar", "rabbit"),
    ("animal", "basket", "carpet", "fossil"), ("almond", "button", "circle", "pickle"),
    ("airport", "boulder", "chimney", "giraffe"), ("apricot", "balloon", "cabinet", "feather"),
    ("allspice", "bracelet", "campfire", "flamingo"), ("armchair", "backpack", "cupboard", "mushroom"),
)
_PAIRS = (
    ("The booking for {} lists seat {}.\n", "Which seat is for {}?\nSeat: "),
    ("Cast label {} has serial {}.\n", "Return the serial on {}.\nSerial: "),
    ("The prop called {} is tagged {}.\n", "What tag belongs to {}?\nTag: "),
    ("Wardrobe put {} in bin {}.\n", "Find the bin for {}.\nBin number: "),
)
_LINES = (
    "The curtain rose.", "A light dimmed.", "Music filled the hall.", "The audience applauded.",
    "The ushers took their places.", "The actors warmed up backstage.", "A dancer adjusted her costume.",
    "The orchestra tuned up behind the screen.", "A whisper came from the wings.",
    "The pianist turned the page.", "The chorus joined in.", "The stage was quiet.",
    "A spotlight swept across the velvet drapes.", "The director called for a short break.",
    "A violinist tightened the bow.", "The lead actor rehearsed the final speech.",
)
# Fit complete sentences into each gap without padding or cutting off words.
_TAILS = {len(a) + len(b) + len(c) + 3: f"{a} {b} {c}\n" for a, b, c in permutations(_LINES, 3)}


def _gap(rng, size):
    text = ""
    while size - len(text) > 112:
        text += rng.choice(_LINES) + " "
    return text + _TAILS[size - len(text)]


def four_record_case(length: int, trial: int) -> tuple[list[list[int]], tuple[str, ...]]:
    """Return four identical registers differing only in the requested name."""
    if length not in LENGTHS or trial not in range(TRIALS):
        raise ValueError("Expected length 4096 and trial 0 through 11")
    names = _WORDS[trial]
    record, question = _PAIRS[trial % len(_PAIRS)]
    rng = Random(f"playhouse-712839:{trial}")
    codes = [str(n) for n in rng.sample(range(1_000_000, 10_000_000), 4)]
    i, j, k = rng.sample(range(4), 3)
    if trial % 2:
        codes[i] = codes[j][:2] + codes[i][2:]
    if trial % 3 == 0:
        codes[k] = codes[k][:4] + codes[k][3] + codes[k][5:]
    text = ""
    bands = ((150, 560), (930, 1660), (2070, 2980), (3420, 3860))
    for i, (lo, hi) in zip(rng.sample(range(4), 4), bands, strict=True):
        text += _gap(rng, rng.randint(lo, hi) - len(text)) + record.format(names[i], codes[i])
    text += _gap(rng, length - len(text) - len(question.format(names[0])))
    return [list((text + question.format(name)).encode("ascii")) for name in names], tuple(codes)
