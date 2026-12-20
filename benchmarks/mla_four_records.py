"""Frozen four-way byte-token diagnostic with matched 4K through 32K prompts."""
from __future__ import annotations

from itertools import product
from random import Random


LENGTHS = (4096, 8192, 16384, 32768)
TRIALS = 12
_WORDS = (
    ("alarm", "bunny", "geese", "photo"),
    ("banana", "cheese", "murmur", "pillow"),
    ("buddy", "cheek", "floor", "paint"),
    ("blend", "fifth", "grass", "mummy"),
    ("ballad", "growth", "museum", "picnic"),
    ("buggy", "chips", "front", "medal"),
    ("array", "bloom", "guest", "pinch"),
    ("avocado", "billing", "freezer", "pushups"),
    ("asset", "bumpy", "flood", "icing"),
    ("bottom", "church", "galaxy", "inside"),
    ("attic", "books", "green", "plump"),
    ("ankle", "boost", "mimic", "puppy"),
)
_TEMPLATES = (
    ("Manifest row {} shows {}.\n", "Which number is on row {}?\nManifest: "),
    ("Shipment {} travels as {}.\n", "Track shipment {} by number.\nTracking: "),
    ("For crate {}, use seal {}.\n", "Supply the seal for {}.\nSeal: "),
    ("Vessel {} sails under {}.\n", "Identify {} by its number.\nNo.: "),
    ("The berth of {} is {}.\n", "Where does {} dock?\nBerth: "),
    ("Cargo {} bears stamp {}.\n", "Report the stamp on {}.\nStamp number: "),
)


def _sentences():
    subjects = ("The tide", "Heavy rain", "A strong current", "The surf", "An offshore wind",
                "A sudden gust", "The coastal breeze", "A passing storm", "The rising swell")
    actions = ("shifted the sand", "scattered the reeds", "moved the driftwood", "tossed the kelp",
               "disturbed the gulls", "stirred the water", "rocked the buoys", "drenched the rocks")
    endings = ("", " along the shore", " at dusk", " beneath the pier", " near the inlet",
               " just before dawn", " around the headland", " beyond the breakwater")
    by_width = {}
    for subject, action, ending in product(subjects, actions, endings):
        line = f"{subject} {action}{ending}."
        by_width.setdefault(len(line) + 1, []).append(line)
    return by_width


_FILLER = _sentences()


def _paragraph(trial, gap, size):
    # Independent streams keep the beginning of each gap stable as it grows.
    rng = Random(f"harbour-background:8631:{trial}:{gap}")
    sentences = []
    while size not in _FILLER:
        width = rng.choice([n for n in _FILLER if n <= size - 32])
        sentences.append(rng.choice(_FILLER[width]))
        size -= width
    sentences.append(rng.choice(_FILLER[size]))
    return " ".join(sentences) + "\n"


def four_record_case(length: int, trial: int) -> tuple[list[list[int]], tuple[str, ...]]:
    """Ask about each record in turn. Only the queried word differs within a case."""
    if length not in LENGTHS or trial not in range(TRIALS):
        raise ValueError("Expected a registered length and trial 0 through 11")
    names = _WORDS[trial]
    record, question = _TEMPLATES[trial % len(_TEMPLATES)]
    rng = Random(f"harbour-register:55209:{trial}")
    codes = [str(n) for n in rng.sample(range(1_000_000, 10_000_000), 4)]
    if trial % 2:
        i, j = rng.sample(range(4), 2)
        codes[j] = codes[i][:3] + codes[j][3:]
    order = rng.sample(range(4), 4)
    depths = (rng.randint(4, 12), rng.randint(24, 41), rng.randint(57, 76))
    positions = [length * d // 100 for d in depths]
    # The nearby control stays a fixed distance from the question at every length.
    question_start = length - len(question.format(names[0]))
    positions.append(question_start - rng.randint(180, 380))
    pieces = []
    cursor = 0
    for gap, (start, index) in enumerate(zip(positions, order, strict=True)):
        text = record.format(names[index], codes[index])
        pieces.extend((_paragraph(trial, gap, start - cursor), text))
        cursor = start + len(text)
    pieces.append(_paragraph(trial, 4, question_start - cursor))
    body = "".join(pieces)
    prompts = [list((body + question.format(name)).encode("ascii")) for name in names]
    return prompts, tuple(codes)
