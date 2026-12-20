"""Frozen library registers built directly in the pinned Qwen3 tokenizer."""
from random import Random


LENGTH, TRIALS = 4096, 12
_WORDS = (
    ("tiger", "horse", "eagle", "whale"), ("cotton", "silver", "bronze", "marble"),
    ("editor", "lawyer", "singer", "farmer"), ("summer", "winter", "autumn", "spring"),
    ("tulip", "daisy", "lotus", "poppy"), ("cobalt", "zircon", "jasper", "basalt"),
    ("light", "right", "tight", "eight"), ("grade", "grace", "grate", "grave"),
    ("shake", "shape", "shale", "shame"), ("deals", "meals", "seals", "heals"),
    ("wobble", "hobble", "gobble", "cobble"), ("louse", "rouse", "douse", "souse"),
)
_TEMPLATES = (
    ("Archive folder {} holds file {}.\n", "Which file is in {}?\nFile: "),
    ("Shelf {} carries volume {}.\n", "Name the volume on {}.\nVolume: "),
    ("Index term {} points to {}.\n", "Find the entry under {}.\nEntry: "),
    ("The journal lists {} on page {}.\n", "Where is {} listed?\nPage: "),
    ("Collection {} occupies bay {}.\n", "Locate {} by bay.\nBay: "),
    ("Title {} belongs to series {}.\n", "Which series includes {}?\nSeries: "),
)
_LINES = (
    "Dust settled.", "A door opened.", "The room was quiet.", "Readers worked in silence.",
    "A student copied a paragraph.", "The librarian repaired a torn cover.",
    "Someone left a scarf on a bench.", "Rain pattered against the tall windows.",
    "Visitors signed the guest book.", "The porter wheeled a cart down the aisle.",
    "A curator examined an old map.", "The clock above the desk chimed.",
    "A lamp glowed beside the stairs.", "The staff sorted donated books.",
    "A historian searched the catalogue.", "Several notebooks lay open on the table.",
)


def four_record_case(tok, trial: int) -> tuple[list[list[int]], tuple[str, ...]]:
    """Trials 0–5 use distinct words and 6–11 use one-letter contrasts."""
    if trial not in range(TRIALS):
        raise ValueError("Expected trial 0 through 11")
    names = _WORDS[trial]
    record, query = _TEMPLATES[trial % len(_TEMPLATES)]
    rng = Random(f"library-archives:459377:{trial}")
    prefix = str(rng.randrange(10, 100)) if trial % 2 else ""
    codes = tuple(prefix + str(d) + "".join(rng.choices("0123456789", k=6 - len(prefix)))
                  for d in rng.sample(range(1, 10), 4))

    def encode(text):
        return tok.encode(text, add_special_tokens=False).ids

    sentences = [encode(line + "\n") for line in _LINES]
    shortest = min(map(len, sentences))
    body = []

    def fill_to(end):
        while len(body) < end:
            gap = end - len(body)
            body.extend(rng.choice([s for s in sentences if len(s) == gap or len(s) <= gap - shortest]))

    bands = ((200, 625), (975, 1540), (1880, 2750), (3290, 3840))
    for i, (lo, hi) in zip(rng.sample(range(4), 4), bands, strict=True):
        fill_to(rng.randint(lo, hi))
        body.extend(encode(record.format(names[i], codes[i])))
    questions = [encode(query.format(name)) for name in names]
    fill_to(LENGTH - len(questions[0]))
    prompts = [body + q for q in questions]
    if any(len(ids) != LENGTH or encode(tok.decode(ids)) != ids for ids in prompts):
        raise ValueError("Expected exact 4096-token Qwen3 BPE round trips")
    return prompts, codes
