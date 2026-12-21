"""Held-out symbolic retrieval with repeated facts, corrections and abstention."""
from dataclasses import dataclass
from random import Random

import torch

EOS, ABSENT, KEY, QUERY, SEP, DIGIT = 1, 2, 3, 4, 5, 22
LENGTHS = (1, 3, 7)
TASKS = ("niah", "mqar", "duplicate", "update", "missing")
PROMPT = 64
MAX_ANSWER = max(LENGTHS) + 1


@dataclass(frozen=True)
class Case:
    task: str
    prompt: tuple
    answer: tuple
    facts: tuple


def held_out(key, value):
    # Split every fact, including old values and distractors, before sampling.
    return (key + sum((i + 1) * (v - DIGIT) for i, v in enumerate(value))) % 5 == 0


def _value(rng, key, n, test, exclude=None):
    while True:
        digits = tuple(rng.choices(range(DIGIT, DIGIT + 10), k=n))
        if held_out(key, digits) == test and digits != exclude:
            return digits


def examples(rng, task, length, n, test):
    """Four MQAR queries independently reuse one context. Latest write wins."""
    keys = rng.sample(range(6, 22), 5)
    if task == "niah":
        n = 7
    key = keys[0]
    value = _value(rng, key, n, test)
    facts = [(k, _value(rng, k, rng.choice(LENGTHS), test)) for k in keys[1:4]]
    if task == "niah":
        facts = [(key, value)]
    elif task == "missing":
        facts.append((keys[-1], _value(rng, keys[-1], n, test)))
    elif task in ("duplicate", "update"):
        old = value if task == "duplicate" else _value(rng, key, rng.choice(LENGTHS), test, value)
        i, j = sorted(rng.sample(range(4), 2))
        facts = facts[:2]
        facts.insert(i, (key, old))
        facts.insert(j, (key, value))
    elif task == "mqar":
        facts.insert(rng.randrange(4), (key, value))
    else:
        raise ValueError(task)
    ctx = rng.choices(range(32, 64), k=length - 3)
    span = len(ctx) // len(facts)
    for i, (k, v) in enumerate(facts):
        record = [KEY, k, SEP, *v, EOS]
        start = i * span + rng.randint(0, span - len(record))
        ctx[start:start+len(record)] = record
    queries = [k for k, _ in facts] if task == "mqar" and test else [key]
    return [Case(task, tuple(ctx + [QUERY, q, SEP]), (*dict(facts).get(q, (ABSENT,)), EOS),
                 tuple(facts)) for q in queries]


def training_batch(rng, batch):
    x, y = [], []
    for i in range(batch):
        case, = examples(rng, TASKS[i % len(TASKS)], PROMPT, rng.choice(LENGTHS), False)
        pad = MAX_ANSWER - len(case.answer)
        x.append([*case.prompt, *case.answer[:-1], *([0] * pad)])
        y.append([-100] * (PROMPT - 1) + list(case.answer) + [-100] * pad)
    return torch.tensor(x), torch.tensor(y)


def evaluation_cases(length, samples):
    rng = Random(90001 + length)
    return [case for i in range(samples) for task in TASKS
            for case in examples(rng, task, length, LENGTHS[i % len(LENGTHS)], True)]
