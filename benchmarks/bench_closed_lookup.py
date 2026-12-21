"""Independent paired trial of the explicit closed-record API and raw decoding."""
import argparse
import json
import os
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

from .bench_spectral import generate, train
from .spectral_cases import (ABSENT, EOS, KEY, LENGTHS, MAX_ANSWER, QUERY, SEP, TASKS, examples)
from viesi.model.mamba2_block import reset_ssm_backend_cache
from viesi.model.viesi_model import ViesiClient

READER = dict(gain=16., order=2, window=10, copy_gain=12., latest=True)


def score(cases, results):
    rows = list(zip(cases, results, strict=True))
    def counts(eligible):
        return [sum((c.task == "missing" if p is None else tuple(p) == c.answer) for c, p in eligible),
                len(eligible)]
    scores = {task: counts([(c, p) for c, p in rows if c.task == task]) for task in TASKS}
    present = [(c, p) for c, p in rows if c.task != "missing"]
    scores["false_abstain"] = [sum(p is None or p[0] == ABSENT for _, p in present), len(present)]
    scores["by_digits"] = {str(n): counts([(c, p) for c, p in present if len(c.answer) == n + 1])
                           for n in LENGTHS}
    return scores


def trial(model, length, samples):
    rng = Random(710003 + length)
    cases = [case for i in range(samples) for t in TASKS
             for case in examples(rng, t, length, LENGTHS[i % 3], True)]
    prompts = torch.tensor([c.prompt for c in cases])
    client = ViesiClient(model)
    modes = {
        "raw": lambda x: generate(model, x)[0],
        "closed": lambda x: client.lookup_records(x[:, :-3], x[:, -2:-1], record=KEY, query=QUERY,
                                                 separator=SEP, eos=EOS, max_new_tokens=MAX_ANSWER),
    }
    result = {}
    for name, predict in modes.items():
        predict(prompts[:2])
        start = perf_counter()
        answers = [a for batch in prompts.split(12) for a in predict(batch)]
        elapsed = perf_counter() - start
        result[name] = dict(scores=score(cases, answers), prompts_per_second=len(cases) / elapsed,
                            returned_none=sum(p is None for p in answers))
    return dict(length=length, **result)


def exported_controls(model):
    """Measure the same held-out keys after actual mixed-format round trips."""
    from scripts.llama3_to_viesi.common import save_core
    from scripts.qwen3_to_viesi.native_gguf import convert, load_gguf

    rows = []
    with TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as temp:
        save_core(model, temp)
        for fmt in ("bf16", "q8_0"):
            path = Path(temp) / f"{fmt}.gguf"
            summary = convert(temp, path, fmt)
            loaded, _ = load_gguf(path)
            # Readers are runtime choices. Never infer a lookup policy from the file.
            loaded.configure_ngram_memory(**READER)
            rows.append(dict(format=fmt, types=summary["types"], file_bytes=summary["file_bytes"],
                             evaluation=trial(loaded, 4096, 12)))
            del loaded
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--gguf", action="store_true", help="Also reload BF16 and Q8_0 and score 4K")
    args = p.parse_args(argv)
    os.environ["VIESI_SSM_BACKEND"] = "pytorch"
    reset_ssm_backend_cache()
    torch.set_num_threads(1)
    rows = []
    for seed in (73, 101):
        model, info = train("real", seed, 256, 32)
        model.configure_ngram_memory(**READER)
        rows.append(dict(seed=seed, train_tokens=info["train_tokens"], loss=info["loss"],
                         evaluations=[trial(model, length, 12) for length in (64, 512, 4096)]))
        if args.gguf:
            rows[-1]["gguf"] = exported_controls(model)
    data = dict(scope="Synthetic closed-key API. None is an explicit rule-based rejection on a missing record.",
                scoring="All generated values include EOS. Missing counts None or an exact abstention and EOS.",
                timing="One warmup per mode then 96 prompts in batches of 12. Closed skips absent rows.",
                device="cpu", torch=torch.__version__, threads=1, precision="float32", reader=READER, rows=rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
