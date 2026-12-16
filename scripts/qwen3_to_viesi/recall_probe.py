"""Fixed 4K retrieval probe and checkpoint-bound extension gate."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import re

from .post_train_measure_viesi import compose, exact

DEPTHS = (10, 50, 90)
PROBE_LENGTH = 4096
PROBE_SCHEMA = "viesi-inline-4k-v1"


def scenarios():
    for depth in DEPTHS:
        for trial in range(4):
            yield depth, trial, 910004189 + depth * 1009 + trial


def repetition_4gram(ids):
    grams = list(zip(ids, ids[1:], ids[2:], ids[3:]))
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def output_diagnostics(rows):
    """Describe format and repetition across prompts, separate from the exact gate."""
    counts = Counter()
    formatted = first = 0
    for row in rows:
        value = row["raw_output"].strip()
        counts[value] += 1
        if re.fullmatch(r"[0-9]{7}", value):
            formatted += 1
            first += value[0] == row["target"][0]
    return {"seven_digit_outputs": formatted, "seven_digit_first_matches": first,
            "unique_outputs": len(counts), "most_common_output_count": max(counts.values(), default=0)}


def run_probe(tokenizer, generate, *, emit=print):
    """All ranks call generate in the same order; only rank zero supplies emit."""
    rows = []
    eos = {tokenizer.eos_token_id, tokenizer.get_vocab().get("<|im_end|>")}
    for depth, trial, seed in scenarios():
        ids, target, _ = compose(tokenizer, PROBE_LENGTH, depth, seed)
        generated = []
        for i in generate(ids):
            if i in eos:
                break
            generated.append(i)
        raw = tokenizer.decode(generated, skip_special_tokens=False)
        row = {"depth_pct": depth, "trial": trial, "seed": seed, "target": target,
               "raw_output": raw, "exact_match": exact(raw, target),
               "repetition_4gram": repetition_4gram(generated)}
        rows.append(row)
        if emit is not None and trial == 0:
            emit(json.dumps({"probe_raw": row}, ensure_ascii=True))
    report = {"schema": PROBE_SCHEMA, "context_tokens": PROBE_LENGTH, "rows": rows,
              "output_diagnostics": output_diagnostics(rows),
              "accuracy": sum(r["exact_match"] for r in rows) / len(rows)}
    if emit is not None:
        emit(json.dumps({"probe_4k_accuracy": report["accuracy"], "total": len(rows),
                         "output_diagnostics": report["output_diagnostics"]}))
    return report


def checkpoint_identity(checkpoint):
    path = Path(checkpoint)
    if not path.name.startswith("step_") or not path.name[5:].isdigit():
        raise ValueError("4K gate requires an exact DCP step directory")
    meta = path / ".metadata"
    shards = sorted((p.name, p.stat().st_size, p.stat().st_mtime_ns)
                    for p in path.glob("*.distcp") if p.is_file())
    if not meta.is_file() or not shards or not all(s[1] for s in shards):
        raise ValueError("4K gate requires checkpoint metadata and all nonempty shards")
    config_bytes = (path.parent / "viesi_config.json").read_bytes()
    config = json.loads(config_bytes)
    if config.get("model", config).get("long_context_rope") is not False:
        raise ValueError("4K gate requires saved long-context RoPE disabled config")
    return {"config_sha256": hashlib.sha256(config_bytes).hexdigest(),
            "step": int(path.name[5:]), "metadata_sha256": hashlib.sha256(meta.read_bytes()).hexdigest(),
            "shards": [list(s) for s in shards]}


def _score(report):
    if report.get("schema") != PROBE_SCHEMA or report.get("context_tokens") != PROBE_LENGTH:
        raise ValueError("Expected versioned 4K probe evidence")
    rows = report.get("rows", [])
    wanted = list(scenarios())
    if not isinstance(rows, list) or len(rows) != len(wanted):
        raise ValueError("Missing 4K probe rows")
    passed = 0
    for row, (depth, trial, seed) in zip(rows, wanted):
        tgt = str(random.Random(seed).randrange(1000000, 10000000))
        if (not isinstance(row, dict) or
                (row.get("depth_pct"), row.get("trial"), row.get("seed"), row.get("target"))
                != (depth, trial, seed, tgt) or not isinstance(row.get("raw_output"), str)):
            raise ValueError("Invalid or duplicate 4K probe row")
        actual = exact(row["raw_output"], tgt)
        if row.get("exact_match") is not actual:
            raise ValueError("4K probe exact-match does not agree with raw output")
        passed += actual
    score = passed / len(wanted)
    if report.get("accuracy") != score:
        raise ValueError("Invalid 4K probe accuracy")
    return score


def write_gate_evidence(report, checkpoint, output):
    _score(report)
    checkpoint = Path(checkpoint)
    identity = checkpoint_identity(checkpoint)
    commit = json.loads((checkpoint.parent / "resume.json").read_text(encoding="utf-8"))
    signature = json.loads(commit.get("signature", "{}"))
    if (commit.get("version") != 2 or commit.get("progress", {}).get("step") != identity["step"]
            or signature.get("stage") != "end2end" or signature.get("seq_len") != "4096"):
        raise ValueError("4K gate evidence must come from a committed 4096-token E2E step")
    path = Path(output)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({"checkpoint": identity, "probe": report},
                              indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def require_gate(evidence, checkpoint, threshold):
    if not math.isfinite(threshold) or not 0.8 <= threshold <= 1:
        raise ValueError("4K gate threshold must be between 0.80 and 1")
    data = json.loads(Path(evidence).read_text(encoding="utf-8"))
    if data.get("checkpoint") != checkpoint_identity(checkpoint):
        raise ValueError("4K gate evidence is for a different checkpoint")
    accuracy = _score(data.get("probe", {}))
    if accuracy < threshold:
        raise ValueError(f"4K gate failed: {accuracy:.2%} below {threshold:.2%}")
    return accuracy
