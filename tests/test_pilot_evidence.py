"""Keep the layerwise artifact, the two E2E pilots and CPU controls distinct."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs" / "benchmarks" / "evidence"


def test_saved_pilot_summary_and_public_documentation():
    evidence = json.loads((EVIDENCE / "v039_h100_pilots.json").read_text())
    assert len(evidence["source_sha256"]) == 6
    old, new = evidence["step_10"], evidence["step_100"]
    assert old["unscaled"]["passed"] == 0 and old["unscaled"]["measured"] == 12
    assert old["by_length"]["1048576"]["measured"] == 1
    longest = old["longest_prompt"]
    assert longest["generated_tokens"] == 12 and not longest["exact_match"]
    assert longest["decode_steps"] == 11
    for mode in ("rope_off", "rope_on"):
        result = old["paired_holdout"][mode]
        assert result["passed"] == 0 and result["measured"] == 24 and not result["accepted"]
    assert new["tokens"] == 100 * 4 * new["seq_len"] == 1638400
    assert not new["longer_context_tested"]
    probe = new["inline"]
    assert probe["total"] == probe["seven_digit_outputs"] == 12 and probe["passed"] == 0
    assert probe["depth_counts"] == {"10": 4, "50": 4, "90": 4}
    assert probe["unique_outputs"] == 5 and probe["most_common_output_count"] == 8
    for name in ("README.md", "docs/VIESI_8B_MODEL_CARD.md"):
        text = (ROOT / name).read_text(encoding="utf-8")
        for item in ("19,530", "1,048,576", "0/12", "0/1 at 1M", "0/24", "10/12",
                     f"{new['tokens']:,}", f"{new['median_tok_s_after_warmup']:.2f}",
                     f"{new['peak_allocated_gib']:.2f}", f"{longest['prefill_seconds']:.2f}",
                     f"{longest['peak_allocated_gib']:.2f}", "v039_h100_pilots.json"):
            assert item in text, (name, item)
    # The private execution logs are optional. A maintainer with the originals
    # can reproduce the public snapshot byte-for-value without running CUDA.
    raw = ROOT / "benchmarks" / "results"
    if all((raw / name).is_file() for name in evidence["source_sha256"]):
        from benchmarks.summarize_v039 import aggregate
        assert aggregate(raw) == evidence


def test_real_benchmark_entrypoint_with_tiny_local_checkpoint(tmp_path):
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    from benchmarks.bench_niah_1m import main
    from scripts.llama3_to_viesi.common import make_config, save_core
    from viesi import ViesiModel

    torch.manual_seed(47)
    cfg = make_config(32, 24, 4, 48, 4, 8, 2, (3,), True)
    cfg.sliding_window = 8
    save_core(ViesiModel(cfg), tmp_path)
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "[EOS]": 1}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]",
                            eos_token="[EOS]").save_pretrained(tmp_path)
    output = tmp_path / "report.json"
    main(["--checkpoint-dir", str(tmp_path), "--device", "cpu", "--dtype", "float32",
          "--lengths", "128", "--depths", "50", "--chunk-size", "31", "--output", str(output)])
    report = json.loads(output.read_text())
    assert report["state"] == "finished" and report["summary"]["measured"] == 1
    assert report["rows"][0]["context_tokens"] == 128
    assert report["gpu"] is None and report["observed_context"]["longest_any_exact"] is None
