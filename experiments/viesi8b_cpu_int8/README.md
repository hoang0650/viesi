# VIESI-8B INT8 CPU experiment
Experimental, not production-ready. No full-size tensor bundle or model weights
are included. The format is a native PyTorch bundle, not llama.cpp GGUF.
Source HF revision: ed1933963278ac0e8ada0726f9178d4a1ddad201.
Source GGUF SHA-256: e989b4de19cbbf055dbcf1efbbe1772fe49e1c2134451d45f2bdf2f817c981f1.
Use the matching native runtime archive from the same revision. Reference test
environment: Linux x86-64, Python 3.12, torch 2.8.0+cpu, gguf 0.19.0,
transformers 4.57.6, PyYAML, and the installed native VIESI package from the archive.

For a conversion plus verification, allow at least 35 GB free disk for source,
candidate, and dependencies. A 16 GB inference target still has to be verified.
Run alongside no production workload and apply a 16 GB container memory limit.
Treat missing output/manifest or a failing smoke test as a failed experiment.

    python viesi_int8_experiment.py convert viesi-8b-layerwise-step19530-bf16.gguf candidate-int8 --sha256 e989b4de19cbbf055dbcf1efbbe1772fe49e1c2134451d45f2bdf2f817c981f1
    python viesi_int8_experiment.py verify candidate-int8 --prompt 'Xin chào! Bạn có thể hỗ trợ gì?' --new-tokens 16

The CLI reports process peak RSS and cold load/generation wall time; also record
container peak memory and repeat with representative Vietnamese chat prompts.
Do not use the probe as a steady-state throughput benchmark: it recomputes
the prompt each token and dequantizes blocks on the fly. Do not route production,
customer data, or hotel operations before smoke and quality tests pass.

The tiny-model test uses the source archive on PYTHONPATH to import its native
GGUF fixture writer. Results are in tiny_results.jsonl and sample_results.json.
The real weight check covers 32 rows from one BF16 projection and synthetic
activations, not full-model precision, generation accuracy, or measured RAM.
