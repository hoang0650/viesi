import json
from pathlib import Path
import tempfile

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from viesi import ViesiConfig, ViesiModel
from scripts.qwen3_to_viesi.native_gguf import _write_native
from viesi_int8_experiment import convert, load

torch.set_num_threads(2)
torch.manual_seed(42)
c = ViesiConfig(vocab_size=32, hidden_size=32, num_hidden_layers=4,
    intermediate_size=64, num_heads=4, kv_latent_dim=8, attention_interval=2,
    global_mla_layer_indices=(3,), ssm_impl="mamba2", ssm_d_state=8,
    ssm_headdim=8, use_moe=False, use_mod=False, use_recurrent_depth=False,
    use_bitlinear=False, tie_embeddings=False, quantize_activations=False)
model = ViesiModel(c).eval()
from dataclasses import asdict
cfg = asdict(c)
cfg["recurrent_depth"]["enabled"] = False
cfg["model"] = dict(cfg)
for key in ("mod_moe", "recurrent_depth"):
    cfg["model"].pop(key)
with tempfile.TemporaryDirectory() as td, torch.inference_mode():
    root = Path(td)
    (root / "viesi_config.json").write_text(json.dumps(cfg))
    tok = Tokenizer(models.WordLevel({"[UNK]":0, **{str(i):i for i in range(1,32)}}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]").save_pretrained(root)
    source = root / "tiny.gguf"
    _write_native(model.state_dict(), root, source)
    num = convert(source, root / "int8")
    q, tok2 = load(root / "int8")
    assert len(tok2) == 32
    for prompt in ("1 2 3 4", "5 6 7"):
        x = torch.tensor([tok2.encode(prompt)])
        for step in range(3):
            reference = model(x, num_logits_to_keep=1).logits
            actual = q(x, num_logits_to_keep=1).logits
            assert torch.isfinite(actual).all()
            err = (reference - actual).abs().max().item()
            assert err < .06, err
            print(json.dumps({"prompt":prompt,"step":step,"max_abs_logit_delta":err,
                 "matches_argmax":actual.argmax().item()==reference.argmax().item()}))
            x = torch.cat((x,actual.argmax().reshape(1,1)),1)
    print(json.dumps({"quantized_projections":num}))
