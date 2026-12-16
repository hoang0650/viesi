"""CPU wiring and memorization checks. These two training examples are not a benchmark."""
import random
from types import SimpleNamespace

import pytest
import torch

from scripts.llama3_to_viesi.common import make_config
from scripts.llama3_to_viesi.distill import StageModel, logit_loss
from scripts.qwen3_to_viesi.distill_e2e import e2e_loss, e2e_optimizer_groups, micro_batches
from scripts.qwen3_to_viesi.needle_data import format_needle
from viesi import ViesiModel


class Chars:
    eos_token_id = 1

    def encode(self, text, **kwargs):
        return list(map(ord, text))


@pytest.fixture
def pair():
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(531)
            config = make_config(128, 32, 4, 64, 4, 16, 2, (3,), qk_norm=True)
            config.sliding_window = 5
            model = StageModel(ViesiModel(config), checkpoint_layers=False)
            examples = [format_needle(Chars(), [ord(".")] * 160, "passkey", random.Random(seed))
                        for seed in (2, 22)]
            ids, labels, weights = next(micro_batches(examples, 2))
            start = weights[0].tolist().index(8.)
            # Both use the same template, placement and filler. The only information
            # distinguishing the two answers lies far outside the final local window.
            digits = (ids[0, :start] >= ord("0")) & (ids[0, :start] <= ord("9"))
            assert digits.sum() == 7 and not digits[-config.sliding_window:].any()
            assert torch.equal(ids[0, :start][~digits], ids[1, :start][~digits])
            assert torch.equal(ids[:, :start][:, digits], ids[:, start + 1:-1])
            assert ids[0, start + 1] != ids[1, start + 1]
            yield model, ids, labels, weights, start, digits
    finally:
        torch.set_num_threads(threads)


def test_first_answer_digit_backpropagates_to_record_and_both_mla_paths(pair):
    model, ids, labels, weights, start, digits = pair
    # Leave one destination supervised. No other query/answer losses can
    # account for the gradients on distant record positions or projections.
    targets = torch.full_like(labels, -100)
    targets[:, start + 1] = labels[:, start + 1]
    embedding = []

    def capture(module, inputs, output):
        output.retain_grad()
        embedding.append(output)

    def uniform_teacher(input_ids, use_cache):
        return SimpleNamespace(last_hidden_state=torch.zeros(*input_ids.shape, 128))

    teacher = SimpleNamespace(model=uniform_teacher, lm_head=torch.nn.Identity())
    with model.core.token_embedding.register_forward_hook(capture):
        loss = e2e_loss(model, teacher, ids, targets, alpha=.5, temperature=1.5,
                        chunk=8, token_weights=weights)
        loss.backward()
    grad = embedding[0].grad
    assert torch.isfinite(grad).all()
    assert (grad[:, :start][:, digits].abs().sum(-1) > 0).all()
    assert not grad[:, start + 1:].count_nonzero()  # No access to future answer tokens.
    for i, is_global in ((1, False), (3, True)):
        mla = model.core.layers[i]["hybrid"].core
        assert mla.use_global_mla is is_global
        query, latent = mla.q_kv.weight.grad.split((mla.hidden_size, mla.kv_latent_dim))
        for g in (query, latent, mla.k_up.weight.grad, mla.v_up.weight.grad, mla.o_proj.weight.grad):
            assert g.isfinite().all() and g.count_nonzero()


@torch.no_grad()
def greedy(model, prefix, count):
    model.eval()
    output = model(prefix, probe=True)
    tokens = [output.logits[:, -1].argmax(-1, keepdim=True)]
    for _ in range(count - 1):
        output = model(tokens[-1], probe=True, probe_cache=output.cache)
        tokens.append(output.logits[:, -1].argmax(-1, keepdim=True))
    return torch.cat(tokens, dim=-1)


def test_two_fixed_passkeys_can_be_memorized_and_decoded_without_teacher_forcing(pair):
    model, ids, labels, weights, start, _ = pair
    prefix, answer = ids[:, :start], ids[:, start:]
    assert not (greedy(model, prefix, answer.size(1)) == answer).all(-1).any()
    model.train()
    opt = torch.optim.AdamW(e2e_optimizer_groups(model, .004))
    for _ in range(60):
        opt.zero_grad()
        hidden = model(ids)[0]
        loss = logit_loss(model, hidden, labels, token_weights=weights, sparse=True)
        loss.backward()
        opt.step()
    # Check the whole sequence, including the leading space and EOS.
    assert torch.equal(greedy(model, prefix, answer.size(1)), answer)
