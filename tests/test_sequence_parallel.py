"""Cross-rank recurrence, local/global attention and masked-loss gradient parity."""
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F


def _parallel_worker(rank, tmp, retrieval):
    # Spawn starts a fresh interpreter, outside pytest's conftest lifecycle.
    import conftest  # noqa: F401

    from scripts.llama3_to_viesi.common import make_config, save_core
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed import checkpoint as dcp
    from scripts.llama3_to_viesi.distill import StageModel
    from scripts.qwen3_to_viesi.distill_e2e import make_student, stage_parser
    from scripts.qwen3_to_viesi.extend_context_1m import context_loss
    from scripts.qwen3_to_viesi.sequence_parallel import shard_batch
    from viesi import ViesiModel, ensure_long_horizon_ssm_heads_

    torch.set_num_threads(1)
    base = Path(tmp)
    dist.init_process_group("gloo", init_method=(base / "ulysses").as_uri(), rank=rank, world_size=2,
                            timeout=timedelta(seconds=60))
    try:
        torch.manual_seed(937)
        cfg = make_config(vocab=64, hidden=32, layers=4, intermediate=64, heads=4,
                          latent=16, interval=2, global_layers=(3,), qk_norm=True)
        cfg.sliding_window = 5
        cfg.long_context_rope = True
        if retrieval:
            cfg.global_retrieval_heads = 1
            cfg.global_retrieval_scale = 1.5
        cfg.yarn_factor = 32.
        ref = StageModel(ViesiModel(cfg), checkpoint_layers=False)
        source = base / "step_00019530"
        if rank == 0:
            save_core(ref.core, base / "config")
            dcp.save({"model": ref.state_dict()}, checkpoint_id=source, no_dist=True)
        dist.barrier()
        ensure_long_horizon_ssm_heads_(ref)
        args = stage_parser("two ranks").parse_args([
            "--checkpoint", str(base / "config"), "--dcp", str(source), "--output", str(base / "out")])
        args.slow_head_fraction = .25
        args.sequence_parallel = True
        mesh = init_device_mesh("cpu", (2,))
        sharded = make_student(args, mesh, torch.device("cpu"))
        assert ref.state_dict().keys() == sharded.state_dict().keys()
        ids = torch.randint(64, (2, 32))
        local_ids, _ = shard_batch(ids, ids)
        with torch.no_grad():
            local = sharded(local_ids)[0]
            torch.testing.assert_close(local, ref(ids)[0].chunk(2, 1)[rank], atol=2e-5, rtol=2e-5)
        # First test only rank 1's answers (rank 0 still receives gradients
        # through SSD and attention). Then supervise *only* the cross-shard
        # prediction at position 15. Finally exercise unequal nonempty shards.
        for valid in (slice(17, None), slice(16, 17), slice(7, None)):
            labels = torch.full_like(ids, -100)
            labels[:, valid] = ids[:, valid]
            ref.zero_grad(set_to_none=True)
            sharded.zero_grad(set_to_none=True)
            logits = ref.logits(ref(ids)[0])
            loss = F.cross_entropy(logits[:, :-1].flatten(0, 1), labels[:, 1:].flatten())
            actual = context_loss(sharded, ids, labels, sequence_parallel=True, chunk=7)
            loss.backward()
            actual.backward()
            mean = actual.detach().clone()
            dist.all_reduce(mean)
            torch.testing.assert_close(mean / 2, loss)
            for (name, a), (_, b) in zip(ref.named_parameters(), sharded.named_parameters()):
                if a.grad is None:
                    assert b.grad is None, name
                    continue
                torch.testing.assert_close(b.grad.full_tensor(), a.grad, atol=2e-6, rtol=2e-4,
                                           msg=lambda m: f"{name}: {m}")
        with pytest.raises(ValueError, match="divisible"):
            shard_batch(ids[:, :-1], labels[:, :-1])
        with pytest.raises(ValueError, match="cache"):
            sharded.core.layers[0]["hybrid"](local, use_cache=True)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="requires Gloo")
@pytest.mark.parametrize("retrieval", [False, True])
def test_ulysses_matches_full_student(tmp_path, retrieval):
    mp.spawn(_parallel_worker, args=(tmp_path.resolve(), retrieval), nprocs=2)
