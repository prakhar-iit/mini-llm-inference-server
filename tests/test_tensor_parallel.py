"""D1: a model split across GPUs gives the same results as the whole model.

G1a runs anywhere: fp32, one CPU process per rank, gloo instead of NCCL. G1b (slow) compares the 8B's bf16 logits
split over 2 and 4 real GPUs with one GPU's.
"""

import asyncio

import httpx
import pytest
import torch
import torch.multiprocessing as mp

from conftest import real_model_dir
from minillm.attention import get_backend
from minillm.engine.protocol import AddRequest
from minillm.generate import greedy_generate
from minillm.model.config import LlamaConfig
from minillm.model.loader import from_hf_model, load_model
from minillm.parallel import TensorParallel
from minillm.server.engine_client import EngineClient
from test_g0_correctness import TINY_VARIANTS, tiny_hf_model
from test_server import start_server


def compare_with_whole_model(rank, size, tmp, variant):
    torch.set_num_threads(1)
    tp = TensorParallel.init(rank, size, "cpu", f"file://{tmp}/group")
    hf = tiny_hf_model(**TINY_VARIANTS[variant])
    whole, split = from_hf_model(hf), from_hf_model(hf, tp=tp)
    assert split.model.layers[0].self_attn.q_proj.weight.shape[0] == 64 // size
    ids = torch.randint(0, 256, (2, 40), generator=torch.Generator().manual_seed(1))
    with torch.inference_mode():
        torch.testing.assert_close(split(ids), whole(ids), atol=1e-4, rtol=1e-4)
        # From disk, each rank reads only its share: it must be the same share.
        loaded = load_model(f"{tmp}/model", dtype=torch.float32, tp=tp)
        for (name, a), (_, b) in zip(loaded.named_parameters(), split.named_parameters(), strict=True):
            assert torch.equal(a, b), name
    assert tp.min(10 + rank, torch.device("cpu")) == 10


@pytest.mark.parametrize("variant,size", [*((v, 2) for v in TINY_VARIANTS), ("mha", 4)])
def test_split_model_matches_whole_model(tmp_path, variant, size):
    tiny_hf_model(**TINY_VARIANTS[variant]).save_pretrained(tmp_path / "model")
    mp.spawn(compare_with_whole_model, args=(size, str(tmp_path), variant), nprocs=size)


def test_model_that_does_not_divide_is_refused():
    config = LlamaConfig.from_dict(tiny_hf_model().config.to_dict())  # 2 KV heads
    with pytest.raises(ValueError, match="num_key_value_heads=2"):
        config.shard(4)


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("tiny-tp")
    tiny_hf_model(max_position_embeddings=4096).save_pretrained(d)
    return d


def test_server_on_two_ranks_matches_greedy(tiny_dir):
    # Together: a shared prefix, batching, and a pool too small for every request at once (preemption).
    model = load_model(tiny_dir, device="cpu", dtype=torch.float32)
    shared = [(7 * i) % 250 + 3 for i in range(32)]
    prompts = [shared + [i, 2 * i + 1, 3, 4, 5] for i in range(1, 9)]
    # 2 layers x 1 KV head x 16 dims x K and V x 4 bytes = 256 bytes per token and rank; 16 blocks of 16 tokens.
    proc, base = start_server(tiny_dir, "cpu", ["--tensor-parallel-size", "2", "--max-model-len", "128",
                                                "--kv-cache-gb", str(16 * 16 * 256 / 2**30)])

    async def go():
        async with httpx.AsyncClient(timeout=120) as c:
            return await asyncio.gather(*[c.post(base + "/v1/completions", json={
                "prompt": p, "max_tokens": 40, "ignore_eos": True, "return_token_ids": True}) for p in prompts])

    try:
        assert httpx.get(base + "/v1/models").json()["data"][0]["tensor_parallel_size"] == 2
        for p, r in zip(prompts, asyncio.run(go())):
            assert r.json()["choices"][0]["token_ids"] == greedy_generate(model, torch.tensor([p]), 40)
        metrics = httpx.get(base + "/metrics").text
        assert any("preempt" in line and not line.startswith("#") and float(line.split()[-1]) > 0
                   for line in metrics.splitlines()), "the pool never ran out: this test should preempt"
    finally:
        proc.terminate()
        proc.wait(timeout=20)


def test_losing_one_rank_is_noticed(tiny_dir):
    async def go():
        client = EngineClient(str(tiny_dir), "cpu", 128, tensor_parallel_size=2, kv_cache_gb=0.001)
        try:
            await client.start(timeout_s=120)
            out = [t async for o in client.generate(AddRequest("a", [1, 2, 3], 4, ignore_eos=True))
                   for t in o.new_token_ids]
            assert len(out) == 4 and client.is_alive()
            client._procs[1].kill()
            client._procs[1].join(timeout=10)
            assert not client.is_alive()
        finally:
            await client.shutdown()

    asyncio.run(go())


def split_8b_logits(rank, size, tmp, model_dir):
    from test_kernels import g1b_sequences, paged_logits

    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    tp = TensorParallel.init(rank, size, "cuda", f"file://{tmp}/group")
    model = load_model(model_dir, device, torch.bfloat16, backend=get_backend("flashinfer"), tp=tp)
    logits = paged_logits(model, *g1b_sequences())
    if rank == 0:
        torch.save(logits, f"{tmp}/logits.pt")


@pytest.mark.slow
@pytest.mark.parametrize("size", [2, 4])
def test_split_8b_drift_within_g1b(tmp_path, size):
    if torch.cuda.device_count() < size:
        pytest.skip(f"needs {size} GPUs")
    model_dir = real_model_dir()
    if model_dir is None:
        pytest.skip("Llama-3.1-8B not downloaded")
    from minillm.correctness import drift, g1b_check
    from test_kernels import g1b_sequences, hf_noise, paged_logits

    noise = hf_noise(model_dir, *g1b_sequences())
    one = paged_logits(load_model(model_dir, "cuda", torch.bfloat16, backend=get_backend("flashinfer")),
                       *g1b_sequences())
    torch.cuda.empty_cache()
    mp.spawn(split_8b_logits, args=(size, str(tmp_path), str(model_dir)), nprocs=size)
    result = g1b_check(noise, drift(one, torch.load(tmp_path / "logits.pt")))
    print(f"\nG1b TP={size} vs one GPU: {result}")
    assert result.passed, result
