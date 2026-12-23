"""Llama forward pass (M0), with an optional KV cache: contiguous (M1) or paged and ragged (M5).

Module and parameter names mirror Hugging Face's `LlamaForCausalLM`, so `loader.py` can copy the
safetensors weights in by name. `tests/test_g0_correctness.py` and `tests/test_kv_cache.py` are the
spec: they compare logits and greedy tokens with HF on tiny random configs and on Llama-3.1-8B.

With tensor parallelism (D1) the config holds one GPU's shapes, so H and Hkv below are that GPU's heads, and the
outputs of o_proj and down_proj are partial sums that `tp.all_reduce` adds up.

Shape legend: B batch, T tokens, D hidden_size, H query heads, Hkv KV heads, Dh head_dim, V vocab.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..attention import AttentionBackend, get_backend
from ..parallel import ONE_GPU, TensorParallel
from .config import LlamaConfig
from ..cache.contiguous import KVCache
from .rope import compute_inv_freq


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[..., D] -> [..., D].

        x / sqrt(mean(x², last dim) + eps) * weight. The normalization runs in float32 (squaring bf16
        values loses precision), is cast back to the input dtype, then scaled by `weight`, matching HF.
        """
        dtype = x.dtype
        h = x.float()
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * h.to(dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, config: LlamaConfig) -> None:
        super().__init__()
        # Not persistent: it's derived from the config, so it isn't in (or expected from) the checkpoint.
        self.register_buffer("inv_freq", compute_inv_freq(config), persistent=False)

    def forward(self, positions: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """positions [B, T] (int) -> (cos, sin), each [B, T, Dh] in `dtype`.

        angle[b, t, i] = positions[b, t] * inv_freq[i] for i in [0, Dh/2). HF's layout repeats the
        half-size angles to full width, so dim i and dim i + Dh/2 (one rotation pair) share an angle.
        Angles are computed in float32: at position 100K, bf16 can't even represent the position exactly.
        """
        angles = positions[..., None].float() * self.inv_freq.float()  # [B, T, Dh/2]
        emb = torch.cat([angles, angles], dim=-1)  # [B, T, Dh]
        return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """cat([-x2, x1]) over the last dim, where x1, x2 are its first and second halves."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [B, heads, T, Dh], cos/sin [B, T, Dh] -> rotated x, same shape.

    HF checkpoints use the "rotate half" pairing (dim i with dim i + Dh/2), not interleaved pairs.
    For a pair (a, b) at angle θ: a' = a·cos θ − b·sin θ, b' = b·cos θ + a·sin θ, which is exactly
    x * cos + rotate_half(x) * sin.
    """
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)  # broadcast over the heads dim
    return x * cos + rotate_half(x) * sin


class LlamaAttention(nn.Module):
    def __init__(self, config: LlamaConfig, backend: AttentionBackend, layer_idx: int,
                 tp: TensorParallel = ONE_GPU) -> None:
        super().__init__()
        self.config = config
        self.tp = tp
        self.backend = backend
        self.layer_idx = layer_idx  # which of the cache's per-layer buffers this layer owns
        h, hkv, dh, d = config.num_attention_heads, config.num_key_value_heads, config.head_dim, config.hidden_size
        self.q_proj = nn.Linear(d, h * dh, bias=False)
        self.k_proj = nn.Linear(d, hkv * dh, bias=False)
        self.v_proj = nn.Linear(d, hkv * dh, bias=False)
        self.o_proj = nn.Linear(h * dh, d, bias=False)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, kv_cache: KVCache | None = None,
        key_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """x [B, T, D] -> [B, T, D]. Causal self-attention of the T new tokens.

        `key_valid` [B, Tk] marks real tokens vs left-padding in a batch (M3); None means no padding.

        1. Project to q [B, H, T, Dh] and k, v [B, Hkv, T, Dh] (view + transpose).
        2. Apply RoPE to q and k.
        3. With a cache: store the new k, v and attend over every cached token (Tk = seq_len + T).
           Without one (M0): attend over just these T tokens.
        4. self.backend.prefill(q, k, v) -> [B, H, T, Dh]. Grouped-query attention: each KV head
           serves `config.num_kv_groups` query heads; the backend handles that.
        5. Back to [B, T, H*Dh], then o_proj.
        """
        b, t, _ = x.shape
        dh = self.config.head_dim
        # [B, T, heads*Dh] -> [B, T, heads, Dh] -> [B, heads, T, Dh]: attention runs per head.
        q = self.q_proj(x).view(b, t, -1, dh).transpose(1, 2)
        k = self.k_proj(x).view(b, t, -1, dh).transpose(1, 2)
        v = self.v_proj(x).view(b, t, -1, dh).transpose(1, 2)

        q, k = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)  # v carries content, not position
        if getattr(kv_cache, "ragged", False):
            # M5: one row of every sequence's new tokens; the backend writes them to the paged pool and attends
            # over each sequence's own blocks. [1, heads, N, Dh] -> [N, heads, Dh].
            layer = self.layer_idx
            out = self.backend.forward(q[0].transpose(0, 1), k[0].transpose(0, 1), v[0].transpose(0, 1),
                                       kv_cache.cache.k[layer], kv_cache.cache.v[layer], kv_cache.meta)
            return self.tp.all_reduce(self.o_proj(out.reshape(b, t, -1)))
        if kv_cache is not None:
            # k is cached AFTER RoPE: a token's rotation depends only on its own position, which never
            # changes, so cached keys stay valid for every later query.
            k, v = kv_cache.append(self.layer_idx, k, v)  # now [B, Hkv, seq_len + T, Dh]
        out = self.backend.prefill(q, k, v, key_valid=key_valid)  # [B, H, T, Dh]

        # Concatenate the heads back into one vector per token, then mix them with o_proj.
        return self.tp.all_reduce(self.o_proj(out.transpose(1, 2).reshape(b, t, -1)))


class LlamaMLP(nn.Module):
    def __init__(self, config: LlamaConfig, tp: TensorParallel = ONE_GPU) -> None:
        super().__init__()
        self.tp = tp
        d, f = config.hidden_size, config.intermediate_size
        self.gate_proj = nn.Linear(d, f, bias=False)
        self.up_proj = nn.Linear(d, f, bias=False)
        self.down_proj = nn.Linear(f, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[B, T, D] -> [B, T, D]. SwiGLU: down(silu(gate(x)) * up(x))."""
        return self.tp.all_reduce(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class LlamaDecoderLayer(nn.Module):
    def __init__(self, config: LlamaConfig, backend: AttentionBackend, layer_idx: int,
                 tp: TensorParallel = ONE_GPU) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = LlamaAttention(config, backend, layer_idx, tp)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = LlamaMLP(config, tp)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, kv_cache: KVCache | None = None,
        key_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Pre-norm residual block: x + attn(norm(x)), then + mlp(norm(.)).

        Each sublayer reads a normalized copy and adds its result back onto the unnormalized stream.
        """
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, kv_cache, key_valid)
        return x + self.mlp(self.post_attention_layernorm(x))


class LlamaModel(nn.Module):
    def __init__(self, config: LlamaConfig, backend: AttentionBackend, tp: TensorParallel = ONE_GPU) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(LlamaDecoderLayer(config, backend, i, tp) for i in range(config.num_hidden_layers))
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(config)

    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor, kv_cache: KVCache | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """input_ids, positions [B, T] -> hidden states [B, T, D] after the final norm.

        cos/sin depend only on positions, which are the same for every layer, so compute them once.
        With a cache, every layer writes at the same offset; the cache advances once, after the last.
        `attention_mask` [B, T] (1 = real token, 0 = left-padding) is turned into one padding mask over
        all keys, built once here and shared by every layer.
        """
        t = input_ids.shape[1]
        if kv_cache is not None:
            kv_cache.mark(attention_mask, t)
            key_valid = kv_cache.key_valid(t)
        else:
            key_valid = None if attention_mask is None else attention_mask.to(torch.bool)
        x = self.embed_tokens(input_ids)
        cos, sin = self.rotary_emb(positions, x.dtype)
        for layer in self.layers:
            x = layer(x, cos, sin, kv_cache, key_valid)
        if kv_cache is not None:
            kv_cache.advance(input_ids.shape[1])
        return self.norm(x)


class LlamaForCausalLM(nn.Module):
    def __init__(self, config: LlamaConfig, backend: AttentionBackend | None = None,
                 tp: TensorParallel | None = None) -> None:
        """`config` is the whole model's; `self.config` is this GPU's share of it (the same without `tp`)."""
        super().__init__()
        self.tp = tp or ONE_GPU
        self.config = config = config.shard(self.tp.size)
        self.model = LlamaModel(config, backend or get_backend("torch_ref"), self.tp)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
        last_only: bool = False,
        attention_mask: torch.Tensor | None = None,
        last_index: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """input_ids [B, T] -> logits [B, T, V], or [B, 1, V] with `last_only` or `last_index`.

        `positions` defaults to each row's next positions, which the cache knows (counting real tokens
        only, so padding never shifts a row's RoPE positions). `attention_mask` [B, T] (1 = real,
        0 = left-padding) marks padding in this call's tokens.
        `last_only` skips lm_head for every position but the last; generation only samples from the last,
        and for a 16K-token prompt the full [1, 16384, 128256] bf16 logits would be 4 GB.
        `last_index` [B] is the same for right-padded rows: the column of each row's last real token. For a
        ragged step (M5: input [1, N], paged KV) it indexes the N tokens instead, one per sequence: [S, 1, V].
        """
        if positions is None:
            if kv_cache is not None:
                positions = kv_cache.positions(input_ids, attention_mask)
            elif attention_mask is not None:
                positions = (attention_mask.long().cumsum(dim=1) - 1).clamp_min(0)
            else:
                positions = torch.arange(input_ids.shape[1], device=input_ids.device).expand_as(input_ids)
        hidden = self.model(input_ids, positions, kv_cache, attention_mask)
        if last_index is not None and getattr(kv_cache, "ragged", False):
            hidden = hidden[0, last_index.to(hidden.device)][:, None]
        elif last_index is not None:
            hidden = hidden[torch.arange(hidden.shape[0], device=hidden.device), last_index.to(hidden.device)][:, None]
        elif last_only:
            hidden = hidden[:, -1:]
        return self.lm_head(hidden)
