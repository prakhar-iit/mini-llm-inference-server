# %% [markdown]
# # From a bare model to continuous batching
#
# Four chapters. Each one takes the code of the chapter before, changes one idea, and checks that the generated tokens stay exactly the same.
#
# The code is a shortened version of this repo's engine, small enough to read in one sitting. It runs on any CPU with a tiny Llama whose weights are random, so the tokens mean nothing. What matters is that they don't change, and how much work it takes to get them. Work is counted in tokens and engine steps, not seconds: speeds are only measured on the GPU.

# %% setup
import math
from collections import deque
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

torch.manual_seed(0)
torch.set_grad_enabled(False)

# %% [markdown]
# ## 1. The model
#
# A language model takes token ids and returns, for each position, a score for every word it knows. The highest score at the last position is the next token.
#
# Inside, each token is a vector of `dim` numbers that passes through a stack of identical layers. Each layer does two things:
#
# - **Attention**: the token looks at the tokens before it and collects information from them.
# - **MLP**: the token is processed on its own.
#
# Shapes used in the code: `N` tokens, `D` size of a token's vector, `H` query heads, `Hkv` key/value heads, `Dh` size of one head.

# %% config
@dataclass
class Config:
    vocab: int = 1000
    dim: int = 64        # D
    layers: int = 2
    heads: int = 4       # H
    kv_heads: int = 2    # Hkv: two query heads share one key/value head, which halves the KV cache
    hidden: int = 128    # inside the MLP

    @property
    def head_dim(self) -> int:  # Dh
        return self.dim // self.heads

# %% [markdown]
# ### Normalization and position
#
# `RMSNorm` keeps the numbers in a sensible range. `rope` tells attention where each token is: it rotates a token's query and key by an angle that depends on its position. A token's rotation never changes once its position is known. Chapter 2 depends on that.

# %% norm_rope
class RMSNorm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)


def rope(positions, head_dim):
    """positions [N] -> cos, sin, each [N, Dh]"""
    freq = 10000 ** (-torch.arange(0, head_dim, 2) / head_dim)
    angles = positions[:, None] * freq
    angles = torch.cat([angles, angles], dim=-1)
    return angles.cos(), angles.sin()


def rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat([-b, a], dim=-1) * sin

# %% [markdown]
# ### Attention
#
# Every token makes three vectors:
#
# - **query**: what am I looking for?
# - **key**: what do I contain?
# - **value**: what do I pass on if someone picks me?
#
# A token's query is compared with every key. The scores become weights that add up to 1, and the result is the weighted sum of the values. The mask hides later tokens, because at generation time they don't exist yet.

# %% attention
def attend(q, k, v):
    """q [H, Nq, Dh], k and v [Hkv, Nk, Dh] -> [H, Nq, Dh]. The new tokens (q) are the last Nq of the Nk tokens."""
    share = q.shape[0] // k.shape[0]  # query heads per key/value head
    k, v = k.repeat_interleave(share, 0), v.repeat_interleave(share, 0)
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])  # [H, Nq, Nk]
    nq, nk = scores.shape[-2:]
    may_see = torch.ones(nq, nk, dtype=torch.bool).tril(nk - nq)  # only itself and earlier tokens
    return scores.masked_fill(~may_see, -math.inf).softmax(-1) @ v


class Attention(nn.Module):
    def __init__(self, cfg: Config, layer: int) -> None:
        super().__init__()
        self.layer, self.head_dim = layer, cfg.head_dim
        self.q_proj = nn.Linear(cfg.dim, cfg.heads * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.dim, cfg.kv_heads * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.dim, cfg.kv_heads * cfg.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.heads * cfg.head_dim, cfg.dim, bias=False)

    def qkv(self, x, cos, sin):
        split = lambda y: y.view(len(x), -1, self.head_dim).transpose(0, 1)  # [N, heads*Dh] -> [heads, N, Dh]
        q, k, v = split(self.q_proj(x)), split(self.k_proj(x)), split(self.v_proj(x))
        return rotate(q, cos, sin), rotate(k, cos, sin), v

    def forward(self, x, cos, sin, kv=None):
        q, k, v = self.qkv(x, cos, sin)
        out = attend(q, k, v)
        return self.o_proj(out.transpose(0, 1).flatten(1))

# %% [markdown]
# ### MLP, layer and the whole model
#
# Each layer adds its result onto the token's vector (`x = x + ...`), so information from earlier layers is never lost. `kv` is passed through and ignored for now: chapters 2 and 3 use it.

# %% model
class MLP(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.dim, cfg.hidden, bias=False)
        self.up_proj = nn.Linear(cfg.dim, cfg.hidden, bias=False)
        self.down_proj = nn.Linear(cfg.hidden, cfg.dim, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Layer(nn.Module):
    def __init__(self, cfg: Config, layer: int, attention) -> None:
        super().__init__()
        self.norm1, self.attn = RMSNorm(cfg.dim), attention(cfg, layer)
        self.norm2, self.mlp = RMSNorm(cfg.dim), MLP(cfg)

    def forward(self, x, cos, sin, kv):
        x = x + self.attn(self.norm1(x), cos, sin, kv)
        return x + self.mlp(self.norm2(x))


class Llama(nn.Module):
    def __init__(self, cfg: Config, attention=Attention) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab, cfg.dim)
        self.layers = nn.ModuleList(Layer(cfg, i, attention) for i in range(cfg.layers))
        self.norm = RMSNorm(cfg.dim)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab, bias=False)
        self.tokens_computed = 0  # how much work the model did

    def forward(self, ids, positions, kv=None):
        """ids and positions [N] -> scores [N, vocab]"""
        self.tokens_computed += len(ids)
        x = self.embed(ids)
        cos, sin = rope(positions, self.cfg.head_dim)
        for layer in self.layers:
            x = layer(x, cos, sin, kv)
        return self.lm_head(self.norm(x))

# %% [markdown]
# ### Generating text
#
# Run the model, take the best next token, add it to the text, and run again on the longer text.

# %% generate_naive
def generate(model, prompt, n):
    tokens = list(prompt)
    for _ in range(n):
        ids = torch.tensor(tokens)  # everything so far, every time
        scores = model(ids, torch.arange(len(ids)))
        tokens.append(scores[-1].argmax().item())
    return tokens[len(prompt):]


cfg = Config()
naive = Llama(cfg)
prompt = torch.randint(0, cfg.vocab, (32,)).tolist()
answer = generate(naive, prompt, 32)
print("first tokens:", answer[:8])
print("tokens computed for a 32-token prompt and a 32-token answer:", naive.tokens_computed)

# %% [markdown]
# > **The problem.** To write 32 tokens the model computed 1,520. Every step recomputes the whole text to get one new token, so the work grows with the square of the length.
#
# **In the repo:** `src/minillm/model/llama.py` and `greedy_generate_no_cache` in `src/minillm/generate.py`, tag `m0`.

# %% [markdown]
# ## 2. The KV cache
#
# Look at what attention needs to produce the next token: the **query of the new token**, and the **keys and values of every token so far**.
#
# An old token's key and value never change. They depend only on that token, the ones before it, and its position. So compute them once, keep them, and from then on feed the model only the newest token.
#
# The two phases of inference come from this:
#
# - **Prefill**: read the whole prompt once and fill the cache. Gives the first token.
# - **Decode**: one token in, one token out, reading the rest from the cache.

# %% kv_cache
class KVCache:
    """One request's keys and values: one buffer per layer, reserved up front for the longest text allowed."""

    def __init__(self, cfg: Config, max_len: int) -> None:
        shape = (cfg.layers, cfg.kv_heads, max_len, cfg.head_dim)
        self.k, self.v = torch.zeros(shape), torch.zeros(shape)
        self.length = 0  # tokens stored so far; also the position of the next token

    def append(self, layer, k, v):
        """Store the new tokens' k and v; return those of every token so far."""
        end = self.length + k.shape[1]
        self.k[layer, :, self.length:end] = k
        self.v[layer, :, self.length:end] = v
        return self.k[layer, :, :end], self.v[layer, :, :end]

# %% [markdown]
# Attention changes by one line:

# %% cached_attention
class CachedAttention(Attention):
    def forward(self, x, cos, sin, kv=None):
        q, k, v = self.qkv(x, cos, sin)
        k, v = kv.append(self.layer, k, v)  # new tokens' k and v in, every token's k and v out
        out = attend(q, k, v)
        return self.o_proj(out.transpose(0, 1).flatten(1))

# %% [diff] Attention.forward > CachedAttention.forward

# %% [markdown]
# The loop changes more. The prompt goes in once, and after that one token at a time:

# %% generate_cached
def generate_cached(model, prompt, n):
    kv = KVCache(model.cfg, max_len=len(prompt) + n)
    new, answer = list(prompt), []  # prefill: the first pass takes the whole prompt
    while True:
        positions = torch.arange(kv.length, kv.length + len(new))
        scores = model(torch.tensor(new), positions, kv)
        kv.length += len(new)  # once per pass, after every layer has written
        answer.append(scores[-1].argmax().item())
        if len(answer) == n:
            return answer
        new = [answer[-1]]  # decode: only the newest token


cached = Llama(cfg, CachedAttention)
cached.load_state_dict(naive.state_dict())  # the same weights
assert generate_cached(cached, prompt, 32) == answer
print("same tokens as before: yes")
print("tokens computed:", naive.tokens_computed, "->", cached.tokens_computed)

# %% [markdown]
# 63 is 32 prompt tokens plus 31 decode steps. The last token is never fed back in.
#
# > **The new problem.** The cache costs memory, and we reserve it for the longest text a request *might* reach. A server with many requests reserves a lot of memory that stays empty.
#
# **In the repo:** `src/minillm/cache/contiguous.py`, tag `m1`.

# %% [markdown]
# ## 3. The paged KV cache
#
# Suppose the server allows 256 tokens per request. Reserving 256 for each of these six requests wastes most of the memory:

# %% waste
MAX_LEN, BLOCK = 256, 16
lengths = [20, 35, 50, 90, 130, 200]  # tokens each request really has
blocks_needed = [math.ceil(n / BLOCK) for n in lengths]
reserved, paged_use = MAX_LEN * len(lengths), BLOCK * sum(blocks_needed)
print(f"used by real tokens      {sum(lengths):5} tokens")
print(f"reserved for the longest {reserved:5} tokens, {1 - sum(lengths) / reserved:.0%} empty")
print(f"in blocks of {BLOCK}          {paged_use:5} tokens, {1 - sum(lengths) / paged_use:.0%} empty")

# %% [markdown]
# The fix is the one operating systems use for memory. Cut the cache into small **blocks** of 16 tokens, and give a request another block only when it needs one. The blocks can be anywhere in memory. Each request keeps a **block table**, a list of the blocks it owns, in order.
#
# To find the token at position `p`:
#
# ```
# block  = table[p // 16]
# offset = p % 16
# ```
#
# Three small pieces: a manager that hands out block numbers, the pool that holds the memory, and a description of one step.

# %% paged_cache
class BlockManager:
    """Which blocks are free. Only numbers, no tensors."""

    def __init__(self, num_blocks: int) -> None:
        self.free = deque(range(num_blocks))

    def allocate(self, n: int) -> list[int]:
        return [self.free.popleft() for _ in range(n)]

    def release(self, table: list[int]) -> None:
        self.free.extend(table)
        table.clear()


class Pool:
    """All the KV memory there is, allocated once and shared by every request."""

    def __init__(self, cfg: Config, num_blocks: int) -> None:
        shape = (cfg.layers, num_blocks, BLOCK, cfg.kv_heads, cfg.head_dim)
        self.k, self.v = torch.zeros(shape), torch.zeros(shape)


@dataclass
class Step:
    """One pass of the model over several requests: (block table, tokens already cached, new tokens) for each."""

    pool: Pool
    rows: list[tuple[list[int], int, int]]

    def positions(self):
        return torch.cat([torch.arange(start, start + n) for _, start, n in self.rows])

# %% [markdown]
# There is a second gain. The new tokens of all requests go through the model **in one row, one after another, with no padding**. Three requests with 20, 35 and 50 tokens become one input of 105. The MLP doesn't care which request a token belongs to. Only attention has to keep requests apart, by reading only the request's own blocks.

# %% paged_attention
class PagedAttention(Attention):
    def forward(self, x, cos, sin, kv=None):
        q, k, v = self.qkv(x, cos, sin)
        pool_k, pool_v = kv.pool.k[self.layer], kv.pool.v[self.layer]
        out, at = [], 0
        for table, start, n in kv.rows:  # one request at a time; the real kernels do them all at once on the GPU
            p = torch.arange(start, start + n)
            blocks = torch.tensor(table)
            pool_k[blocks[p // BLOCK], p % BLOCK] = k[:, at:at + n].transpose(0, 1)  # write the new tokens
            pool_v[blocks[p // BLOCK], p % BLOCK] = v[:, at:at + n].transpose(0, 1)
            all_k = pool_k[blocks].flatten(0, 1)[:start + n].transpose(0, 1)  # read every token of this request
            all_v = pool_v[blocks].flatten(0, 1)[:start + n].transpose(0, 1)
            out.append(attend(q[:, at:at + n], all_k, all_v))
            at += n
        return self.o_proj(torch.cat(out, dim=1).transpose(0, 1).flatten(1))

# %% [markdown]
# Two requests of different lengths, prefilled together, then decoded together. Watch the block tables: the first request's blocks end up in two separate places, and nothing breaks.

# %% paged_demo
paged = Llama(cfg, PagedAttention)
paged.load_state_dict(naive.state_dict())
pool, manager = Pool(cfg, num_blocks=8), BlockManager(8)

prompts = [prompt[:20], prompt[:30]]
tables = [manager.allocate(math.ceil(len(p) / BLOCK)) for p in prompts]
print("after prefill:        ", tables)


def last_token_of_each(rows, scores):
    ends = torch.tensor([n for _, _, n in rows]).cumsum(0) - 1
    return scores[ends].argmax(-1).tolist()


rows = [(t, 0, len(p)) for t, p in zip(tables, prompts)]
step = Step(pool, rows)
newest = last_token_of_each(rows, paged(torch.tensor(prompts[0] + prompts[1]), step.positions(), step))
answers = [[t] for t in newest]
for i in range(15):
    rows = []
    for table, p in zip(tables, prompts):
        cached_tokens = len(p) + i
        if cached_tokens == len(table) * BLOCK:  # its last block is full
            table += manager.allocate(1)
        rows.append((table, cached_tokens, 1))
    step = Step(pool, rows)
    newest = last_token_of_each(rows, paged(torch.tensor(newest), step.positions(), step))
    for a, t in zip(answers, newest):
        a.append(t)
print("after 15 decode steps:", tables)
assert answers == [generate(naive, p, 16) for p in prompts]
print("same tokens as the naive model: yes")

# %% [markdown]
# > **The new problem.** We picked these two requests by hand. In a server, requests arrive at any time and finish at different times. Something has to decide, at every step, who runs.
#
# **In the repo:** `src/minillm/cache/paged.py`, `engine/block_manager.py` and `attention/paged_torch_ref.py`, tag `m5`. The repo added batching first (`m3`, `m4`) and paging after. Here paging comes first, because the scheduler is simpler on top of it.

# %% [markdown]
# ## 4. The scheduler: static, dynamic and continuous batching
#
# One decode step for 30 requests takes a GPU far less than 30 times as long as a step for one, so we want many requests in each pass. The question is **when a waiting request may join**:
#
# | Batching | A new batch starts when | A request can join a running batch |
# |---|---|---|
# | **Static** | the batch is full | No |
# | **Dynamic** | the batch is full, **or the first request has waited long enough** | No |
# | **Continuous** | there is no "batch": the scheduler decides again at every step | **Yes, as soon as a place is free** |
#
# Dynamic batching fixes one problem of static batching, waiting for a batch to fill up. It keeps the other one: once started, everyone waits for the longest answer. That is fine for image models, where every input takes the same time. Answers from a language model can be 5 tokens or 5,000.
#
# First, a request and the rule for each kind of batching. This one function is the whole difference between them:

# %% policies
@dataclass(eq=False)
class Request:
    name: str
    prompt: list[int]
    max_tokens: int
    arrives: int = 0  # the engine step at which it shows up
    output: list[int] = field(default_factory=list)
    table: list[int] = field(default_factory=list)  # its blocks
    cached: int = 0  # tokens whose k and v are in the pool
    history: dict[int, str] = field(default_factory=dict)  # what it did at each step, for the picture

    @property
    def tokens(self) -> list[int]:
        return self.prompt + self.output

    @property
    def done(self) -> bool:
        return len(self.output) == self.max_tokens


MAX_WAIT = 3  # dynamic batching: steps the first request may wait


def may_admit(policy, waiting, running, places, now, more_coming):
    if policy == "continuous":
        return len(running) < places
    if running:
        return False  # static and dynamic: the batch is closed
    full = len(waiting) >= places or not more_coming
    if policy == "static":
        return full
    return full or now - waiting[0].arrives >= MAX_WAIT  # dynamic

# %% [markdown]
# Now the engine. Every call to `step` does one pass of the model:
#
# 1. **Admit** waiting requests if the rule allows it and there are blocks for them, and prefill them.
# 2. Otherwise **decode** one token for every running request.
#
# If a running request needs a block and none is free, the newest request is **preempted**: it gives back its blocks, returns to the front of the queue, and is recomputed later. That is safe because its tokens are kept, and the cache can always be rebuilt from the tokens.

# %% engine
class Engine:
    def __init__(self, model, policy="continuous", places=4, num_blocks=64) -> None:
        self.model, self.policy, self.places = model, policy, places
        self.pool, self.blocks = Pool(model.cfg, num_blocks), BlockManager(num_blocks)
        self.coming, self.waiting, self.running = [], deque(), []
        self.now = self.preemptions = 0

    def admit(self) -> list[Request]:
        admitted = []
        if self.waiting and may_admit(self.policy, self.waiting, self.running, self.places, self.now, bool(self.coming)):
            while self.waiting and len(self.running) < self.places:
                req = self.waiting[0]
                need = math.ceil(len(req.tokens) / BLOCK)
                if need + len(self.running) > len(self.blocks.free):  # keep one block for each running request
                    break
                req.table = self.blocks.allocate(need)
                self.running.append(self.waiting.popleft())
                admitted.append(req)
        return admitted

    def grow(self) -> None:
        """A block for every request whose last one is full. None free: preempt the newest request."""
        for req in list(self.running):
            while req in self.running and not req.done and req.cached == len(req.table) * BLOCK:
                if self.blocks.free:
                    req.table += self.blocks.allocate(1)
                else:
                    victim = self.running.pop()
                    self.blocks.release(victim.table)
                    victim.cached = 0
                    self.waiting.appendleft(victim)
                    self.preemptions += 1

    def step(self) -> None:
        while self.coming and self.coming[0].arrives <= self.now:
            self.waiting.append(self.coming.pop(0))
        batch, kind = self.admit(), "prefill"
        if not batch:
            self.grow()
            batch, kind = [r for r in self.running if not r.done], "decode"
        if batch:
            new = [r.tokens[r.cached:] for r in batch]  # the whole prompt on a prefill, one token on a decode
            step = Step(self.pool, [(r.table, r.cached, len(n)) for r, n in zip(batch, new)])
            scores = self.model(torch.tensor(sum(new, [])), step.positions(), step)
            for req, n, token in zip(batch, new, last_token_of_each(step.rows, scores)):
                req.cached += len(n)
                req.output.append(token)
        self.record(batch, kind)
        self.leave()
        self.now += 1

    def leave(self) -> None:
        """Continuous: a finished request frees its place at once. Static and dynamic: when the whole batch is done."""
        done = [r for r in self.running if r.done]
        if self.policy == "continuous" or len(done) == len(self.running):
            for req in done:
                self.running.remove(req)
                self.blocks.release(req.table)

    def record(self, batch, kind) -> None:
        for req in self.waiting:
            req.history[self.now] = "waits"
        for req in self.running:
            req.history[self.now] = kind if req in batch else "finished, holds its place" if req.done else "paused"

    def run(self, requests) -> None:
        self.coming = sorted(requests, key=lambda r: r.arrives)
        while self.coming or self.waiting or self.running:
            self.step()

# %% [markdown]
# Seven requests, four places, and answers from 3 to 20 tokens. The same requests under each rule:

# %% compare
def make_requests():
    #      name, prompt tokens, answer tokens, arrives at step
    spec = [("A", 12, 20, 0), ("B", 20, 4, 0), ("C", 8, 6, 1), ("D", 30, 3, 8),
            ("E", 16, 8, 9), ("F", 10, 5, 10), ("G", 24, 12, 11)]
    g = torch.Generator().manual_seed(1)
    return [Request(n, torch.randint(0, cfg.vocab, (p,), generator=g).tolist(), a, t) for n, p, a, t in spec]


LETTER = {"waits": ".", "prefill": "P", "decode": "#", "paused": "=", "finished, holds its place": "x"}
timelines, results = {}, {}
for policy in ["static", "dynamic", "continuous"]:
    requests, engine = make_requests(), Engine(paged, policy)
    engine.run(requests)
    first = [min(s for s, what in r.history.items() if what == "prefill") - r.arrives + 1 for r in requests]
    total = sum(len(r.output) for r in requests)
    print(f"{policy}: {engine.now} steps, {total / engine.now:.1f} tokens per step, "
          f"first token after {sum(first) / len(first):.1f} steps on average")
    for r in requests:
        print("  ", r.name, "".join(LETTER.get(r.history.get(s), " ") for s in range(engine.now)))
    assert all(r.output == generate(naive, r.prompt, r.max_tokens) for r in requests)
    assert len(engine.blocks.free) == 64  # every block came back
    timelines[policy] = [(r.name, [r.history.get(s) for s in range(engine.now)]) for r in requests]
    results[policy] = {"steps": engine.now, "per_step": total / engine.now, "first": sum(first) / len(first)}
print("\n. waits   P prefill   # decode   = paused by someone's prefill   x finished, but holds its place")
print("same tokens as the naive model, in all three: yes")

# %% [markdown]
# Read the picture row by row:
#
# - **Static**: A, B and C arrive first but wait for a fourth request to fill the batch.
# - **Dynamic**: A, B and C start after 3 steps without waiting for D. But D now has to wait for A's 20 tokens, because the batch is closed.
# - **Continuous**: A and B start at once, and C one step later. When B finishes, its place is free for the next request. The cost is the `=`: running requests pause for a step while a newcomer's prompt is read.
#
# One step counts as one unit here. On a GPU, a step with a long prefill takes longer than a decode step, so that pause can hurt. Splitting long prompts into pieces, called chunked prefill, is the usual fix. The repo doesn't have it yet.
#
# ### When memory runs out
#
# Three requests start with 10 tokens each and grow to 30. Each needs one block at first and two later, but there are only 5 blocks. The newest request, Z, loses its place and comes back when there is room:

# %% preempt
requests = [Request(name, prompt[i:i + 10], 20) for i, name in enumerate("XYZ")]
engine = Engine(paged, "continuous", num_blocks=5)
engine.run(requests)
for r in requests:
    print("  ", r.name, "".join(LETTER.get(r.history.get(s), " ") for s in range(engine.now)))
assert engine.preemptions == 1
assert all(r.output == generate(naive, r.prompt, r.max_tokens) for r in requests)
print("same tokens as the naive model: yes")

# %% [markdown]
# Z's second `P` reads its prompt and the tokens it had already written, then it carries on where it stopped.

# %% [markdown]
# **In the repo:** `src/minillm/engine/scheduler.py` and `engine/core.py`. Static batching is tag `m3`, continuous is `m4`, and the version on paged memory with preemption is `m5`. The repo never had a dynamic version with a waiting time: `m3` starts a batch with whoever is waiting, which is dynamic batching with a wait of zero.
#
# ## What each chapter changed
#
# | Chapter | Main change | What it saves | What it costs |
# |---|---|---|---|
# | 1. Model | | | Recomputes the whole text for every token |
# | 2. KV cache | Attention stores and reuses keys and values | Computation | Memory, reserved for the longest text |
# | 3. Paged cache | Memory in blocks, one table per request | Memory | A lookup for every read and write |
# | 4. Continuous batching | The scheduler decides at every step | Waiting, and idle places | Pauses while new prompts are read |
#
# The repo goes two steps further, not shown here: a **prefix cache** (`m6`), where requests with the same beginning share blocks, and **FlashInfer**, a GPU kernel that replaces the `for` loop in `PagedAttention`.
#
# ## Check yourself
#
# 1. Why is it safe to cache a key after its rotation?
# 2. Why does the last generated token never enter the cache?
# 3. With blocks of 16, what is the most memory one request can waste? What gets worse if blocks are much smaller?
# 4. Under which traffic would static and continuous batching perform the same?
# 5. After a preemption, why does the request prefill its answer so far, and not only its prompt?
