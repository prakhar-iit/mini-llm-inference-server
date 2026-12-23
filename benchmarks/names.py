"""The names of the engines, used by every chart and report. Code and files keep the short codes: git tags m0 to m6 for the
engines, S0 to S6 for the study scripts and notes. Readers see the names only, never a number."""

# engine code: (place in the report, also its key in the report's text file; full name, short name for chart axes)
_STEPS = {
    "m0": (1, "Naive Inference Engine", "Naive"),
    "m1": (2, "Inference Engine with KV Cache", "KV Cache"),
    "m2": (3, "Inference Engine with API Server Latency", "API Server"),
    "m3": (4, "Inference Engine with Static Batching, KV Cache", "Static Batching"),
    "m4": (5, "Inference Engine with Continuous Batching, KV Cache", "Continuous Batching"),
    "m5": (7, "Inference Engine with Continuous Batching, KV Cache, PagedKV Cache", "PagedKV Cache"),
    "m6": (8, "Inference Engine with Continuous Batching, KV Cache, PagedKV Cache, Prefix Cache", "Prefix Cache"),
    "m6fi": (9, "Inference Engine with Continuous Batching, KV Cache, PagedKV Cache, Prefix Cache, Flash Attention (FlashInfer)", "Flash Attention"),
}
ORDER = {e: s[0] for e, s in _STEPS.items()}
ENGINES = {e: s[1] for e, s in _STEPS.items()}
SHORT = {e: s[2] for e, s in _STEPS.items()}
COMPARISON = (6, "Comparison: Static Batching vs Continuous Batching", "Static vs Continuous")

# What each engine adds, for readers who don't know the project. Every engine keeps what the ones before it added.
MEANS = {
    "m0": "Baseline. Rereads the whole text to produce every token.",
    "m1": "Stores the attention keys and values (KV) of earlier text, so each new token only processes itself.",
    "m2": "Puts the engine behind an OpenAI-compatible web server with a request queue. Still one request at a time.",
    "m3": "Runs several requests together as one fixed batch. The next batch starts when the longest answer ends.",
    "m4": "Lets a waiting request join as soon as another one finishes. Replaces static batching. Also called in-flight or iteration-level batching.",
    "m5": "Gives out KV memory in small pages as text grows, instead of reserving the maximum per request. The idea behind vLLM's PagedAttention.",
    "m6": "Keeps the KV of prompt beginnings that repeat, so shared text is read once. Also called prompt caching.",
    "m6fi": "Swaps our simple PyTorch attention for FlashInfer, a fast library that reads the pages in place.",
}


def axis(engine: str) -> str:
    """The short name on two lines, for a chart axis."""
    return SHORT[engine].replace(" ", "\n", 1)
