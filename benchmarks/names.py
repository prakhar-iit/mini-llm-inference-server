"""The names of the milestones and studies, used by every chart and report."""

ENGINES = {"m0": "No Cache", "m1": "KV Cache", "m2": "Web Server", "m3": "Static Batching", "m4": "Continuous Batching",
           "m5": "Paged Memory", "m6": "Prefix Cache", "m6fi": "FlashInfer Kernel"}
STUDIES = {"S0": "Cost of No Cache", "S1": "Prefill vs Decode", "S2": "Server Overhead and Queueing", "S3": "Batch Size",
           "S4": "Mixed Traffic", "S5": "Memory Pressure", "S6": "Shared Prompts"}

# What each engine adds, for readers who don't know the project. Every engine keeps what the ones before it added.
MEANS = {
    "m0": "Baseline. Rereads the whole text to produce every token.",
    "m1": "Stores the attention keys and values (KV) of earlier text, so each new token only processes itself.",
    "m2": "Puts the engine behind an OpenAI-compatible web server with a request queue. Still one request at a time.",
    "m3": "Runs several requests together as one fixed batch. The next batch starts when the longest answer ends.",
    "m4": "Lets a waiting request join as soon as another one finishes. Also called in-flight or iteration-level batching.",
    "m5": "Gives out KV memory in small pages as text grows, instead of reserving the maximum per request. The idea behind vLLM's PagedAttention.",
    "m6": "Keeps the KV of prompt beginnings that repeat, so shared text is read once. Also called prompt caching.",
    "m6fi": "The same M6 engine with FlashInfer, a faster library for the attention step, in place of our simple PyTorch version.",
}
