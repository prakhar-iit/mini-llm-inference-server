"""The names of the milestones and studies, used by every chart and report."""

ENGINES = {"m0": "No Cache", "m1": "KV Cache", "m2": "Web Server", "m3": "Static Batching", "m4": "Continuous Batching",
           "m5": "Paged Memory", "m6": "Prefix Cache", "m6fi": "FlashInfer Kernel"}
STUDIES = {"S0": "Cost of No Cache", "S1": "Prefill vs Decode", "S2": "Server Overhead and Queueing", "S3": "Batch Size",
           "S4": "Mixed Traffic", "S5": "Memory Pressure", "S6": "Shared Prompts"}
