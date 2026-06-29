# Memory management in edge-llm-kit

The OOM tripwire lives in edgellm/memory.py. Before any heavy model loads, guard() reads
the live available RAM via psutil and refuses the load with a MemoryCeilingError if it
would push the machine below the OS reserve floor. This prevents swap-death instead of
letting macOS thrash and kill processes.

The vector store uses float32 vectors, which halves memory versus float64 for identical
recall. Vectors are L2-normalized so cosine similarity is a plain dot product, and top-k
selection uses argpartition so the full score array is never sorted.

The language model is loaded in 4-bit, which is roughly a quarter of the memory of fp16
weights. The 8,000 token context cap bounds the KV cache, which is the term that grows
linearly with context length and is the real out-of-memory risk on unified memory.
