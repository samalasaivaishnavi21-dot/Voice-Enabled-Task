---
name: Voice RAG ingestion
description: Durable constraints for building the offline corpus index used by the voice RAG service.
---

The offline index builder must advance past an oversized single sentence; overlap logic must never reuse the same sentence as the next chunk.

**Why:** A first smoke run exposed an infinite loop and memory exhaustion when a sentence exceeded the configured chunk size.

**How to apply:** When changing sentence-window chunking, always test a document containing a sentence longer than the target size and verify the output terminates.