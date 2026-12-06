# Deep Research Agent Harness (GR2)

**Design and Implementation of an Agentic Harness with Self-Evolving Multi-Tier Cognitive Memory for Autonomous Deep Research**

---

## Architecture Overview (4-Layer Design)

1. **Layer 1 – Interactive UI (`src/ui/`):**
   - Built with **Chainlit** to stream real-time reasoning steps, sub-agent tool traces, token budget utilization, and memory state diffs.
2. **Layer 2 – Agent Harness Core Runtime (`src/harness/`):**
   - **Context & Budget Controller (`compactor.py`):** Tracks token usage, injects `Procedural Memory` rules at session start, and performs **Auto-Compaction** into a `StateSnapshot` when Working Memory reaches 70% of the token budget while deterministically preserving 100% of `preserved_citations`.
   - **Planner (`planner.py`):** Pre-checks `TemporalSemanticStore` for existing facts and decomposes complex multi-hop research questions into 2–4 structured `SubQueryTask` nodes.
   - **Isolated Sub-agent Workers (`subagent.py`):** Executes **Context Forking** in parallel (`Send` API) with isolated message buffers to read raw retrieved chunks and returns only compact `StructuredEvidenceCard` objects (~300–500 tokens). Marks offline/fallback cards as `degraded=True` (`confidence_score=0.40`) so unverified heuristic claims never poison Long-Term Memory.
   - **Verification & Critic Gate (`verifier.py`):** Tier 1 deterministic check (`source_chunk_id` was retrieved this session *and* exists via `get_chunk_by_id`) + Tier 2 LLM groundedness judge that re-scores each claim against the original chunk text (`>= 0.80`). Fails closed; degraded cards are never verified.
   - **Self-Correction Loop (`graph.py`, `planner.py`):** Sub-queries with no verified evidence are re-planned for another round, bounded by `MAX_RESEARCH_ITERATIONS`.
   - **Memory Committer (`committer.py`):** Only gate-approved claims are written to Temporal Semantic Memory, superseding older facts non-destructively.
   - **Session Distiller (`distiller.py`):** Logs each episode and distils a `ProceduralRule` from successful sessions for future runs.
   - **MCP Tool Gateway & Gemini LLM Gateway (`tools.py`, `llm.py`):** Routes Harness tool calls through standardized MCP interfaces and wraps the Gemini Interactions API (`gemini-3.8-flash` with automatic failover and `LLM_ENABLED` hermetic test control).
   - **Orchestrator (`graph.py`):** Explicit cyclic control flow built on **LangGraph (`StateGraph`)**.
3. **Layer 3 – MCP Tools & 3-Tier Cognitive Memory Engine (`src/memory/` & `src/mcp_servers/`):**
   - **Tier 1 (Working Memory):** Active session state, scratchpad, and hypotheses.
   - **Tier 2 (Temporal Semantic Memory - `temporal_store.py`):** Stores verified facts with temporal validity (`valid_from`, `valid_to`, `status: ACTIVE | SUPERSEDED`) and non-destructive **Temporal Conflict Resolution**.
   - **Tier 3 (Episodic & Procedural Memory - `episodic_store.py`):** Stores past research traces and reusable query strategies.
   - **FastMCP Servers (`rag_server.py`, `memory_server.py`):** Standardized Model Context Protocol servers for Hybrid RAG (Qdrant Dense + BM25 + Reranker) and Memory Read/Write operations.
4. **Layer 4 – Observability & Evaluation (`src/observability/`, `src/baselines/`, `scripts/`):**
   - Telemetry, thread-safe `RunTelemetry` token/latency accounting, and OpenTelemetry context propagation powered by **Langfuse**.
   - 3-Dimensional Benchmark Suite (`scripts/run_benchmarks.py`) built on real corporate SEC 10-K/10-Q/8-K filings from **`PatronusAI/financebench`** (`data/corpus/financebench_sec_filings.jsonl`, 810 real filing pages), comparing **System 1 (Hybrid RAG GR1)** vs. **System 2 (Standard ReAct Agent)** vs. **System 3 (Proposed Harness + 3-Tier Memory)** across Multi-hop Financial QA (`Dataset A`, 50 items) and Multi-session SEC Temporal Chains (`Dataset B`, 10 chains / 37 turns).

---

## Quick Start

```powershell
# 1. Create virtual environment and install dependencies via uv
uv sync --all-groups

# 2. Configure environment variables
Copy-Item .env.example .env
# Edit .env with your GEMINI_API_KEY and LANGFUSE keys

# 3. Run unit tests
uv run pytest -v

# 4. Rebuild benchmark datasets & run 3D Benchmark (smoke or full)
uv run python scripts/build_benchmark_datasets.py
uv run python scripts/run_benchmarks.py --mode smoke
```
