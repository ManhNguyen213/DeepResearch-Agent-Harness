"""Phase 4 3-Dimensional Benchmark Runner & Publication Chart Generator (GR2).

Compares 3 Systems on identical Corpus + Retriever + Foundation Model:
    1. ``baseline_rag``     : Single-turn Hybrid RAG (GR1 baseline)
    2. ``standard_react``   : Multi-step ReAct Agent (monolithic messages, no isolation/memory)
    3. ``proposed_harness`` : Proposed Agent Harness + Sub-agent Isolation + Auto-Compaction + 3-Tier Memory

Usage Examples:
    # Pilot smoke run (5 Multi-hop QA + 2 Temporal Chains across all 3 systems, traced on Langfuse)
    uv run python scripts/run_benchmarks.py --mode smoke

    # Full academic benchmark (50 Multi-hop QA + 10 Temporal Chains = 87 queries x 3 systems)
    uv run python scripts/run_benchmarks.py --mode full

    # Fast offline deterministic dry-run (no LLM API calls)
    uv run python scripts/run_benchmarks.py --mode smoke --offline
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from qdrant_client import QdrantClient

from src.baselines import run_baseline_rag, run_baseline_react, run_proposed_harness
from src.config import get_settings
from src.harness import tools
from src.mcp_servers import memory_server, rag_server
from src.memory.embeddings import get_shared_embedder
from src.memory.episodic_store import EpisodicProceduralStore
from src.memory.temporal_store import TemporalSemanticStore
from src.observability.evaluator import (
    ChainTurnEvalResult,
    QuestionEvalResult,
    SystemAggregateMetrics,
    aggregate_benchmark_metrics,
    evaluate_multihop_item,
    evaluate_temporal_turn,
)
from src.observability.tracing import flush_traces, is_langfuse_configured

ROOT = Path(__file__).resolve().parent.parent
DATASET_A_PATH = ROOT / "data/benchmarks/dataset_a_multihop_qa.json"
DATASET_B_PATH = ROOT / "data/benchmarks/dataset_b_temporal_chains.json"
DEFAULT_OUTPUT_DIR = ROOT / "data/benchmarks/results"

DISPLAY_NAMES = {
    "baseline_rag": "Sys 1: Hybrid RAG (GR1)",
    "standard_react": "Sys 2: Standard ReAct",
    "proposed_harness": "Sys 3: Proposed Harness",
}
COLORS = {
    "baseline_rag": "#64748B",
    "standard_react": "#F59E0B",
    "proposed_harness": "#0F766E",
}


def _reset_isolated_memory_stores(storage_dir: Path) -> None:
    """Bind clean SQLite + Qdrant memory stores for a fresh benchmark pass without touching prod DB."""
    if memory_server._store is not None:
        if memory_server._store._qdrant is not None:
            memory_server._store._qdrant.close()
        memory_server._store.close()
    if memory_server._episodic is not None:
        memory_server._episodic.close()

    if storage_dir.exists():
        shutil.rmtree(storage_dir, ignore_errors=True)
    storage_dir.mkdir(parents=True, exist_ok=True)

    settings = get_settings()
    qdrant_mem_path = storage_dir / "semantic_memory"
    qdrant_mem_path.mkdir(parents=True, exist_ok=True)
    db_file = storage_dir / "benchmark_memory.db"

    memory_server._store = TemporalSemanticStore(
        db_path=db_file,
        qdrant_client=QdrantClient(path=str(qdrant_mem_path)),
        embedder=get_shared_embedder(settings),
    )
    memory_server._episodic = EpisodicProceduralStore(db_path=db_file)


def generate_benchmark_charts(
    summaries: dict[str, SystemAggregateMetrics],
    temporal_by_sys: dict[str, list[ChainTurnEvalResult]],
    charts_dir: Path,
) -> list[Path]:
    """Render 4 publication-ready 300-DPI charts for the GR2 Thesis Report."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    systems = [s for s in ("baseline_rag", "standard_react", "proposed_harness") if s in summaries]
    labels = [DISPLAY_NAMES.get(s, s) for s in systems]
    colors = [COLORS.get(s, "#334155") for s in systems]
    saved_paths: list[Path] = []

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # Chart 1: Multi-hop QA Quality (4 metrics grouped bar chart)
    fig, ax = plt.subplots(figsize=(9.8, 5.2))
    metric_keys = [
        ("faithfulness", "Faithfulness"),
        ("answer_completeness", "Completeness"),
        ("citation_precision", "Citation Precision"),
        ("citation_recall", "Citation Recall"),
    ]
    x = list(range(len(metric_keys)))
    width = 0.25
    for idx, sys_name in enumerate(systems):
        vals = [getattr(summaries[sys_name], mk) * 100.0 for mk, _ in metric_keys]
        offset = (idx - (len(systems) - 1) / 2) * width
        bars = ax.bar(
            [pos + offset for pos in x],
            vals,
            width=width,
            label=DISPLAY_NAMES.get(sys_name, sys_name),
            color=COLORS.get(sys_name, "#334155"),
        )
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metric_keys])
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 112)
    ax.set_title("Dimension 1: Multi-hop QA Research Quality Comparison", pad=32)
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=len(systems),
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    p1 = charts_dir / "fig1_multihop_quality.png"
    fig.savefig(p1, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p1)

    # Chart 2: Working Memory Footprint vs Total LLM Tokens per Query (Multi-Session)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.8))
    wm_vals = [
        summaries[s].avg_working_memory_tokens_multisession
        or summaries[s].avg_working_memory_tokens_multihop
        for s in systems
    ]
    tot_vals = [
        summaries[s].avg_total_tokens_multisession or summaries[s].avg_total_tokens_multihop
        for s in systems
    ]

    b0 = axes[0].bar(labels, wm_vals, color=colors, width=0.52)
    axes[0].set_title("Peak Working Memory (Multi-Session Avg)")
    axes[0].set_ylabel("Tokens in Main Agent Context")
    axes[0].set_ylim(0, max([*wm_vals, 1.0]) * 1.15)
    axes[0].tick_params(axis="x", rotation=12)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    for bar in b0:
        h = bar.get_height()
        axes[0].annotate(
            f"{h:.0f}",
            (bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
        )

    b1 = axes[1].bar(labels, tot_vals, color=colors, width=0.52)
    axes[1].set_title("Total LLM Tokens / Query (Multi-Session Avg)")
    axes[1].set_ylabel("Cumulative Input + Output Tokens")
    axes[1].set_ylim(0, max([*tot_vals, 1.0]) * 1.15)
    axes[1].tick_params(axis="x", rotation=12)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    for bar in b1:
        h = bar.get_height()
        axes[1].annotate(
            f"{h:.0f}",
            (bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
        )

    fig.suptitle("Dimension 3: Harness Context Isolation & Multi-Session Token Efficiency", y=1.03, fontsize=12)
    fig.tight_layout()
    p2 = charts_dir / "fig2_token_and_memory_efficiency.png"
    fig.savefig(p2, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p2)

    # Chart 3: Working Memory Trajectory across Sequential Multi-session Turns
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    all_xs: set[int] = set()
    for sys_name in systems:
        turns = temporal_by_sys.get(sys_name, [])
        if not turns:
            continue
        by_turn: dict[int, list[int]] = {}
        for t in turns:
            by_turn.setdefault(t.turn_index, []).append(t.working_memory_tokens)
        xs = sorted(by_turn.keys())
        all_xs.update(xs)
        ys = [sum(by_turn[k]) / len(by_turn[k]) for k in xs]
        ax.plot(
            xs,
            ys,
            marker="o",
            linewidth=2.2,
            label=DISPLAY_NAMES.get(sys_name, sys_name),
            color=COLORS.get(sys_name, "#334155"),
        )
    if all_xs:
        ax.set_xticks(sorted(all_xs))
    ax.set_xlabel("Sequential Session Turn Index")
    ax.set_ylabel("Working Memory Context Size (Tokens)")
    ax.set_title("Dimension 2 & 3: Multi-Session Working Memory Scaling (Turn 1 -> Turn 10)", pad=32)
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=len(systems),
    )
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    p3 = charts_dir / "fig3_multisession_token_trajectory.png"
    fig.savefig(p3, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p3)

    # Chart 4: Temporal Conflict Accuracy, Turn-10 Rot Resistance & Auditable Lifecycle Tracking
    fig, ax = plt.subplots(figsize=(9.6, 5.2))
    temp_metrics = [
        ("temporal_conflict_accuracy", "Temporal Conflict\nAccuracy (%)"),
        ("context_rot_resistance", "Cross-Session Synthesis\nAccuracy (%)"),
        ("temporal_lifecycle_verified_pct", "Auditable ACTIVE/SUPERSEDED\nLifecycle State (%)"),
    ]
    x2 = list(range(len(temp_metrics)))
    for idx, sys_name in enumerate(systems):
        vals = [getattr(summaries[sys_name], mk) for mk, _ in temp_metrics]
        offset = (idx - (len(systems) - 1) / 2) * width
        bars = ax.bar(
            [pos + offset for pos in x2],
            vals,
            width=width,
            label=DISPLAY_NAMES.get(sys_name, sys_name),
            color=COLORS.get(sys_name, "#334155"),
        )
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                (bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=8.5,
            )
    ax.set_xticks(x2)
    ax.set_xticklabels([lbl for _, lbl in temp_metrics])
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 112)
    ax.set_title("Dimension 2: Multi-Session Temporal Conflict & Lifecycle Evaluation", pad=32)
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=len(systems),
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    p4 = charts_dir / "fig4_temporal_conflict_and_rot.png"
    fig.savefig(p4, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p4)

    return saved_paths


def export_summary_csv(
    summaries: dict[str, SystemAggregateMetrics], csv_path: Path
) -> None:
    """Write a clean comparative CSV table of all 3D metrics for the GR2 report."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(SystemAggregateMetrics.model_fields.keys())
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for sys_name in ("baseline_rag", "standard_react", "proposed_harness"):
            if sys_name in summaries:
                writer.writerow(summaries[sys_name].model_dump())


def run_benchmark_suite(
    *,
    max_a: int = 5,
    max_b_chains: int = 2,
    working_context_budget: int = 12000,
    use_llm: bool | None = None,
    use_llm_judge: bool = False,
    enable_rerank: bool = False,
    pace_seconds: float = 0.0,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    """Execute the 3-system benchmark across Dataset A and Dataset B and export artifacts."""
    if enable_rerank:
        os.environ["RERANKER_MODEL"] = "cross-encoder/ms-marco-MiniLM-L-6-v2"
        get_settings.cache_clear()
        rag_server._retriever = None

    # Warm up shared HybridRetriever once before timing queries so index initialization isn't charged to Q1
    print("Initializing HybridRetriever (Qdrant Dense + BM25 RRF)...", flush=True)
    rag_server.get_retriever()

    dataset_a: list[dict[str, Any]] = json.loads(DATASET_A_PATH.read_text(encoding="utf-8"))[:max_a]
    all_chains: list[dict[str, Any]] = json.loads(DATASET_B_PATH.read_text(encoding="utf-8"))
    if max_b_chains < len(all_chains) and max_b_chains >= 2:
        # Include chain_01..chain_(k-1) PLUS chain_10 (the 10-turn Context Rot chain)
        selected_chains = [*all_chains[: max_b_chains - 1], all_chains[-1]]
    else:
        selected_chains = all_chains[:max_b_chains]

    mem_scratch_root = output_dir / "_isolated_memory"
    multihop_results: dict[str, list[QuestionEvalResult]] = {
        "baseline_rag": [],
        "standard_react": [],
        "proposed_harness": [],
    }
    temporal_results: dict[str, list[ChainTurnEvalResult]] = {
        "baseline_rag": [],
        "standard_react": [],
        "proposed_harness": [],
    }

    # -------------------- Dataset A: Multi-hop QA --------------------
    print(f"\n=== Running Dataset A (Multi-hop QA): {len(dataset_a)} questions x 3 systems ===", flush=True)
    for idx, item in enumerate(dataset_a, start=1):
        qid = item["id"]
        query = item["question"]
        print(f"  [Dataset A {idx}/{len(dataset_a)}] {qid}: {query[:72]}...", flush=True)
        # Dataset A evaluates independent single-session Multi-hop QA (no cross-question leakage)
        _reset_isolated_memory_stores(mem_scratch_root / "dataset_a_harness")

        out_rag = run_baseline_rag(
            query, session_id=f"bench_a_rag_{qid}", top_k=8, use_llm=use_llm
        )
        multihop_results["baseline_rag"].append(
            evaluate_multihop_item(
                item, out_rag, tools.get_chunk_by_id, use_llm_judge=use_llm_judge
            )
        )

        out_react, _ = run_baseline_react(
            query,
            session_id=f"bench_a_react_{qid}",
            top_k=5,
            max_steps=3,
            context_budget_limit=working_context_budget,
            use_llm=use_llm,
        )
        multihop_results["standard_react"].append(
            evaluate_multihop_item(
                item, out_react, tools.get_chunk_by_id, use_llm_judge=use_llm_judge
            )
        )

        out_harness = run_proposed_harness(
            query,
            session_id=f"bench_a_harness_{qid}",
            top_k_per_subquery=5,
            token_budget_limit=working_context_budget,
            use_llm=use_llm,
        )
        multihop_results["proposed_harness"].append(
            evaluate_multihop_item(
                item, out_harness, tools.get_chunk_by_id, use_llm_judge=use_llm_judge
            )
        )
        if pace_seconds > 0:
            time.sleep(pace_seconds)

    # -------------------- Dataset B: Multi-session Temporal Chains --------------------
    total_turns = sum(len(c["turns"]) for c in selected_chains)
    print(
        f"\n=== Running Dataset B (Multi-session Temporal Chains): "
        f"{len(selected_chains)} chains ({total_turns} sequential turns) x 3 systems ===",
        flush=True,
    )
    for chain in selected_chains:
        cid = chain["chain_id"]
        # Isolate long-term memory per independent chain (matching fresh react_history per chain)
        _reset_isolated_memory_stores(mem_scratch_root / f"dataset_b_harness_{cid}")
        react_history: list[dict[str, str]] = []
        print(f"  [Chain {cid}] Topic: {chain['topic']} ({len(chain['turns'])} turns)", flush=True)

        for turn in chain["turns"]:
            t_idx = turn["turn_index"]
            sid = turn["session_id"]
            q = turn["query"]

            # System 1: Stateless single-turn RAG (top_k=5 per turn, symmetric with ReAct/Harness)
            r_rag = run_baseline_rag(q, session_id=f"rag_{sid}", top_k=5, use_llm=use_llm)
            temporal_results["baseline_rag"].append(
                evaluate_temporal_turn(cid, turn, r_rag, tools.get_chunk_by_id)
            )

            # System 2: Standard ReAct under symmetric Working Context budget (FIFO sliding window)
            r_react, react_history = run_baseline_react(
                q,
                session_id=f"react_{cid}",
                prior_messages=react_history,
                top_k=5,
                max_steps=3,
                context_budget_limit=working_context_budget,
                use_llm=use_llm,
            )
            temporal_results["standard_react"].append(
                evaluate_temporal_turn(cid, turn, r_react, tools.get_chunk_by_id)
            )

            # System 3: Proposed Harness under identical Working Context budget + 3-Tier Memory
            r_harness = run_proposed_harness(
                q,
                session_id=f"harness_{cid}",
                top_k_per_subquery=5,
                token_budget_limit=working_context_budget,
                use_llm=use_llm,
            )
            ent_facts = tools.query_temporal_memory(
                entity=turn["target_entity"], active_only=False
            )
            temporal_results["proposed_harness"].append(
                evaluate_temporal_turn(
                    cid,
                    turn,
                    r_harness,
                    tools.get_chunk_by_id,
                    temporal_store_facts=ent_facts,
                )
            )
            print(
                f"    Turn {t_idx:02d} ({turn['role']}): "
                f"RAG={r_rag.telemetry.total_tokens} tok | "
                f"ReAct={r_react.telemetry.total_tokens} tok (WM={r_react.working_memory_tokens}) | "
                f"Harness={r_harness.telemetry.total_tokens} tok (WM={r_harness.working_memory_tokens})",
                flush=True,
            )
            if pace_seconds > 0:
                time.sleep(pace_seconds)

    # -------------------- Auto-Compaction Live Verification --------------------
    print("\n=== Running Auto-Compaction Tight-Budget Verification (budget=1024 tokens) ===", flush=True)
    from src.harness.graph import run_harness_with_telemetry
    from src.schemas.state import HarnessState

    compaction_init = HarnessState(
        session_id="bench_auto_compaction_probe",
        user_query=dataset_a[0]["question"] if dataset_a else "Compare BERT and LLaMA positional encodings",
        scratchpad=("Prior verified research notes on dense vector retrieval and HNSW indexing. " * 52),
    )
    compaction_res, compaction_tel = run_harness_with_telemetry(
        compaction_init,
        token_budget_limit=1024,
        compaction_threshold=0.70,
        top_k_per_subquery=4,
        use_llm=use_llm,
    )
    snaps = compaction_res.get("snapshots", [])
    compaction_probe = {
        "compaction_triggered": len(snaps) > 0,
        "snapshots_count": len(snaps),
        "tokens_before": snaps[0].tokens_before if snaps else 0,
        "tokens_after": snaps[0].tokens_after if snaps else 0,
        "preserved_citations_count": len(snaps[0].preserved_citations) if snaps else 0,
        "final_working_memory_tokens": compaction_res.get("current_token_estimate", 0),
        "trace_id": compaction_tel.trace_id,
    }
    print(
        f"  Compaction triggered={compaction_probe['compaction_triggered']} | "
        f"tokens_before={compaction_probe['tokens_before']} -> tokens_after={compaction_probe['tokens_after']} | "
        f"final_WM={compaction_probe['final_working_memory_tokens']}",
        flush=True,
    )

    flush_traces()

    summaries = aggregate_benchmark_metrics(multihop_results, temporal_results)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "benchmark_summary.csv"
    json_path = output_dir / "benchmark_summary.json"
    charts_dir = output_dir / "charts"

    export_summary_csv(summaries, csv_path)
    chart_paths = generate_benchmark_charts(summaries, temporal_results, charts_dir)

    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": {
            "dataset_a_count": len(dataset_a),
            "dataset_b_chains": len(selected_chains),
            "dataset_b_total_turns": total_turns,
            "working_context_budget": working_context_budget,
            "llm_enabled": use_llm if use_llm is not None else True,
            "reranker_enabled": enable_rerank,
            "langfuse_configured": is_langfuse_configured(),
        },
        "summary": {k: v.model_dump() for k, v in summaries.items()},
        "compaction_verification": compaction_probe,
        "charts": [str(p) for p in chart_paths],
        "dataset_a_details": {
            k: [r.model_dump() for r in v] for k, v in multihop_results.items()
        },
        "dataset_b_details": {
            k: [r.model_dump() for r in v] for k, v in temporal_results.items()
        },
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Clean up temporary memory stores so Qdrant file locks release cleanly on Windows
    if memory_server._store is not None:
        if memory_server._store._qdrant is not None:
            memory_server._store._qdrant.close()
        memory_server._store.close()
        memory_server._store = None
    if memory_server._episodic is not None:
        memory_server._episodic.close()
        memory_server._episodic = None
    if rag_server._retriever is not None:
        rag_server._retriever._qdrant.close()
        rag_server._retriever = None

    _print_summary_table(summaries, csv_path, json_path, chart_paths)
    return payload


def _print_summary_table(
    summaries: dict[str, SystemAggregateMetrics],
    csv_path: Path,
    json_path: Path,
    chart_paths: list[Path],
) -> None:
    print("\n" + "=" * 96)
    print("3-DIMENSIONAL BENCHMARK SUMMARY (GR2)")
    print("=" * 96)
    header = (
        f"{'System':<25} {'Faithful':>9} {'Complete':>9} {'CitPrec':>8} {'CitRec':>7} "
        f"{'TempAcc%':>9} {'TokSave%':>9} {'WM_Save%':>9} {'WM_Tok':>8} {'Tot_Tok':>8}"
    )
    print(header)
    print("-" * 96)
    for sys_name in ("baseline_rag", "standard_react", "proposed_harness"):
        if sys_name not in summaries:
            continue
        s = summaries[sys_name]
        wm = s.avg_working_memory_tokens_multisession or s.avg_working_memory_tokens_multihop
        tot = s.avg_total_tokens_multisession or s.avg_total_tokens_multihop
        print(
            f"{DISPLAY_NAMES.get(sys_name, sys_name):<25} "
            f"{s.faithfulness:>9.3f} {s.answer_completeness:>9.3f} "
            f"{s.citation_precision:>8.3f} {s.citation_recall:>7.3f} "
            f"{s.temporal_conflict_accuracy:>8.1f}% {s.cross_session_token_savings_pct:>8.1f}% "
            f"{s.working_memory_savings_pct:>8.1f}% {wm:>8.0f} {tot:>8.0f}"
        )
    print("=" * 96)
    print(f"CSV saved to  : {csv_path}")
    print(f"JSON saved to : {json_path}")
    print(f"Charts saved  : {', '.join(p.name for p in chart_paths)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 3D GR2 Agent Harness Benchmarks")
    parser.add_argument(
        "--mode",
        choices=("smoke", "full"),
        default="smoke",
        help="'smoke' runs 5 Multi-hop + 2 Temporal Chains; 'full' runs all 50 + 10 chains",
    )
    parser.add_argument("--max-a", type=int, default=None, help="Override Dataset A item count")
    parser.add_argument(
        "--max-b-chains", type=int, default=None, help="Override Dataset B chain count"
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Disable Gemini API calls and run deterministic offline paths",
    )
    parser.add_argument(
        "--no-llm-judge",
        action="store_true",
        help="Disable Gemini LLM-as-a-Judge faithfulness scoring (enabled by default when online)",
    )
    parser.add_argument(
        "--rerank",
        action="store_true",
        help="Enable Cross-Encoder reranking across all 3 systems",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional override for DEFAULT_LLM_MODEL across all 3 systems (e.g. gemini-3.5-flash-lite)",
    )
    parser.add_argument(
        "--pace-seconds",
        type=float,
        default=0.0,
        help="Optional pause (seconds) between queries to respect Free Tier RPM limits",
    )
    parser.add_argument(
        "--context-budget",
        type=int,
        default=12000,
        help="Symmetric Working Context token budget applied equally to Standard ReAct and Proposed Harness",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for CSV, JSON, and PNG chart outputs",
    )
    args = parser.parse_args()

    if args.model:
        os.environ["DEFAULT_LLM_MODEL"] = args.model
        get_settings.cache_clear()

    max_a = args.max_a if args.max_a is not None else (50 if args.mode == "full" else 5)
    max_b = args.max_b_chains if args.max_b_chains is not None else (10 if args.mode == "full" else 2)
    use_llm = False if args.offline else None
    use_judge = (not args.offline) and (not args.no_llm_judge)

    run_benchmark_suite(
        max_a=max_a,
        max_b_chains=max_b,
        working_context_budget=args.context_budget,
        use_llm=use_llm,
        use_llm_judge=use_judge,
        enable_rerank=args.rerank,
        pace_seconds=args.pace_seconds,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
