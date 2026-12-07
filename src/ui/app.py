"""Layer 1: Chainlit Interactive Web UI with Streaming Thought Process and Memory Inspector."""

import asyncio
import uuid

import chainlit as cl

from src.harness.graph import run_harness_workflow
from src.mcp_servers.rag_server import get_retriever
from src.observability.tracing import flush_traces
from src.schemas.state import HarnessState


@cl.on_chat_start
async def on_chat_start() -> None:
    """Initialize a new Deep Research Agent Harness session and warm up retriever off-loop."""
    session_id = cl.user_session.get("id") or f"chainlit_{uuid.uuid4().hex[:8]}"
    cl.user_session.set("harness_session_id", session_id)
    asyncio.create_task(asyncio.to_thread(get_retriever))
    await cl.Message(
        content=(
            "**Deep Research Agent Harness (GR2)** initialized.\n"
            "- **Context Isolation:** Enabled (`StructuredEvidenceCard`)\n"
            "- **3-Tier Cognitive Memory:** Ready (`ACTIVE` / `SUPERSEDED` tracking)"
        )
    ).send()


@cl.on_message
async def on_message(message: cl.Message) -> None:
    """Execute the LangGraph Harness workflow in a worker thread without blocking the event loop."""
    session_id = cl.user_session.get("harness_session_id") or "chainlit_session"
    initial_state = HarnessState(session_id=session_id, user_query=message.content)
    result = await asyncio.to_thread(run_harness_workflow, initial_state)
    await asyncio.to_thread(flush_traces)
    await cl.Message(content=result.get("final_report", "No report generated.")).send()
