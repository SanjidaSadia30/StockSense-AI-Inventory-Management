import logging
from typing import Any, Dict, Literal, Optional
import uuid
from langchain_core.runnables import Runnable
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from core.database import InventoryDatabase
from graph.nodes import (
    VALID_APPROVAL_DECISIONS,
    build_nodes,
    route_after_procurement,
    route_from_router,
)
from graph.state import InventoryGraphState, create_initial_state

logger = logging.getLogger(__name__)


def generate_thread_id(prefix: str = "inv") -> str:
    return f"{prefix}-{uuid.uuid4().hex}"


def build_inventory_workflow(
    db: Optional[InventoryDatabase] = None,
    llm: Optional[Runnable] = None,
    checkpointer: Optional[MemorySaver] = None,
):
    memory = checkpointer if checkpointer is not None else MemorySaver()
    nodes = build_nodes(db=db, llm=llm)

    graph = StateGraph(InventoryGraphState)
    graph.add_node("router_node", nodes["router_node"])
    graph.add_node("query_node", nodes["query_node"])
    graph.add_node("procurement_node", nodes["procurement_node"])
    graph.add_node("human_approval_node", nodes["human_approval_node"])

    graph.add_edge(START, "router_node")
    graph.add_conditional_edges(
        "router_node",
        route_from_router,
        {
            "query_node": "query_node",
            "procurement_node": "procurement_node",
            "end": END,
        },
    )
    graph.add_edge("query_node", END)
    graph.add_conditional_edges(
        "procurement_node",
        route_after_procurement,
        {
            "human_approval_node": "human_approval_node",
            "end": END,
        },
    )
    graph.add_edge("human_approval_node", END)

    return graph.compile(checkpointer=memory)


def _format_workflow_output(
    app: Any,
    config: Dict[str, Any],
    raw_result: Dict[str, Any],
    thread_id: str,
) -> Dict[str, Any]:
    snapshot = app.get_state(config)
    state_values: Dict[str, Any] = (
        dict(snapshot.values) if snapshot and snapshot.values else dict(raw_result)
    )
    is_interrupted = bool(snapshot and snapshot.next) or ("__interrupt__" in raw_result)

    interrupt_payload: Optional[Dict[str, Any]] = None
    if "__interrupt__" in raw_result and raw_result["__interrupt__"]:
        first_interrupt = raw_result["__interrupt__"][0]
        value = getattr(first_interrupt, "value", first_interrupt)
        if isinstance(value, dict):
            interrupt_payload = value

    state_values["thread_id"] = thread_id
    state_values["interrupted"] = is_interrupted
    state_values["interrupt_payload"] = interrupt_payload
    return state_values


class InventoryWorkflowRunner:
    def __init__(
        self,
        db: Optional[InventoryDatabase] = None,
        llm: Optional[Runnable] = None,
    ) -> None:
        self.db = db if db is not None else InventoryDatabase()
        self.llm = llm
        self.checkpointer = MemorySaver()
        self.app = build_inventory_workflow(
            db=self.db,
            llm=self.llm,
            checkpointer=self.checkpointer,
        )

    def run_query(
        self,
        question: str,
        thread_id: Optional[str] = None,
        conversation_history: Optional[list[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        active_thread_id = (thread_id or "").strip() or generate_thread_id("query")
        config = {"configurable": {"thread_id": active_thread_id}}
        initial_state = create_initial_state(
            question=question, route="query",
            conversation_history=conversation_history or [],
        )

        raw_result = self.app.invoke(initial_state, config=config)
        return _format_workflow_output(self.app, config, raw_result, active_thread_id)

    def run_procurement_audit(
        self,
        thread_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        active_thread_id = (thread_id or "").strip() or generate_thread_id("audit")
        config = {"configurable": {"thread_id": active_thread_id}}
        initial_state = create_initial_state(
            question="Run restock audit for low-stock products",
            route="procurement",
        )

        raw_result = self.app.invoke(initial_state, config=config)
        return _format_workflow_output(self.app, config, raw_result, active_thread_id)

    def resume_approval(
        self,
        thread_id: str,
        decision: Literal["APPROVED", "REJECTED"],
    ) -> Dict[str, Any]:
        clean_thread_id = (thread_id or "").strip()
        if not clean_thread_id:
            raise ValueError(
                "A valid thread_id is required to resume workflow approval."
            )

        if not isinstance(decision, str):
            raise ValueError("Decision must be 'APPROVED' or 'REJECTED'.")

        normalized_decision = decision.strip().upper()
        if normalized_decision not in VALID_APPROVAL_DECISIONS:
            raise ValueError(
                f"Invalid approval decision '{decision}'. Must be 'APPROVED' or 'REJECTED'."
            )

        config = {"configurable": {"thread_id": clean_thread_id}}
        snapshot = self.app.get_state(config)
        if not snapshot or not snapshot.next:
            raise RuntimeError(
                f"No interrupted approval workflow found for thread_id='{clean_thread_id}'."
            )

        raw_result = self.app.invoke(
            Command(resume=normalized_decision),
            config=config,
        )
        return _format_workflow_output(self.app, config, raw_result, clean_thread_id)

    def get_thread_state(self, thread_id: str) -> Dict[str, Any]:
        clean_thread_id = (thread_id or "").strip()
        if not clean_thread_id:
            return {}
        config = {"configurable": {"thread_id": clean_thread_id}}
        snapshot = self.app.get_state(config)
        if not snapshot or not snapshot.values:
            return {}
        state_values = dict(snapshot.values)
        state_values["thread_id"] = clean_thread_id
        state_values["interrupted"] = bool(snapshot.next)
        return state_values
