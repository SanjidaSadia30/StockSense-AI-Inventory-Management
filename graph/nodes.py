import logging
from typing import Any, Callable, Dict, List, Literal, Optional
from langchain_core.runnables import Runnable
from langgraph.types import interrupt

from agents.procurement_agent import ProcurementAgent
from agents.prompts import OUT_OF_DOMAIN_RESPONSE, PROMPT_INJECTION_RESPONSE
from agents.query_agent import QueryAgent, is_prompt_injection
from core.database import InventoryDatabase
from graph.state import ApprovalStatusType, InventoryGraphState, RouteType

logger = logging.getLogger(__name__)

VALID_APPROVAL_DECISIONS = ("APPROVED", "REJECTED")


def _extract_approval_decision(resume_payload: Any) -> Literal["APPROVED", "REJECTED"]:
    raw_value: Any = resume_payload
    if isinstance(resume_payload, dict):
        raw_value = (
            resume_payload.get("approval_status")
            or resume_payload.get("decision")
            or resume_payload.get("status")
        )

    if not isinstance(raw_value, str):
        raise ValueError(
            "Invalid approval decision type. Expected 'APPROVED' or 'REJECTED'."
        )

    normalized = raw_value.strip().upper()
    if normalized not in VALID_APPROVAL_DECISIONS:
        raise ValueError(
            f"Invalid approval decision '{raw_value}'. Must be 'APPROVED' or 'REJECTED'."
        )

    return normalized  # type: ignore[return-value]


def build_nodes(
    db: Optional[InventoryDatabase] = None,
    llm: Optional[Runnable] = None,
) -> Dict[str, Callable[[InventoryGraphState], Dict[str, Any]]]:
    shared_db = db if db is not None else InventoryDatabase()
    query_agent = QueryAgent(db=shared_db, llm=llm)
    procurement_agent = ProcurementAgent(db=shared_db, llm=llm)

    def router_node(state: InventoryGraphState) -> Dict[str, Any]:
        requested_route = state.get("route")
        if requested_route == "procurement":
            return {
                "route": "procurement",
                "error": "",
            }

        question = (state.get("question") or "").strip()
        if not question:
            return {
                "question": "",
                "route": "out_of_domain",
                "sql": "",
                "result": [],
                "answer": OUT_OF_DOMAIN_RESPONSE,
                "error": "Empty question.",
                "retry_count": 0,
            }

        if is_prompt_injection(question):
            return {
                "question": question,
                "route": "blocked",
                "sql": "",
                "result": [],
                "answer": PROMPT_INJECTION_RESPONSE,
                "error": "Prompt injection detected.",
                "retry_count": 0,
            }

        return {
            "question": question,
            "route": "query",
            "error": "",
        }

    def query_node(state: InventoryGraphState) -> Dict[str, Any]:
        question = (state.get("question") or "").strip()
        try:
            response = query_agent.run(question, conversation_history=state.get("conversation_history", []))
        except Exception as exc:
            logger.exception("Unexpected error in query_node.")
            return {
                "sql": "",
                "result": [],
                "answer": "Unable to complete the inventory query right now. Please try again later.",
                "error": f"Query node error: {exc}",
                "retry_count": 0,
            }

        error_msg = response.get("error", "")
        resolved_route: RouteType = "query"
        if error_msg == "Out of domain.":
            resolved_route = "out_of_domain"
        elif error_msg == "Prompt injection detected.":
            resolved_route = "blocked"

        return {
            "question": response.get("question", question),
            "route": resolved_route,
            "sql": response.get("sql", ""),
            "result": response.get("result", []),
            "answer": response.get("answer", ""),
            "error": error_msg,
            "retry_count": response.get("retry_count", 0),
            "provider": response.get("provider", ""),
        }

    def procurement_node(state: InventoryGraphState) -> Dict[str, Any]:
        try:
            audit_result = procurement_agent.run_audit()
        except Exception as exc:
            logger.exception("Unexpected error in procurement_node.")
            return {
                "draft_orders": [],
                "approval_status": "NONE",
                "warnings": [],
                "error": f"Procurement audit failed: {exc}",
                "answer": "Unable to run restock audit right now.",
            }

        draft_orders: List[Dict[str, Any]] = audit_result.get("draft_orders", [])
        warnings: List[str] = audit_result.get("warnings", [])
        error_msg: str = audit_result.get("error", "")
        approval_status: ApprovalStatusType = "PENDING" if draft_orders else "NONE"

        if draft_orders:
            summary = f"Found {len(draft_orders)} low-stock item(s) requiring restock approval."
        elif error_msg:
            summary = "Restock audit encountered an error."
        else:
            summary = "All inventory items are above minimum threshold. No restock orders needed."

        return {
            "draft_orders": draft_orders,
            "approval_status": approval_status,
            "warnings": warnings,
            "error": error_msg,
            "answer": summary,
        }

    def human_approval_node(state: InventoryGraphState) -> Dict[str, Any]:
        draft_orders: List[Dict[str, Any]] = state.get("draft_orders") or []
        if not draft_orders:
            return {
                "approval_status": "NONE",
                "answer": "No draft orders available for approval.",
            }

        human_response = interrupt(
            {
                "message": "Manager approval required for draft purchase orders.",
                "draft_orders": draft_orders,
                "allowed_decisions": list(VALID_APPROVAL_DECISIONS),
            }
        )

        decision = _extract_approval_decision(human_response)

        updated_orders: List[Dict[str, Any]] = []
        for order in draft_orders:
            order_copy = dict(order)
            order_copy["status"] = decision
            updated_orders.append(order_copy)

        if decision == "APPROVED":
            final_answer = f"Manager APPROVED {len(updated_orders)} purchase order(s)."
        else:
            final_answer = f"Manager REJECTED {len(updated_orders)} purchase order(s)."

        return {
            "draft_orders": updated_orders,
            "approval_status": decision,
            "answer": final_answer,
            "error": "",
        }

    return {
        "router_node": router_node,
        "query_node": query_node,
        "procurement_node": procurement_node,
        "human_approval_node": human_approval_node,
    }


def route_from_router(
    state: InventoryGraphState,
) -> Literal["query_node", "procurement_node", "end"]:
    route = state.get("route", "query")
    if route == "procurement":
        return "procurement_node"
    if route in ("blocked", "out_of_domain"):
        return "end"
    return "query_node"


def route_after_procurement(
    state: InventoryGraphState,
) -> Literal["human_approval_node", "end"]:
    draft_orders = state.get("draft_orders") or []
    if len(draft_orders) > 0:
        return "human_approval_node"
    return "end"
