from typing import Any, Dict, List, Literal, Optional, TypedDict

RouteType = Literal["query", "procurement", "blocked", "out_of_domain"]
ApprovalStatusType = Literal["NONE", "PENDING", "APPROVED", "REJECTED"]


class InventoryGraphState(TypedDict, total=False):
    question: str
    conversation_history: List[Dict[str, Any]]
    provider: str
    route: RouteType
    sql: str
    result: List[Dict[str, Any]]
    answer: str
    error: str
    retry_count: int
    draft_orders: List[Dict[str, Any]]
    approval_status: ApprovalStatusType
    warnings: List[str]


def create_initial_state(
    question: str = "",
    route: RouteType = "query",
    conversation_history: Optional[List[Dict[str, Any]]] = None,
) -> InventoryGraphState:
    return InventoryGraphState(
        question=question,
        route=route,
        conversation_history=conversation_history or [],
        provider="",
        sql="",
        result=[],
        answer="",
        error="",
        retry_count=0,
        draft_orders=[],
        approval_status="NONE",
        warnings=[],
    )
