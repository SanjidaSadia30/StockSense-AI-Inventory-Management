from decimal import Decimal
import json
import pandas as pd
from langchain_core.runnables import RunnableLambda

from core.database import InventoryDatabase
from graph.workflow import InventoryWorkflowRunner, generate_thread_id


def _build_mock_procurement_llm() -> RunnableLambda:
    def _respond(prompt_value: object) -> str:
        return json.dumps(
            {
                "email_subject": "Purchase Order Request: Milk (ID: 1) - Qty 16",
                "email_body": (
                    "Dear Dairy Farm,\n\n"
                    "We would like to place a purchase order for the following item:\n"
                    "- Product ID: 1\n"
                    "- Product Name: Milk\n"
                    "- Order Quantity: 16 units\n"
                    "- Unit Price: 25.50\n"
                    "- Estimated Total Cost: 408.00\n"
                    "- Expected Lead Time: 2 days\n\n"
                    "Please confirm order availability and share the expected delivery schedule."
                ),
            }
        )

    return RunnableLambda(_respond)


def _procurement_db() -> InventoryDatabase:
    products_df = pd.DataFrame(
        [
            {
                "id": 1,
                "name": "Milk",
                "category": "Dairy",
                "stock": 4,
                "min_threshold": 10,
                "price": 25.50,
                "supplier_id": 101,
            },
            {
                "id": 2,
                "name": "Bread",
                "category": "Bakery",
                "stock": 20,
                "min_threshold": 10,
                "price": 15.00,
                "supplier_id": 101,
            },
            {
                "id": 3,
                "name": "Unlinked Item",
                "category": "Misc",
                "stock": 1,
                "min_threshold": 5,
                "price": 10.00,
                "supplier_id": 999,
            },
        ]
    )
    suppliers_df = pd.DataFrame(
        [
            {
                "id": 101,
                "name": "Dairy Farm",
                "email": "orders@dairyfarm.com",
                "lead_time_days": 2,
            },
        ]
    )
    sales_df = pd.DataFrame(
        [
            {
                "id": 1,
                "product_id": 1,
                "quantity": 2,
                "sale_date": pd.Timestamp("2026-01-10"),
                "revenue": 51.0,
            },
        ]
    )
    return InventoryDatabase(products_df, suppliers_df, sales_df)


def test_procurement_interrupt_and_manager_approval_flow():
    runner = InventoryWorkflowRunner(
        db=_procurement_db(), llm=_build_mock_procurement_llm()
    )

    # 1. First audit -> interrupts at human_approval_node with 1 valid draft order
    thread_approve = generate_thread_id("audit")
    audit_state = runner.run_procurement_audit(thread_id=thread_approve)

    assert audit_state["interrupted"] is True
    assert audit_state["approval_status"] == "PENDING"
    assert len(audit_state["draft_orders"]) == 1
    assert (
        len(audit_state["warnings"]) == 1
    )  # Skipped Unlinked Item due to missing supplier

    draft = audit_state["draft_orders"][0]
    assert draft["product_name"] == "Milk"
    assert draft["order_quantity"] == 16  # (10 * 2) - 4 = 16
    assert draft["unit_price"] == Decimal("25.50")
    assert draft["estimated_cost"] == Decimal("408.00")

    # Resume first audit with APPROVED
    approved_state = runner.resume_approval(
        thread_id=thread_approve, decision="APPROVED"
    )
    assert approved_state["interrupted"] is False
    assert approved_state["approval_status"] == "APPROVED"
    assert approved_state["draft_orders"][0]["status"] == "APPROVED"

    # 2. Second audit -> verify interrupt and PENDING state before REJECTED resume
    thread_reject = generate_thread_id("audit")
    reject_audit_state = runner.run_procurement_audit(thread_id=thread_reject)
    assert reject_audit_state["interrupted"] is True
    assert reject_audit_state["approval_status"] == "PENDING"
    assert len(reject_audit_state["draft_orders"]) == 1

    rejected_state = runner.resume_approval(
        thread_id=thread_reject, decision="REJECTED"
    )
    assert rejected_state["interrupted"] is False
    assert rejected_state["approval_status"] == "REJECTED"
    assert rejected_state["draft_orders"][0]["status"] == "REJECTED"


def test_procurement_no_interrupt_when_no_low_stock():
    healthy_products = pd.DataFrame(
        [
            {
                "id": 1,
                "name": "Milk",
                "category": "Dairy",
                "stock": 25,
                "min_threshold": 10,
                "price": 25.50,
                "supplier_id": 101,
            }
        ]
    )
    suppliers_df = pd.DataFrame(
        [
            {
                "id": 101,
                "name": "Dairy Farm",
                "email": "orders@dairyfarm.com",
                "lead_time_days": 2,
            }
        ]
    )
    sales_df = pd.DataFrame(
        [
            {
                "id": 1,
                "product_id": 1,
                "quantity": 1,
                "sale_date": pd.Timestamp("2026-01-10"),
                "revenue": 25.50,
            }
        ]
    )
    db = InventoryDatabase(healthy_products, suppliers_df, sales_df)
    runner = InventoryWorkflowRunner(db=db, llm=_build_mock_procurement_llm())

    thread_id = generate_thread_id("audit")
    audit_state = runner.run_procurement_audit(thread_id=thread_id)

    assert audit_state["interrupted"] is False
    assert audit_state["draft_orders"] == []
    assert audit_state["approval_status"] == "NONE"
