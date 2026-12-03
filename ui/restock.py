from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from graph.workflow import InventoryWorkflowRunner, generate_thread_id


def _section_heading(title: str) -> None:
    st.markdown(
        f"""
        <h4 style="
            color: #FACC15;
            font-size: 19px;
            font-weight: 650;
            margin: 5px 0 7px 0;
            padding: 0;
            line-height: 1.4;
        ">
            {title}
        </h4>
        """,
        unsafe_allow_html=True,
    )


def render_restock_agent(runner: InventoryWorkflowRunner) -> None:
    st.markdown(
        """
        <style>
        [data-testid="stVerticalBlock"] {
            gap: 0.35rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <h2 style="
            text-align: center;
            font-size: 24px;
            font-weight: 650;
            margin: 0 0 8px 0;
            padding: 0;
            line-height: 1.3;
        ">
            Restock Procurement Agent
        </h2>
        """,
        unsafe_allow_html=True,
    )

    st.caption(
        "Scan inventory for products below minimum threshold and draft supplier purchase orders for manager approval."
    )

    if st.button("Run Audit", type="primary"):
        new_thread_id = generate_thread_id("audit")
        st.session_state["audit_thread_id"] = new_thread_id

        with st.spinner("Running low-stock audit and preparing draft orders..."):
            try:
                audit_state = runner.run_procurement_audit(thread_id=new_thread_id)
                st.session_state["draft_orders"] = audit_state.get("draft_orders", [])
                st.session_state["approval_status"] = audit_state.get(
                    "approval_status", "NONE"
                )
                st.session_state["audit_warnings"] = audit_state.get("warnings", [])
                st.session_state["audit_error"] = audit_state.get("error", "")
                st.session_state["audit_summary"] = audit_state.get("answer", "")

            except Exception as exc:
                st.session_state["draft_orders"] = []
                st.session_state["approval_status"] = "NONE"
                st.session_state["audit_warnings"] = []
                st.session_state["audit_error"] = f"Restock audit failed: {exc}"
                st.session_state["audit_summary"] = ""

    approval_status: str = st.session_state["approval_status"]
    draft_orders: List[Dict[str, Any]] = st.session_state["draft_orders"]
    warnings: List[str] = st.session_state["audit_warnings"]
    audit_error: str = st.session_state["audit_error"]
    audit_summary: str = st.session_state["audit_summary"]

    if audit_error:
        st.error(audit_error)

    if warnings:
        with st.expander(f"Audit Warnings ({len(warnings)})", expanded=True):
            for warn in warnings:
                st.warning(warn)

    if audit_summary:
        if approval_status == "APPROVED":
            st.success(audit_summary)
        elif approval_status == "REJECTED":
            st.error(audit_summary)
        elif approval_status == "PENDING":
            st.warning(audit_summary)
        else:
            st.info(audit_summary)

    if draft_orders:
        _section_heading(f"Draft Purchase Orders (Status: {approval_status})")

        summary_rows = [
            {
                "Product ID": item["product_id"],
                "Product Name": item["product_name"],
                "Current Stock": item["current_stock"],
                "Min Threshold": item["min_threshold"],
                "Order Quantity": item["order_quantity"],
                "Unit Price": str(item["unit_price"]),
                "Estimated Cost": str(item["estimated_cost"]),
                "Supplier": item["supplier_name"],
                "Supplier Email": item["supplier_email"],
                "Lead Time (days)": item["lead_time_days"],
                "Status": item["status"],
            }
            for item in draft_orders
        ]

        st.dataframe(
            pd.DataFrame(summary_rows),
            width="stretch",
            hide_index=True,
            height=120,
        )

        _section_heading("Supplier Purchase Order Email Drafts")

        with st.container(height=130, border=False):
            for idx, order in enumerate(draft_orders, start=1):
                header = (
                    f"Order {idx}: {order['product_name']} "
                    f"(Qty: {order['order_quantity']}) - Supplier: {order['supplier_name']} "
                    f"[{order['status']}]"
                )

                with st.expander(header, expanded=False):
                    st.text(f"To: {order['supplier_email']}")
                    st.text(f"Subject: {order['email_subject']}")

                    st.text_area(
                        "Email Body",
                        value=order["email_body"],
                        height=200,
                        disabled=True,
                        key=f"email_body_{st.session_state['audit_thread_id']}_{idx}",
                    )

        if approval_status == "PENDING" and st.session_state["audit_thread_id"]:
            _section_heading("Manager Approval Gate")

            st.caption(
                "Review all draft purchase orders above before making a decision."
            )

            # Center the approval buttons and reduce their overall width.
            left_space, approve_col, reject_col, right_space = st.columns(
                [1, 2, 2, 1],
                gap="small",
            )

            with approve_col:
                if st.button(
                    "Approve",
                    type="primary",
                    width="stretch",
                ):
                    try:
                        resumed = runner.resume_approval(
                            thread_id=st.session_state["audit_thread_id"],
                            decision="APPROVED",
                        )

                        st.session_state["draft_orders"] = resumed.get(
                            "draft_orders", []
                        )
                        st.session_state["approval_status"] = resumed.get(
                            "approval_status", "APPROVED"
                        )
                        st.session_state["audit_summary"] = resumed.get("answer", "")

                        st.rerun()

                    except Exception as exc:
                        st.error(f"Failed to approve orders: {exc}")

            with reject_col:
                if st.button(
                    "Reject",
                    width="stretch",
                ):
                    try:
                        resumed = runner.resume_approval(
                            thread_id=st.session_state["audit_thread_id"],
                            decision="REJECTED",
                        )

                        st.session_state["draft_orders"] = resumed.get(
                            "draft_orders", []
                        )
                        st.session_state["approval_status"] = resumed.get(
                            "approval_status", "REJECTED"
                        )
                        st.session_state["audit_summary"] = resumed.get("answer", "")

                        st.rerun()

                    except Exception as exc:
                        st.error(f"Failed to reject orders: {exc}")
