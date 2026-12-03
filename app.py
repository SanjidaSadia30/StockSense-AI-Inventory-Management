import streamlit as st

from core.database import InventoryDatabase
from graph.workflow import InventoryWorkflowRunner
from ui import (
    render_chat,
    render_dashboard,
    render_data_editor,
    render_database_view,
    render_restock_agent,
    render_sidebar,
)

st.set_page_config(
    page_title="Smart Inventory Management System",
    layout="wide",
)


def _init_session_state() -> None:
    if "db" not in st.session_state:
        st.session_state["db"] = InventoryDatabase()

    if "workflow_runner" not in st.session_state:
        st.session_state["workflow_runner"] = InventoryWorkflowRunner(
            db=st.session_state["db"]
        )

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    if "audit_thread_id" not in st.session_state:
        st.session_state["audit_thread_id"] = ""

    if "draft_orders" not in st.session_state:
        st.session_state["draft_orders"] = []

    if "approval_status" not in st.session_state:
        st.session_state["approval_status"] = "NONE"

    if "audit_warnings" not in st.session_state:
        st.session_state["audit_warnings"] = []

    if "audit_error" not in st.session_state:
        st.session_state["audit_error"] = ""

    if "audit_summary" not in st.session_state:
        st.session_state["audit_summary"] = ""


def main() -> None:
    _init_session_state()
    db: InventoryDatabase = st.session_state["db"]
    runner: InventoryWorkflowRunner = st.session_state["workflow_runner"]

    selected_page = render_sidebar()

    if selected_page == "Dashboard":
        render_dashboard(db)
    elif selected_page == "Show Database":
        render_database_view(db)
    elif selected_page == "Add Data":
        render_data_editor(db)
    elif selected_page == "Chat":
        render_chat(runner)
    elif selected_page == "Restock Agent":
        render_restock_agent(runner)


if __name__ == "__main__":
    main()
