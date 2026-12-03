import streamlit as st

from graph.workflow import InventoryWorkflowRunner


def _handle_chat_question(
    runner: InventoryWorkflowRunner,
    question: str,
) -> None:
    clean_q = question.strip()
    if not clean_q:
        return

    # Pass only the previous three completed turns as conversational context.
    previous_history = st.session_state["chat_history"][-3:]

    with st.spinner("Analyzing inventory data..."):
        try:
            result = runner.run_query(
                clean_q,
                conversation_history=previous_history,
            )

            st.session_state["chat_history"].append(
                {
                    "question": clean_q,
                    "answer": result.get("answer", ""),
                    "sql": result.get("sql", ""),
                    "error": result.get("error", ""),
                    "retry_count": result.get("retry_count", 0),
                    "provider": result.get("provider", ""),
                }
            )

        except Exception as exc:
            st.session_state["chat_history"].append(
                {
                    "question": clean_q,
                    "answer": "Unable to process the query due to an unexpected error.",
                    "sql": "",
                    "error": str(exc),
                    "retry_count": 0,
                    "provider": "",
                }
            )


def render_chat(runner: InventoryWorkflowRunner) -> None:
    st.session_state.setdefault("chat_history", [])

    st.title("Inventory Query Assistant")

    st.caption(
        "Ask questions about products, stock levels, suppliers, or sales in English or Bangla."
    )

    st.subheader("Quick Questions")

    q_col1, q_col2, q_col3 = st.columns(3)

    selected_quick_question = ""

    if q_col1.button(
        "Low stock products",
        width="stretch",
    ):
        selected_quick_question = "Low stock products"

    if q_col2.button(
        "Total revenue",
        width="stretch",
    ):
        selected_quick_question = "Total revenue"

    if q_col3.button(
        "Top selling product",
        width="stretch",
    ):
        selected_quick_question = "Top selling product"

    if selected_quick_question:
        _handle_chat_question(
            runner,
            selected_quick_question,
        )

    user_prompt = st.chat_input("Ask an inventory question...")

    if user_prompt:
        _handle_chat_question(
            runner,
            user_prompt,
        )

    if st.session_state["chat_history"]:
        col_title, col_clear = st.columns([5, 1])

        col_title.subheader("Conversation History")

        if col_clear.button(
            "Clear History",
            width="stretch",
        ):
            st.session_state["chat_history"] = []
            st.rerun()

        for entry in st.session_state["chat_history"]:
            with st.chat_message("user"):
                st.write(entry["question"])

            with st.chat_message("assistant"):
                if entry.get("answer"):
                    st.write(entry["answer"])

                if entry.get("provider"):
                    st.caption(f"Answered by: {entry['provider']}")

                if entry.get("error"):
                    st.error(f"Error: {entry['error']}")

                if entry.get("sql"):
                    with st.expander("View Executed SQL"):
                        st.code(
                            entry["sql"],
                            language="sql",
                        )
