import streamlit as st

NAVIGATION_PAGES = [
    "Dashboard",
    "Show Database",
    "Add Data",
    "Chat",
    "Restock Agent",
]


def render_sidebar() -> str:
    st.sidebar.markdown(
        """
        <style>
        [data-testid="stSidebar"] .block-container {
            min-height: 100vh;
            display: flex;
            flex-direction: column;
            justify-content: center;
        }

        [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] {
            gap: 0.65rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.markdown(
        """
        <div style="margin-bottom: 12px;">
            <h3>Inventory Command Center</h3>
        </div>
        """,
        unsafe_allow_html=True,
    )

    selected_page = st.sidebar.radio(
        "Navigation",
        options=NAVIGATION_PAGES,
        index=0,
        label_visibility="collapsed",
    )

    return selected_page
