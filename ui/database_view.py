import pandas as pd
import streamlit as st

from core.database import InventoryDatabase


def render_database_view(db: InventoryDatabase) -> None:
    # Database Viewer Styling
    st.markdown(
        """
        <style>
        [data-testid="stMainBlockContainer"] {
            padding-top: 1.5rem;
        }

        [data-testid="stHeading"] h1 {
            font-size: 28px !important;
            font-weight: 650 !important;
            margin-bottom: 12px !important;
            line-height: 1.3 !important;
        }

        [data-testid="stHeading"] h2 {
            font-size: 21px !important;
            font-weight: 600 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <h2 style="
            font-size: 28px;
            font-weight: 650;
            margin: 0 0 16px 0;
            line-height: 1.3;
        ">
            Database Viewer
        </h2>
        """,
        unsafe_allow_html=True,
    )

    products_df, suppliers_df, sales_df = db.get_dataframes()

    tab_products, tab_suppliers, tab_sales = st.tabs(["Products", "Suppliers", "Sales"])

    # Products Table
    with tab_products:
        st.subheader(f"Products ({len(products_df)} records)")

        st.dataframe(
            products_df,
            width="stretch",
            hide_index=True,
            height=430,
        )

    # Suppliers Table
    with tab_suppliers:
        st.subheader(f"Suppliers ({len(suppliers_df)} records)")

        st.dataframe(
            suppliers_df,
            width="stretch",
            hide_index=True,
            height=430,
        )

    # Sales Table
    with tab_sales:
        st.subheader(f"Sales ({len(sales_df)} records)")

        display_sales = sales_df.copy()

        if "sale_date" in display_sales.columns:
            display_sales["sale_date"] = pd.to_datetime(
                display_sales["sale_date"]
            ).dt.strftime("%Y-%m-%d")

        st.dataframe(
            display_sales,
            width="stretch",
            hide_index=True,
            height=430,
        )
