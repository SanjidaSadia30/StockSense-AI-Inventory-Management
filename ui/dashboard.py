import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core.database import InventoryDatabase


def render_dashboard(db: InventoryDatabase) -> None:
    # Dashboard Styling
    st.markdown(
        """
        <style>
        [data-testid="stMainBlockContainer"] {
            padding-top: 3.5rem !important;
            padding-bottom: 1.5rem;
            max-width: 100%;
        }

        [data-testid="stHeading"] h1 {
            display: block !important;
            visibility: visible !important;
            opacity: 1 !important;
            width: 100%;
            text-align: center !important;
            font-size: 26px !important;
            font-weight: 700 !important;
            color: #F8FAFC !important;
            line-height: 1.5 !important;
            margin: 0 0 18px 0 !important;
            padding: 0 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # Dashboard Heading
    st.title("Inventory Management Dashboard")

    products_df, suppliers_df, sales_df = db.get_dataframes()

    # KPI Calculations
    total_products = int(len(products_df))

    low_stock_count = (
        int((products_df["stock"] < products_df["min_threshold"]).sum())
        if not products_df.empty
        else 0
    )

    total_units = int(products_df["stock"].sum()) if not products_df.empty else 0

    total_revenue = float(sales_df["revenue"].sum()) if not sales_df.empty else 0.0

    # Compact KPI Cards
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)

    kpi_data = [
        (kpi1, "Total Products", f"{total_products:,}"),
        (kpi2, "Low Stock Items", f"{low_stock_count:,}"),
        (kpi3, "Total Stock Units", f"{total_units:,}"),
        (kpi4, "Total Sales Revenue", f"{total_revenue:,.2f}"),
    ]

    for column, label, value in kpi_data:
        with column:
            st.markdown(
                f"""
                <div style="
                    border: 1px solid rgba(128,128,128,0.3);
                    border-radius: 7px;
                    padding: 7px 10px;
                    min-height: 42px;
                    display: flex;
                    align-items: center;
                    justify-content: space-between;
                    gap: 5px;
                    white-space: nowrap;
                ">
                    <span style="font-size:12px;font-weight:500;">
                        {label}
                    </span>
                    <span style="font-size:16px;font-weight:700;">
                        {value}
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.divider()

    # First Row: Chart 1 and Chart 2
    col_left, col_right = st.columns(2)

    # Chart 1: Stock Distribution by Category
    with col_left:
        st.markdown(
            "<h4 style='font-size:17px; margin:0 0 4px 0;'>Stock Distribution by Category</h4>",
            unsafe_allow_html=True,
        )

        if products_df.empty:
            st.info("No product records available.")
        else:
            cat_df = (
                products_df.groupby("category", as_index=False)["stock"]
                .sum()
                .sort_values("stock", ascending=False)
            )

            fig_cat = px.pie(
                cat_df,
                names="category",
                values="stock",
                hole=0.35,
            )

            fig_cat.update_layout(
                height=210,
                margin=dict(t=0, b=0, l=0, r=0),
                font=dict(size=10),
                legend=dict(font=dict(size=10)),
            )

            st.plotly_chart(
                fig_cat,
                width="stretch",
                config={"displayModeBar": False},
            )

    # Chart 2: Products per Supplier
    with col_right:
        st.markdown(
            "<h4 style='font-size:17px; margin:0 0 4px 0;'>Products per Supplier</h4>",
            unsafe_allow_html=True,
        )

        if products_df.empty:
            st.info("No product records available.")
        else:
            merged_sup = products_df.merge(
                suppliers_df[["id", "name"]],
                left_on="supplier_id",
                right_on="id",
                how="left",
            )

            merged_sup["supplier_label"] = merged_sup["name_y"].fillna(
                "Unknown Supplier"
            )

            sup_counts = (
                merged_sup.groupby("supplier_label", as_index=False)["id_x"]
                .count()
                .rename(
                    columns={
                        "id_x": "product_count",
                        "supplier_label": "Supplier",
                    }
                )
                .sort_values("product_count", ascending=False)
            )

            fig_sup = px.bar(
                sup_counts,
                x="Supplier",
                y="product_count",
                labels={"product_count": "Number of Products"},
                text_auto=True,
            )

            fig_sup.update_layout(
                height=210,
                margin=dict(t=0, b=0, l=0, r=0),
                font=dict(size=10),
                xaxis=dict(tickfont=dict(size=8)),
                yaxis=dict(tickfont=dict(size=9)),
            )

            st.plotly_chart(
                fig_sup,
                width="stretch",
                config={"displayModeBar": False},
            )

    # Second Row: Chart 3 and Chart 4
    st.divider()

    col_bottom_left, col_bottom_right = st.columns(2)

    # Chart 3: Sales Revenue Trend
    with col_bottom_left:
        st.markdown(
            "<h4 style='font-size:17px; margin:0 0 4px 0;'>Sales Revenue Trend</h4>",
            unsafe_allow_html=True,
        )

        if sales_df.empty:
            st.info("No sales records available.")
        else:
            trend_source = sales_df.copy()
            trend_source["sale_date"] = pd.to_datetime(trend_source["sale_date"])

            daily_sales = (
                trend_source.groupby("sale_date", as_index=False)["revenue"]
                .sum()
                .sort_values("sale_date")
            )

            fig_sales = px.line(
                daily_sales,
                x="sale_date",
                y="revenue",
                markers=True,
                labels={
                    "sale_date": "Sale Date",
                    "revenue": "Revenue",
                },
            )

            fig_sales.update_layout(
                height=250,
                margin=dict(t=5, b=5, l=5, r=5),
                font=dict(size=11),
            )

            st.plotly_chart(
                fig_sales,
                width="stretch",
                config={"displayModeBar": False},
            )

    # Chart 4: Current Stock vs Minimum Threshold
    with col_bottom_right:
        st.markdown(
            "<h4 style='font-size:17px; margin:0 0 4px 0;'>Current Stock vs Minimum Threshold</h4>",
            unsafe_allow_html=True,
        )

        if products_df.empty:
            st.info("No product records available.")
        else:
            sorted_prod = products_df.sort_values(
                "stock",
                ascending=True,
            )

            fig_thresh = go.Figure(
                data=[
                    go.Bar(
                        name="Current Stock",
                        x=sorted_prod["name"],
                        y=sorted_prod["stock"],
                    ),
                    go.Bar(
                        name="Min Threshold",
                        x=sorted_prod["name"],
                        y=sorted_prod["min_threshold"],
                    ),
                ]
            )

            fig_thresh.update_layout(
                barmode="group",
                xaxis_title="Product",
                yaxis_title="Units",
                height=250,
                margin=dict(t=5, b=5, l=5, r=5),
                font=dict(size=11),
                xaxis=dict(tickfont=dict(size=9)),
                yaxis=dict(tickfont=dict(size=9)),
            )

            st.plotly_chart(
                fig_thresh,
                width="stretch",
                config={"displayModeBar": False},
            )
