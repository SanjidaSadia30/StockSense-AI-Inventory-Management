from datetime import date

import pandas as pd
import streamlit as st

from core.data_loader import save_table_df, validate_record
from core.database import InventoryDatabase


def render_data_editor(db: InventoryDatabase) -> None:
    # Page Styling
    st.markdown(
        """
        <style>
        [data-testid="stMainBlockContainer"] {
            padding-top: 1rem !important;
            padding-bottom: 0.5rem !important;
            max-width: 100%;
        }

        [data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"] {
            gap: 0.35rem;
        }

        /* Main Heading */
        [data-testid="stMainBlockContainer"] [data-testid="stHeading"] h1 {
            display: block !important;
            visibility: visible !important;
            opacity: 1 !important;
            font-size: 25px !important;
            font-weight: 700 !important;
            line-height: 1.3 !important;
            margin: 0 0 10px 0 !important;
            padding: 0 !important;
        }

        /* Section Headings */
        [data-testid="stMainBlockContainer"] [data-testid="stHeading"] h2,
        [data-testid="stMainBlockContainer"] [data-testid="stHeading"] h3 {
            font-size: 17px !important;
            font-weight: 600 !important;
            line-height: 1.25 !important;
            margin-top: 5px !important;
            margin-bottom: 5px !important;
        }

        /* Compact Form */
        [data-testid="stForm"] {
            padding: 12px 14px !important;
        }

        /* Input Heights */
        [data-testid="stTextInput"] input,
        [data-testid="stNumberInput"] input,
        [data-testid="stSelectbox"] div[data-baseweb="select"],
        [data-testid="stDateInput"] input {
            min-height: 2.15rem !important;
            height: 2.15rem !important;
        }

        /* Input Labels */
        [data-testid="stTextInput"] label,
        [data-testid="stNumberInput"] label,
        [data-testid="stSelectbox"] label,
        [data-testid="stDateInput"] label {
            font-size: 13px !important;
            margin-bottom: 2px !important;
        }

        /* Form Submit Button */
        [data-testid="stFormSubmitButton"] button {
            min-height: 2.1rem !important;
            padding: 4px 12px !important;
        }

        [data-testid="stTabs"] {
            margin-top: 0 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # Move the page content down
    st.markdown(
        "<div style='height: 80px;'></div>",
        unsafe_allow_html=True,
    )

    # Main Heading
    st.title("Add or Edit Inventory Data")

    products_df, suppliers_df, sales_df = db.get_dataframes()

    tab_products, tab_suppliers, tab_sales = st.tabs(["Products", "Suppliers", "Sales"])

    # --- PRODUCTS TAB ---
    with tab_products:
        st.subheader("Add New Product")

        next_prod_id = int(products_df["id"].max()) + 1 if not products_df.empty else 1

        supplier_ids = sorted(suppliers_df["id"].dropna().astype(int).tolist())

        with st.form("add_product_form", clear_on_submit=True):
            c1, c2, c3 = st.columns(3)

            new_id = c1.number_input(
                "Product ID",
                min_value=1,
                value=next_prod_id,
                step=1,
            )
            new_name = c2.text_input("Product Name")
            new_category = c3.text_input("Category")

            c4, c5, c6, c7 = st.columns(4)

            new_stock = c4.number_input(
                "Current Stock",
                min_value=0,
                value=10,
                step=1,
            )
            new_threshold = c5.number_input(
                "Min Threshold",
                min_value=1,
                value=5,
                step=1,
            )
            new_price = c6.number_input(
                "Unit Price",
                min_value=0.0,
                value=10.0,
                step=0.5,
            )
            new_sup_id = c7.selectbox(
                "Supplier ID",
                options=supplier_ids if supplier_ids else [1],
            )

            submitted_prod = st.form_submit_button("Add Product")

            if submitted_prod:
                record = {
                    "id": int(new_id),
                    "name": new_name.strip(),
                    "category": new_category.strip(),
                    "stock": int(new_stock),
                    "min_threshold": int(new_threshold),
                    "price": round(float(new_price), 2),
                    "supplier_id": int(new_sup_id),
                }

                if not record["name"] or not record["category"]:
                    st.error("Product Name and Category are required.")
                else:
                    is_ok, msg = validate_record(
                        table_name="products",
                        record=record,
                        existing_products=products_df,
                        existing_suppliers=suppliers_df,
                        existing_sales=sales_df,
                        is_new_row=True,
                    )

                    if not is_ok:
                        st.error(msg)
                    else:
                        try:
                            updated_df = pd.concat(
                                [
                                    products_df,
                                    pd.DataFrame([record]),
                                ],
                                ignore_index=True,
                            )

                            save_table_df(
                                "products",
                                updated_df,
                                products_df=updated_df,
                                suppliers_df=suppliers_df,
                                sales_df=sales_df,
                            )

                            db.refresh()
                            st.success(f"Product '{record['name']}' added and saved.")
                            st.rerun()

                        except Exception as exc:
                            st.error(f"Failed to save product: {exc}")

        st.subheader("Edit Existing Products")

        edited_products = st.data_editor(
            products_df,
            num_rows="dynamic",
            width="stretch",
            hide_index=True,
            height=145,
            key="products_editor",
        )

        if st.button(
            "Save Product Changes",
            key="save_products_btn",
        ):
            try:
                save_table_df(
                    "products",
                    edited_products,
                    products_df=edited_products,
                    suppliers_df=suppliers_df,
                    sales_df=sales_df,
                )

                db.refresh()
                st.success("Products table updated successfully.")
                st.rerun()

            except Exception as exc:
                st.error(f"Failed to update products: {exc}")

    # --- SUPPLIERS TAB ---
    with tab_suppliers:
        st.subheader("Add New Supplier")

        next_sup_id = int(suppliers_df["id"].max()) + 1 if not suppliers_df.empty else 1

        with st.form("add_supplier_form", clear_on_submit=True):
            c1, c2 = st.columns(2)

            sup_id = c1.number_input(
                "Supplier ID",
                min_value=1,
                value=next_sup_id,
                step=1,
            )
            sup_name = c2.text_input("Supplier Name")

            c3, c4 = st.columns(2)

            sup_email = c3.text_input("Supplier Email")
            sup_lead = c4.number_input(
                "Lead Time (days)",
                min_value=0,
                value=3,
                step=1,
            )

            submitted_sup = st.form_submit_button("Add Supplier")

            if submitted_sup:
                record = {
                    "id": int(sup_id),
                    "name": sup_name.strip(),
                    "email": sup_email.strip(),
                    "lead_time_days": int(sup_lead),
                }

                if not record["name"] or "@" not in record["email"]:
                    st.error("Valid Supplier Name and Email are required.")
                else:
                    is_ok, msg = validate_record(
                        table_name="suppliers",
                        record=record,
                        existing_products=products_df,
                        existing_suppliers=suppliers_df,
                        existing_sales=sales_df,
                        is_new_row=True,
                    )

                    if not is_ok:
                        st.error(msg)
                    else:
                        try:
                            updated_df = pd.concat(
                                [
                                    suppliers_df,
                                    pd.DataFrame([record]),
                                ],
                                ignore_index=True,
                            )

                            save_table_df(
                                "suppliers",
                                updated_df,
                                products_df=products_df,
                                suppliers_df=updated_df,
                                sales_df=sales_df,
                            )

                            db.refresh()
                            st.success(f"Supplier '{record['name']}' added and saved.")
                            st.rerun()

                        except Exception as exc:
                            st.error(f"Failed to save supplier: {exc}")

        st.subheader("Edit Existing Suppliers (Row deletion disabled)")

        edited_suppliers = st.data_editor(
            suppliers_df,
            num_rows="fixed",
            width="stretch",
            hide_index=True,
            key="suppliers_editor",
        )

        if st.button(
            "Save Supplier Changes",
            key="save_suppliers_btn",
        ):
            try:
                save_table_df(
                    "suppliers",
                    edited_suppliers,
                    products_df=products_df,
                    suppliers_df=edited_suppliers,
                    sales_df=sales_df,
                )

                db.refresh()
                st.success("Suppliers table updated successfully.")
                st.rerun()

            except Exception as exc:
                st.error(f"Failed to update suppliers: {exc}")

    # --- SALES TAB ---
    with tab_sales:
        st.subheader("Add New Sale Record")

        next_sale_id = int(sales_df["id"].max()) + 1 if not sales_df.empty else 1

        product_ids = sorted(products_df["id"].dropna().astype(int).tolist())

        with st.form("add_sale_form", clear_on_submit=True):
            c1, c2, c3 = st.columns(3)

            sale_id = c1.number_input(
                "Sale ID",
                min_value=1,
                value=next_sale_id,
                step=1,
            )
            sale_prod_id = c2.selectbox(
                "Product ID",
                options=product_ids if product_ids else [1],
            )
            sale_qty = c3.number_input(
                "Quantity Sold",
                min_value=1,
                value=1,
                step=1,
            )

            c4, c5 = st.columns(2)

            sale_date_val = c4.date_input(
                "Sale Date",
                value=date.today(),
            )
            sale_rev = c5.number_input(
                "Revenue",
                min_value=0.0,
                value=25.0,
                step=1.0,
            )

            submitted_sale = st.form_submit_button("Add Sale Record")

            if submitted_sale:
                record = {
                    "id": int(sale_id),
                    "product_id": int(sale_prod_id),
                    "quantity": int(sale_qty),
                    "sale_date": sale_date_val.strftime("%Y-%m-%d"),
                    "revenue": round(float(sale_rev), 2),
                }

                is_ok, msg = validate_record(
                    table_name="sales",
                    record=record,
                    existing_products=products_df,
                    existing_suppliers=suppliers_df,
                    existing_sales=sales_df,
                    is_new_row=True,
                )

                if not is_ok:
                    st.error(msg)
                else:
                    try:
                        updated_df = pd.concat(
                            [
                                sales_df,
                                pd.DataFrame([record]),
                            ],
                            ignore_index=True,
                        )

                        save_table_df(
                            "sales",
                            updated_df,
                            products_df=products_df,
                            suppliers_df=suppliers_df,
                            sales_df=updated_df,
                        )

                        db.refresh()
                        st.success("Sale record added and saved.")
                        st.rerun()

                    except Exception as exc:
                        st.error(f"Failed to save sale record: {exc}")

        st.subheader("Edit Existing Sales")

        editable_sales = sales_df.copy()

        if "sale_date" in editable_sales.columns:
            editable_sales["sale_date"] = pd.to_datetime(
                editable_sales["sale_date"]
            ).dt.strftime("%Y-%m-%d")

        edited_sales = st.data_editor(
            editable_sales,
            num_rows="dynamic",
            width="stretch",
            hide_index=True,
            key="sales_editor",
        )

        if st.button(
            "Save Sales Changes",
            key="save_sales_btn",
        ):
            try:
                save_table_df(
                    "sales",
                    edited_sales,
                    products_df=products_df,
                    suppliers_df=suppliers_df,
                    sales_df=edited_sales,
                )

                db.refresh()
                st.success("Sales table updated successfully.")
                st.rerun()

            except Exception as exc:
                st.error(f"Failed to update sales: {exc}")
