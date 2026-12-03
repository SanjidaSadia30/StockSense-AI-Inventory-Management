import pandas as pd
import pytest

import core.data_loader as data_loader
from core.data_loader import load_all_data, save_table_df, validate_record


@pytest.fixture
def isolated_csv_env(tmp_path, monkeypatch):
    products_path = tmp_path / "products.csv"
    suppliers_path = tmp_path / "suppliers.csv"
    sales_path = tmp_path / "sales.csv"

    products_df = pd.DataFrame(
        [
            {
                "id": 1,
                "name": "Wireless Mouse",
                "category": "Electronics",
                "stock": 15,
                "min_threshold": 5,
                "price": 25.00,
                "supplier_id": 101,
            },
            {
                "id": 2,
                "name": "Mechanical Keyboard",
                "category": "Electronics",
                "stock": 4,
                "min_threshold": 8,
                "price": 75.00,
                "supplier_id": 102,
            },
        ]
    )
    suppliers_df = pd.DataFrame(
        [
            {
                "id": 101,
                "name": "TechSource Ltd",
                "email": "orders@techsource.com",
                "lead_time_days": 3,
            },
            {
                "id": 102,
                "name": "Prime Peripherals",
                "email": "sales@primeperipherals.com",
                "lead_time_days": 5,
            },
        ]
    )
    sales_df = pd.DataFrame(
        [
            {
                "id": 1001,
                "product_id": 1,
                "quantity": 2,
                "sale_date": "2026-01-15",
                "revenue": 50.00,
            }
        ]
    )

    products_df.to_csv(products_path, index=False)
    suppliers_df.to_csv(suppliers_path, index=False)
    sales_df.to_csv(sales_path, index=False)

    monkeypatch.setattr(data_loader, "PRODUCTS_CSV", products_path)
    monkeypatch.setattr(data_loader, "SUPPLIERS_CSV", suppliers_path)
    monkeypatch.setattr(data_loader, "SALES_CSV", sales_path)

    return load_all_data()


def test_load_all_data_parses_real_csv_and_dates():
    products_df, suppliers_df, sales_df = load_all_data()
    assert not products_df.empty
    assert not suppliers_df.empty
    assert not sales_df.empty
    assert pd.api.types.is_datetime64_any_dtype(sales_df["sale_date"])


def test_validate_record_rules(isolated_csv_env):
    products_df, suppliers_df, sales_df = isolated_csv_env

    # Duplicate product ID must fail
    is_ok, msg = validate_record(
        table_name="products",
        record={
            "id": 1,
            "name": "Duplicate Item",
            "category": "Electronics",
            "stock": 5,
            "min_threshold": 2,
            "price": 10.0,
            "supplier_id": 101,
        },
        existing_products=products_df,
        existing_suppliers=suppliers_df,
        existing_sales=sales_df,
        is_new_row=True,
    )
    assert is_ok is False
    assert "already exists" in msg

    # Non-existent supplier_id must fail
    is_ok_sup, msg_sup = validate_record(
        table_name="products",
        record={
            "id": 99,
            "name": "Invalid Supplier Item",
            "category": "Electronics",
            "stock": 5,
            "min_threshold": 2,
            "price": 10.0,
            "supplier_id": 999,
        },
        existing_products=products_df,
        existing_suppliers=suppliers_df,
        existing_sales=sales_df,
        is_new_row=True,
    )
    assert is_ok_sup is False
    assert "supplier_id" in msg_sup


def test_supplier_deletion_is_blocked(isolated_csv_env):
    products_df, suppliers_df, sales_df = isolated_csv_env
    truncated_suppliers = suppliers_df.iloc[:-1].copy()

    with pytest.raises(ValueError, match="Deleting existing suppliers is not allowed"):
        save_table_df(
            "suppliers",
            truncated_suppliers,
            products_df=products_df,
            suppliers_df=suppliers_df,
            sales_df=sales_df,
        )
