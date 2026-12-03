from datetime import date, datetime
import math
import re
from typing import Optional, Tuple
import pandas as pd

from config import PRODUCTS_CSV, SALES_CSV, SUPPLIERS_CSV

REQUIRED_COLUMNS = {
    "products": (
        "id",
        "name",
        "category",
        "stock",
        "min_threshold",
        "price",
        "supplier_id",
    ),
    "suppliers": ("id", "name", "email", "lead_time_days"),
    "sales": ("id", "product_id", "quantity", "sale_date", "revenue"),
}


def validate_schema(table_name: str, df: pd.DataFrame) -> None:
    if table_name not in REQUIRED_COLUMNS:
        raise ValueError(f"Unsupported table: {table_name}")
    required = REQUIRED_COLUMNS[table_name]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required columns in '{table_name}': {', '.join(missing)}"
        )


def _safe_int(val) -> Optional[int]:
    if val is None or isinstance(val, bool) or pd.isna(val):
        return None
    if isinstance(val, float) and (not math.isfinite(val) or not val.is_integer()):
        return None
    try:
        return int(str(val).strip())
    except (TypeError, ValueError):
        return None


def _is_non_negative_number(val) -> bool:
    if val is None or isinstance(val, bool):
        return False
    try:
        num = float(val)
    except (TypeError, ValueError):
        return False
    return math.isfinite(num) and num >= 0


def _is_valid_date_yyyy_mm_dd(val) -> bool:
    if val is None or isinstance(val, bool) or pd.isna(val):
        return False
    if isinstance(val, (pd.Timestamp, datetime)):
        return (
            val.hour == 0
            and val.minute == 0
            and val.second == 0
            and val.microsecond == 0
            and getattr(val, "nanosecond", 0) == 0
        )
    if isinstance(val, date):
        return True
    text = str(val).strip()
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return False
    try:
        datetime.strptime(text, "%Y-%m-%d")
        return True
    except ValueError:
        return False


def load_products() -> pd.DataFrame:
    df = pd.read_csv(PRODUCTS_CSV)
    validate_schema("products", df)
    return df


def load_suppliers() -> pd.DataFrame:
    df = pd.read_csv(SUPPLIERS_CSV)
    validate_schema("suppliers", df)
    return df


def load_sales() -> pd.DataFrame:
    raw_df = pd.read_csv(SALES_CSV)
    validate_schema("sales", raw_df)

    for idx, val in enumerate(raw_df["sale_date"], start=2):
        if not _is_valid_date_yyyy_mm_dd(val):
            raise ValueError(
                f"Invalid sale_date '{val}' at sales.csv row {idx}. Expected YYYY-MM-DD."
            )

    df = pd.read_csv(SALES_CSV, parse_dates=["sale_date"])
    df["sale_date"] = pd.to_datetime(df["sale_date"], format="%Y-%m-%d", errors="raise")
    return df


def load_all_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return load_products(), load_suppliers(), load_sales()


def validate_record(
    table_name: str,
    record: dict,
    existing_products: pd.DataFrame,
    existing_suppliers: pd.DataFrame,
    existing_sales: pd.DataFrame,
    is_new_row: bool = True,
) -> Tuple[bool, str]:
    table_map = {
        "products": existing_products,
        "suppliers": existing_suppliers,
        "sales": existing_sales,
    }
    if table_name not in table_map:
        return False, "Invalid table name."

    target_df = table_map[table_name]
    existing_ids = {
        parsed_id
        for val in target_df.get("id", pd.Series(dtype=object)).tolist()
        if (parsed_id := _safe_int(val)) is not None
    }

    if is_new_row:
        row_id = _safe_int(record.get("id"))
        if row_id is None:
            return False, "ID must be a valid integer."
        if row_id in existing_ids:
            return False, f"ID {row_id} already exists. Please use a new ID."

    if table_name == "products":
        for field in ("stock", "min_threshold", "price"):
            if not _is_non_negative_number(record.get(field)):
                return (
                    False,
                    f"{field} must be a finite number greater than or equal to 0.",
                )
        sup_id = _safe_int(record.get("supplier_id"))
        valid_supplier_ids = {
            parsed_id
            for val in existing_suppliers.get("id", pd.Series(dtype=object)).tolist()
            if (parsed_id := _safe_int(val)) is not None
        }
        if sup_id is None or sup_id not in valid_supplier_ids:
            return (
                False,
                f"supplier_id '{record.get('supplier_id')}' does not exist in suppliers.",
            )

    elif table_name == "sales":
        if not _is_non_negative_number(record.get("quantity")):
            return False, "quantity must be a finite number greater than or equal to 0."
        if not _is_non_negative_number(record.get("revenue")):
            return False, "revenue must be a finite number greater than or equal to 0."
        prod_id = _safe_int(record.get("product_id"))
        valid_product_ids = {
            parsed_id
            for val in existing_products.get("id", pd.Series(dtype=object)).tolist()
            if (parsed_id := _safe_int(val)) is not None
        }
        if prod_id is None or prod_id not in valid_product_ids:
            return (
                False,
                f"product_id '{record.get('product_id')}' does not exist in products.",
            )
        if not _is_valid_date_yyyy_mm_dd(record.get("sale_date")):
            return False, "sale_date must be in YYYY-MM-DD format."

    elif table_name == "suppliers":
        if not _is_non_negative_number(record.get("lead_time_days")):
            return (
                False,
                "lead_time_days must be a finite number greater than or equal to 0.",
            )

    return True, "Valid"


def save_table_df(
    table_name: str,
    df: pd.DataFrame,
    products_df: Optional[pd.DataFrame] = None,
    suppliers_df: Optional[pd.DataFrame] = None,
    sales_df: Optional[pd.DataFrame] = None,
) -> None:
    validate_schema(table_name, df)

    cur_products = products_df if products_df is not None else load_products()
    cur_suppliers = suppliers_df if suppliers_df is not None else load_suppliers()
    cur_sales = sales_df if sales_df is not None else load_sales()

    if table_name == "suppliers":
        saved_supplier_ids = {
            parsed_id
            for val in load_suppliers().get("id", pd.Series(dtype=object)).tolist()
            if (parsed_id := _safe_int(val)) is not None
        }
        new_supplier_ids = {
            parsed_id
            for val in df.get("id", pd.Series(dtype=object)).tolist()
            if (parsed_id := _safe_int(val)) is not None
        }
        if not saved_supplier_ids.issubset(new_supplier_ids):
            raise ValueError("Deleting existing suppliers is not allowed.")

    seen_ids = set()
    for idx, row in df.iterrows():
        rec = row.to_dict()
        row_id = _safe_int(rec.get("id"))
        if row_id is None:
            raise ValueError(f"Invalid ID at row {idx + 1} in {table_name}.")
        if row_id in seen_ids:
            raise ValueError(f"Duplicate ID {row_id} found in {table_name}.")
        seen_ids.add(row_id)

        is_ok, msg = validate_record(
            table_name=table_name,
            record=rec,
            existing_products=df if table_name == "products" else cur_products,
            existing_suppliers=df if table_name == "suppliers" else cur_suppliers,
            existing_sales=df if table_name == "sales" else cur_sales,
            is_new_row=False,
        )
        if not is_ok:
            raise ValueError(f"Row {idx + 1} validation failed in {table_name}: {msg}")

    if table_name == "products":
        referenced_product_ids = {
            parsed_id
            for val in cur_sales.get("product_id", pd.Series(dtype=object)).tolist()
            if (parsed_id := _safe_int(val)) is not None
        }
        orphan_ids = sorted(referenced_product_ids - seen_ids)
        if orphan_ids:
            raise ValueError(
                f"Cannot save products: product IDs {orphan_ids} are referenced in sales."
            )

    if table_name == "products":
        df.to_csv(PRODUCTS_CSV, index=False)
    elif table_name == "suppliers":
        df.to_csv(SUPPLIERS_CSV, index=False)
    elif table_name == "sales":
        out_df = df.copy()
        out_df["sale_date"] = pd.to_datetime(
            out_df["sale_date"], format="%Y-%m-%d", errors="raise"
        ).dt.strftime("%Y-%m-%d")
        out_df.to_csv(SALES_CSV, index=False)
