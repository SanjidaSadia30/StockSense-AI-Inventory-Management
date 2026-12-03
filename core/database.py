from typing import Optional, Tuple
import duckdb
import pandas as pd

from config import ALLOWED_TABLES, DEFAULT_SQL_LIMIT
from core.data_loader import load_products, load_sales, load_suppliers
from core.sql_guard import validate_and_prepare_sql


class InventoryDatabase:
    def __init__(
        self,
        products_df: Optional[pd.DataFrame] = None,
        suppliers_df: Optional[pd.DataFrame] = None,
        sales_df: Optional[pd.DataFrame] = None,
    ) -> None:
        self._products = (
            products_df.copy() if products_df is not None else load_products()
        )
        self._suppliers = (
            suppliers_df.copy() if suppliers_df is not None else load_suppliers()
        )
        self._sales = sales_df.copy() if sales_df is not None else load_sales()

    def refresh(
        self,
        products_df: Optional[pd.DataFrame] = None,
        suppliers_df: Optional[pd.DataFrame] = None,
        sales_df: Optional[pd.DataFrame] = None,
    ) -> None:
        self._products = (
            products_df.copy() if products_df is not None else load_products()
        )
        self._suppliers = (
            suppliers_df.copy() if suppliers_df is not None else load_suppliers()
        )
        self._sales = sales_df.copy() if sales_df is not None else load_sales()

    def get_dataframes(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        return self._products.copy(), self._suppliers.copy(), self._sales.copy()

    def _create_isolated_connection(self) -> duckdb.DuckDBPyConnection:
        con = duckdb.connect(database=":memory:")
        products_copy = self._products.copy()
        suppliers_copy = self._suppliers.copy()
        sales_copy = self._sales.copy()

        con.register("_products_view", products_copy)
        con.register("_suppliers_view", suppliers_copy)
        con.register("_sales_view", sales_copy)

        con.execute("CREATE TABLE products AS SELECT * FROM _products_view")
        con.execute("CREATE TABLE suppliers AS SELECT * FROM _suppliers_view")
        con.execute("CREATE TABLE sales AS SELECT * FROM _sales_view")

        con.unregister("_products_view")
        con.unregister("_suppliers_view")
        con.unregister("_sales_view")

        con.execute("SET autoinstall_known_extensions = false")
        con.execute("SET autoload_known_extensions = false")
        con.execute("SET enable_external_access = false")
        return con

    def execute_query(
        self, sql: str, max_limit: int = DEFAULT_SQL_LIMIT
    ) -> pd.DataFrame:
        safe_sql = validate_and_prepare_sql(sql, max_limit=max_limit)
        con = self._create_isolated_connection()
        try:
            return con.execute(safe_sql).df()
        finally:
            con.close()

    def get_schema_description(self) -> str:
        con = self._create_isolated_connection()
        try:
            lines = ["Tables and columns:"]
            for idx, table_name in enumerate(ALLOWED_TABLES, start=1):
                desc_rows = con.execute(f"DESCRIBE {table_name}").fetchall()
                cols = ", ".join(f"{row[0]} {row[1]}" for row in desc_rows)
                lines.append(f"{idx}. {table_name} ({cols})")
            return "\n".join(lines)
        finally:
            con.close()
