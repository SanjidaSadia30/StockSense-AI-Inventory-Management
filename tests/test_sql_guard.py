import pytest

from core.sql_guard import validate_and_prepare_sql


def test_sql_guard_blocks_destructive_statements():
    blocked_queries = [
        "DROP TABLE products",
        "DELETE FROM products WHERE id = 1",
        "UPDATE products SET stock = 500 WHERE id = 1",
        "INSERT INTO products (id, name) VALUES (99, 'Hack')",
        "ALTER TABLE products ADD COLUMN test TEXT",
        "TRUNCATE TABLE sales",
        "PRAGMA table_info('products')",
    ]

    for query in blocked_queries:
        with pytest.raises(ValueError):
            validate_and_prepare_sql(query)


def test_sql_guard_blocks_disallowed_tables_and_file_access():
    with pytest.raises(ValueError):
        validate_and_prepare_sql("SELECT * FROM sqlite_master")

    with pytest.raises(ValueError):
        validate_and_prepare_sql("SELECT * FROM read_csv_auto('data/products.csv')")


def test_sql_guard_allows_valid_select_and_enforces_limit():
    sql = "SELECT id, name, stock FROM products WHERE stock < min_threshold"

    safe_sql = validate_and_prepare_sql(sql, max_limit=50)

    assert safe_sql.upper().startswith("SELECT")
    assert "LIMIT 50" in safe_sql.upper()


@pytest.mark.parametrize(
    "query",
    [
        """
        SELECT strftime('%Y-%m', sale_date) AS month
        FROM sales
        """,
        """
        SELECT date_trunc('month', sale_date) AS month
        FROM sales
        """,
        """
        SELECT date_diff('day', sale_date, CURRENT_DATE) AS days
        FROM sales
        """,
        """
        SELECT stddev(stock) AS stock_stddev
        FROM products
        """,
        """
        SELECT median(stock) AS median_stock
        FROM products
        """,
    ],
    ids=[
        "strftime",
        "date_trunc",
        "date_diff",
        "stddev",
        "median",
    ],
)
def test_sql_guard_allows_additional_duckdb_functions(query):
    safe_sql = validate_and_prepare_sql(query, max_limit=100)

    assert safe_sql.upper().startswith("SELECT")
    assert "LIMIT 100" in safe_sql.upper()


def test_sql_guard_allows_monthly_revenue_query():
    query = """
        SELECT
            strftime('%Y-%m', sale_date) AS month,
            SUM(revenue) AS monthly_revenue
        FROM sales
        GROUP BY month
        ORDER BY month
    """

    safe_sql = validate_and_prepare_sql(query)

    assert "SUM" in safe_sql.upper()
    assert "LIMIT" in safe_sql.upper()
