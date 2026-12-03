import re
import sqlglot
from sqlglot import exp

from config import ALLOWED_TABLES, DEFAULT_SQL_LIMIT

_BASE_DISALLOWED = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.Create,
    exp.Alter,
    exp.Merge,
    exp.Command,
)

_OPTIONAL_DISALLOWED = tuple(
    cls
    for name in ("TableFunction", "ReadCSV")
    if (cls := getattr(exp, name, None)) is not None
)

DISALLOWED_EXPRESSIONS = _BASE_DISALLOWED + _OPTIONAL_DISALLOWED


ALLOWED_FUNCTIONS = {
    "count",
    "sum",
    "avg",
    "min",
    "max",
    "round",
    "abs",
    "ceil",
    "ceiling",
    "floor",
    "coalesce",
    "ifnull",
    "nullif",
    "lower",
    "upper",
    "trim",
    "ltrim",
    "rtrim",
    "length",
    "substr",
    "substring",
    "concat",
    "date_trunc",
    "date_part",
    "extract",
    "year",
    "month",
    "day",
    "strftime",
    "current_date",
    "current_timestamp",
    "case",
    "cast",
    "try_cast",
    "if",
    "greatest",
    "least",
    "row_number",
    "rank",
    "dense_rank",
    "date_add",
    "date_sub",
    "date_diff",
    # SQLGlot DuckDB function aliases
    "time_to_str",
    "timestamp_trunc",
    "datediff",
    "now",
    "stddev",
    "median",
    "unnest",
}


def _strip_sql_fences(sql: str) -> str:
    cleaned = sql.strip()
    cleaned = re.sub(r"^```(?:sql)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def validate_and_prepare_sql(
    sql: str,
    max_limit: int = DEFAULT_SQL_LIMIT,
) -> str:

    if isinstance(max_limit, bool) or not isinstance(max_limit, int) or max_limit <= 0:
        raise ValueError("max_limit must be a positive integer.")

    if not sql or not isinstance(sql, str):
        raise ValueError("SQL query must be a non-empty string.")

    cleaned_sql = _strip_sql_fences(sql)

    if not cleaned_sql:
        raise ValueError("SQL query cannot be empty.")

    try:
        statements = sqlglot.parse(cleaned_sql, read="duckdb")
    except sqlglot.errors.ParseError as exc:
        raise ValueError(f"Invalid SQL syntax: {exc}") from exc

    statements = [stmt for stmt in statements if stmt is not None]

    if len(statements) != 1:
        raise ValueError("Only a single SQL statement is allowed.")

    ast = statements[0]

    # Validate SQL expressions and functions
    for node in ast.walk():

        if isinstance(node, DISALLOWED_EXPRESSIONS):
            raise ValueError("Only SELECT queries on allowed tables are permitted.")

        if isinstance(node, exp.Func):
            func_name = (
                node.name.lower()
                if isinstance(node, exp.Anonymous)
                else node.sql_name().lower()
            )

            if func_name not in ALLOWED_FUNCTIONS:
                raise ValueError(f"Function '{func_name}' is not allowed.")

    # Only SELECT queries are permitted
    if not isinstance(ast, (exp.Select, exp.Union, exp.Subquery)):
        raise ValueError("Only SELECT queries are allowed.")

    # Collect CTE names
    cte_names = {
        cte.alias_or_name.lower() for cte in ast.find_all(exp.CTE) if cte.alias_or_name
    }

    allowed_set = {t.lower() for t in ALLOWED_TABLES}
    referenced_tables = set()

    # Validate table references
    for table in ast.find_all(exp.Table):

        if not isinstance(table.this, exp.Identifier):
            raise ValueError("Table-valued functions are not allowed.")

        if table.db or table.catalog:
            raise ValueError(
                "Qualified table names (e.g., schema.table) are not allowed."
            )

        table_name = table.name.lower()

        if not table_name:
            raise ValueError("Invalid table reference.")

        if table_name not in cte_names:
            referenced_tables.add(table_name)

    if not referenced_tables:
        raise ValueError("Query must reference at least one allowed table.")

    disallowed_tables = sorted(referenced_tables - allowed_set)

    if disallowed_tables:
        raise ValueError(
            f"Access to table(s) {', '.join(disallowed_tables)} is not allowed."
        )

    # Enforce maximum SQL LIMIT
    existing_limit = ast.args.get("limit")

    if existing_limit is None:
        ast = ast.limit(max_limit)

    else:
        limit_expr = existing_limit.expression

        if isinstance(limit_expr, exp.Literal) and limit_expr.is_int:
            current_val = int(limit_expr.this)

            if current_val <= 0 or current_val > max_limit:
                ast = ast.limit(max_limit)
        else:
            ast = ast.limit(max_limit)

    return ast.sql(dialect="duckdb")
