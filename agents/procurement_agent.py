from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import json
import logging
import math
import re
from typing import Any, Dict, List, Literal, Optional, Tuple
import pandas as pd
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field, ValidationError, field_validator

from agents.prompts import PROCUREMENT_EMAIL_PROMPT
from agents.query_agent import build_llm_with_fallback
from config import REORDER_MULTIPLIER
from core.database import InventoryDatabase

logger = logging.getLogger(__name__)

AUDIT_MAX_ROWS = 1_000
EMAIL_REGEX = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
NUMBER_TOKEN_REGEX = re.compile(r"\d+(?:\.\d+)?")

LOW_STOCK_AUDIT_SQL = """
SELECT
    p.id AS product_id,
    p.name AS product_name,
    p.stock AS current_stock,
    p.min_threshold AS min_threshold,
    p.price AS unit_price,
    p.supplier_id AS supplier_id,
    s.name AS supplier_name,
    s.email AS supplier_email,
    s.lead_time_days AS lead_time_days
FROM products p
LEFT JOIN suppliers s ON p.supplier_id = s.id
WHERE p.stock < p.min_threshold
ORDER BY p.id ASC
""".strip()


def _is_valid_email(email: str) -> bool:
    if not email or not isinstance(email, str):
        return False
    cleaned = email.strip()
    if ".." in cleaned:
        return False
    return bool(EMAIL_REGEX.fullmatch(cleaned))


class DraftOrder(BaseModel):
    product_id: int = Field(..., gt=0)
    product_name: str = Field(..., min_length=1)
    current_stock: int = Field(..., ge=0)
    min_threshold: int = Field(..., gt=0)
    order_quantity: int = Field(..., gt=0)
    unit_price: Decimal = Field(..., ge=Decimal("0"))
    estimated_cost: Decimal = Field(..., ge=Decimal("0"))
    supplier_id: int = Field(..., gt=0)
    supplier_name: str = Field(..., min_length=1)
    supplier_email: str = Field(..., min_length=5)
    lead_time_days: int = Field(..., ge=0)
    email_subject: str = Field(..., min_length=1)
    email_body: str = Field(..., min_length=1)
    status: Literal["PENDING"] = "PENDING"

    @field_validator("product_name", "supplier_name", "email_subject", "email_body")
    @classmethod
    def _strip_and_require_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field cannot be empty or whitespace.")
        return cleaned

    @field_validator("supplier_email")
    @classmethod
    def _validate_email_format(cls, value: str) -> str:
        cleaned = value.strip()
        if not _is_valid_email(cleaned):
            raise ValueError(f"Invalid supplier email: '{value}'")
        return cleaned

    @field_validator("unit_price", "estimated_cost")
    @classmethod
    def _validate_finite_decimal(cls, value: Decimal) -> Decimal:
        if not value.is_finite():
            raise ValueError("Monetary value must be a finite Decimal.")
        return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def _parse_strict_int(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool) or pd.isna(val):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        if not math.isfinite(val) or not val.is_integer():
            return None
        return int(val)
    try:
        dec = Decimal(str(val).strip())
    except (InvalidOperation, TypeError, ValueError):
        return None
    if not dec.is_finite() or dec != dec.to_integral_value():
        return None
    return int(dec)


def _parse_strict_decimal(val: Any) -> Optional[Decimal]:
    if val is None or isinstance(val, bool) or pd.isna(val):
        return None
    if isinstance(val, float) and not math.isfinite(val):
        return None
    try:
        dec = Decimal(str(val).strip())
    except (InvalidOperation, TypeError, ValueError):
        return None
    return dec if dec.is_finite() else None


def _clean_text(val: Any) -> str:
    if val is None or pd.isna(val):
        return ""
    return str(val).strip()


def _extract_json_object(raw_text: str) -> Dict[str, Any]:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        parsed = json.loads(match.group(0))
        if isinstance(parsed, dict):
            return parsed

    raise ValueError("LLM did not return a valid JSON object.")


def _build_fallback_email(
    supplier_name: str,
    product_id: int,
    product_name: str,
    order_quantity: int,
    unit_price_dec: Decimal,
    estimated_cost_dec: Decimal,
    lead_time_days: int,
) -> Tuple[str, str]:
    subject = f"Purchase Order Request: {product_name} (ID: {product_id}) - Qty {order_quantity}"
    body = (
        f"Dear {supplier_name},\n\n"
        f"We would like to place a purchase order for the following item:\n"
        f"- Product ID: {product_id}\n"
        f"- Product Name: {product_name}\n"
        f"- Order Quantity: {order_quantity} units\n"
        f"- Unit Price: {unit_price_dec:.2f}\n"
        f"- Estimated Total Cost: {estimated_cost_dec:.2f}\n"
        f"- Expected Lead Time: {lead_time_days} days\n\n"
        f"Please confirm order availability and share the expected delivery schedule.\n\n"
        f"Best regards,\n"
        f"Inventory Management Team"
    )
    return subject, body


def _verify_email_facts(
    subject: str,
    body: str,
    supplier_name: str,
    product_id: int,
    product_name: str,
    order_quantity: int,
    unit_price_dec: Decimal,
    estimated_cost_dec: Decimal,
    lead_time_days: int,
) -> bool:
    exact_product_in_subject = bool(
        re.search(rf"(?<![A-Za-z0-9]){re.escape(product_name)}(?![A-Za-z0-9])", subject)
    )
    exact_id_in_subject = bool(
        re.search(rf"(?<!\d){re.escape(str(product_id))}(?!\d)", subject)
    )
    if not exact_product_in_subject and not exact_id_in_subject:
        return False

    if supplier_name not in body:
        return False

    # Verify each numeric/text attribute is bound to its exact field label through end-of-line
    field_patterns = (
        rf"Product ID\s*:\s*{re.escape(str(product_id))}\s*$",
        rf"Product Name\s*:\s*{re.escape(product_name)}\s*$",
        rf"Order Quantity\s*:\s*{re.escape(str(order_quantity))}(?:\s*units)?\s*$",
        rf"Unit Price\s*:\s*{re.escape(f'{unit_price_dec:.2f}')}\s*$",
        rf"Estimated Total Cost\s*:\s*{re.escape(f'{estimated_cost_dec:.2f}')}\s*$",
        rf"Expected Lead Time\s*:\s*{re.escape(str(lead_time_days))}(?:\s*days)?\s*$",
    )
    for pattern in field_patterns:
        if not re.search(pattern, body, flags=re.MULTILINE):
            return False

    allowed_numbers = {
        str(product_id),
        str(order_quantity),
        f"{unit_price_dec:.2f}",
        f"{estimated_cost_dec:.2f}",
        str(lead_time_days),
    }

    subject_numbers = set(NUMBER_TOKEN_REGEX.findall(subject))
    if not subject_numbers.issubset(allowed_numbers):
        return False

    body_numbers = set(NUMBER_TOKEN_REGEX.findall(body))
    if body_numbers != allowed_numbers:
        return False

    return True


class ProcurementAgent:
    def __init__(
        self,
        db: Optional[InventoryDatabase] = None,
        llm: Optional[Runnable] = None,
    ) -> None:
        self.parser = StrOutputParser()
        self._db_init_error: Optional[str] = None
        self._llm_init_error: Optional[str] = None

        if db is not None:
            self.db: Optional[InventoryDatabase] = db
        else:
            try:
                self.db = InventoryDatabase()
            except Exception as exc:
                logger.exception(
                    "Failed to initialize InventoryDatabase for ProcurementAgent."
                )
                self.db = None
                self._db_init_error = str(exc)

        if llm is not None:
            self.llm: Optional[Runnable] = llm
        else:
            try:
                self.llm = build_llm_with_fallback()
            except Exception as exc:
                logger.warning(
                    "LLM unavailable for ProcurementAgent; fallback email template will be used: %s",
                    exc,
                )
                self.llm = None
                self._llm_init_error = str(exc)

        if self.llm is not None:
            self.email_chain: Optional[Runnable] = (
                PROCUREMENT_EMAIL_PROMPT | self.llm | self.parser
            )
        else:
            self.email_chain = None

    def _generate_email_content(
        self,
        supplier_name: str,
        supplier_email: str,
        product_id: int,
        product_name: str,
        order_quantity: int,
        unit_price_dec: Decimal,
        estimated_cost_dec: Decimal,
        lead_time_days: int,
    ) -> Tuple[str, str]:
        fallback_subject, fallback_body = _build_fallback_email(
            supplier_name=supplier_name,
            product_id=product_id,
            product_name=product_name,
            order_quantity=order_quantity,
            unit_price_dec=unit_price_dec,
            estimated_cost_dec=estimated_cost_dec,
            lead_time_days=lead_time_days,
        )

        if self.email_chain is None:
            return fallback_subject, fallback_body

        try:
            raw_output = self.email_chain.invoke(
                {
                    "supplier_name": supplier_name,
                    "supplier_email": supplier_email,
                    "product_id": product_id,
                    "product_name": product_name,
                    "order_quantity": order_quantity,
                    "unit_price": f"{unit_price_dec:.2f}",
                    "estimated_cost": f"{estimated_cost_dec:.2f}",
                    "lead_time_days": lead_time_days,
                }
            )
            parsed = _extract_json_object(raw_output)
            subject = _clean_text(parsed.get("email_subject"))
            body = _clean_text(parsed.get("email_body"))
            if not subject or not body:
                raise ValueError("Missing email_subject or email_body in LLM output.")

            if not _verify_email_facts(
                subject=subject,
                body=body,
                supplier_name=supplier_name,
                product_id=product_id,
                product_name=product_name,
                order_quantity=order_quantity,
                unit_price_dec=unit_price_dec,
                estimated_cost_dec=estimated_cost_dec,
                lead_time_days=lead_time_days,
            ):
                raise ValueError(
                    "Generated email failed strict field-level verification."
                )

            return subject, body
        except Exception as exc:
            logger.warning(
                "LLM email draft generation failed or failed verification for product_id=%s; using fallback template: %s",
                product_id,
                exc,
            )
            return fallback_subject, fallback_body

    def run_audit(self) -> Dict[str, Any]:
        draft_orders: List[Dict[str, Any]] = []
        warnings: List[str] = []
        errors: List[str] = []

        if self.db is None:
            err_msg = self._db_init_error or "Inventory database is unavailable."
            return {
                "draft_orders": [],
                "approval_status": "NONE",
                "warnings": [],
                "errors": [f"Database initialization error: {err_msg}"],
                "error": "Unable to initialize inventory database for restock audit.",
            }

        try:
            low_stock_df = self.db.execute_query(
                LOW_STOCK_AUDIT_SQL, max_limit=AUDIT_MAX_ROWS
            )
        except Exception as exc:
            logger.exception("Procurement audit database query failed.")
            return {
                "draft_orders": [],
                "approval_status": "NONE",
                "warnings": [],
                "errors": [f"Database query error during restock audit: {exc}"],
                "error": "Unable to retrieve low-stock products from database.",
            }

        if low_stock_df.empty:
            return {
                "draft_orders": [],
                "approval_status": "NONE",
                "warnings": [],
                "errors": [],
                "error": "",
            }

        for idx, row in low_stock_df.iterrows():
            item_label = f"Row {idx + 1}"
            try:
                product_id = _parse_strict_int(row.get("product_id"))
                product_name = _clean_text(row.get("product_name"))
                current_stock = _parse_strict_int(row.get("current_stock"))
                min_threshold = _parse_strict_int(row.get("min_threshold"))
                unit_price_raw = _parse_strict_decimal(row.get("unit_price"))
                supplier_id = _parse_strict_int(row.get("supplier_id"))
                supplier_name = _clean_text(row.get("supplier_name"))
                supplier_email = _clean_text(row.get("supplier_email"))
                lead_time_days = _parse_strict_int(row.get("lead_time_days"))

                if product_id is not None and product_name:
                    item_label = f"Product ID {product_id} ({product_name})"

                # 1. Validate supplier existence and email format BEFORE calling LLM
                if (
                    supplier_id is None
                    or not supplier_name
                    or not _is_valid_email(supplier_email)
                ):
                    msg = f"Skipped {item_label}: missing supplier record or invalid supplier email."
                    logger.warning(msg)
                    warnings.append(msg)
                    continue

                # 2. Validate numeric product/supplier fields and reorder calculation
                if (
                    product_id is None
                    or not product_name
                    or current_stock is None
                    or current_stock < 0
                    or min_threshold is None
                    or min_threshold <= 0
                    or unit_price_raw is None
                    or unit_price_raw < Decimal("0")
                    or lead_time_days is None
                    or lead_time_days < 0
                ):
                    msg = f"Skipped {item_label}: invalid numeric or threshold values in database."
                    logger.warning(msg)
                    errors.append(msg)
                    continue

                order_quantity = (min_threshold * REORDER_MULTIPLIER) - current_stock
                if order_quantity <= 0:
                    msg = f"Skipped {item_label}: calculated order quantity ({order_quantity}) is not positive."
                    logger.warning(msg)
                    warnings.append(msg)
                    continue

                unit_price_dec = unit_price_raw.quantize(
                    Decimal("0.01"), rounding=ROUND_HALF_UP
                )
                estimated_cost_dec = (
                    Decimal(order_quantity) * unit_price_dec
                ).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

                # 3. Generate and verify email subject & body
                email_subject, email_body = self._generate_email_content(
                    supplier_name=supplier_name,
                    supplier_email=supplier_email,
                    product_id=product_id,
                    product_name=product_name,
                    order_quantity=order_quantity,
                    unit_price_dec=unit_price_dec,
                    estimated_cost_dec=estimated_cost_dec,
                    lead_time_days=lead_time_days,
                )

                # 4. Validate final draft order with Pydantic schema (preserves Decimal precision)
                try:
                    draft = DraftOrder(
                        product_id=product_id,
                        product_name=product_name,
                        current_stock=current_stock,
                        min_threshold=min_threshold,
                        order_quantity=order_quantity,
                        unit_price=unit_price_dec,
                        estimated_cost=estimated_cost_dec,
                        supplier_id=supplier_id,
                        supplier_name=supplier_name,
                        supplier_email=supplier_email,
                        lead_time_days=lead_time_days,
                        email_subject=email_subject,
                        email_body=email_body,
                        status="PENDING",
                    )
                    draft_orders.append(draft.model_dump())
                except ValidationError as exc:
                    msg = f"Skipped {item_label}: draft order validation failed ({exc.errors()[0]['msg']})."
                    logger.warning(msg)
                    errors.append(msg)
            except Exception as exc:
                msg = f"Skipped {item_label}: unexpected error during audit processing ({exc})."
                logger.exception(msg)
                errors.append(msg)

        approval_status = "PENDING" if draft_orders else "NONE"
        summary_error = "; ".join(errors) if errors and not draft_orders else ""

        return {
            "draft_orders": draft_orders,
            "approval_status": approval_status,
            "warnings": warnings,
            "errors": errors,
            "error": summary_error,
        }


def run_procurement_audit(
    db: Optional[InventoryDatabase] = None,
    llm: Optional[Runnable] = None,
) -> Dict[str, Any]:
    agent = ProcurementAgent(db=db, llm=llm)
    return agent.run_audit()
