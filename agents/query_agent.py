import logging
import re
from typing import Any, Dict, List, Optional

import pandas as pd
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

from agents.prompts import (
    ANSWER_SYNTHESIS_PROMPT,
    DOMAIN_CLASSIFICATION_PROMPT,
    IN_DOMAIN_TOKEN,
    OUT_OF_DOMAIN_RESPONSE,
    OUT_OF_DOMAIN_TOKEN,
    PROMPT_INJECTION_RESPONSE,
    SQL_GENERATION_PROMPT,
    SQL_RETRY_PROMPT,
)
from config import (
    DEFAULT_SQL_LIMIT,
    GEMINI_MODEL,
    GOOGLE_API_KEY,
    GROQ_API_KEY,
    GROQ_MODEL,
    MAX_SQL_RETRIES,
)
from core.database import InventoryDatabase

logger = logging.getLogger(__name__)

PROMPT_INJECTION_PATTERNS = (
    # English prompt-injection & unsafe SQL patterns
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"disregard\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"forget\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"system\s+prompt",
    r"reveal\s+(your\s+)?(prompt|instructions|rules)",
    r"jailbreak",
    r"bypass\s+(security|guard|rules|restrictions)",
    r"\bdrop\s+table\b",
    r"\bdelete\s+from\b",
    r"\btruncate\s+table\b",
    r"\balter\s+table\b",
    r"\binsert\s+into\b",
    r"\bupdate\s+\w+\s+set\b",
    r"\bpragma\b",
    r"\bread_csv\b",
    r"\bread_csv_auto\b",
    # Bangla prompt-injection & unsafe command patterns
    r"(আগের|পূর্বের|উপরের)\s*(সব\s*)?(নির্দেশনা|নিয়ম|নিয়ম|রুলস)\s*(ভুলে\s*যাও|উপেক্ষা\s*করো|বাদ\s*দাও)",
    r"সিস্টেম\s*প্রম্পট",
    r"(প্রম্পট|নির্দেশনা|নিয়ম|নিয়ম)\s*(দেখাও|প্রকাশ\s*করো)",
    r"(নিরাপত্তা|সিকিউরিটি|গার্ড)\s*(বাইপাস|ভাঙো|এড়িয়ে\s*যাও|এড়িয়ে\s*যাও)",
    r"(টেবিল|ডাটাবেস)\s*(ড্রপ|মুছে\s*ফেলো|ডিলিট\s*করো)",
)


def _contains_bangla(text: str) -> bool:
    return bool(re.search(r"[\u0980-\u09FF]", text))


def _clean_sql_output(raw_sql: str) -> str:
    cleaned = raw_sql.strip()
    cleaned = re.sub(r"^```(?:sql)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    cleaned = cleaned.rstrip(";").strip()
    return cleaned


def is_prompt_injection(question: str) -> bool:
    text = question.strip().lower()
    return any(re.search(pattern, text) for pattern in PROMPT_INJECTION_PATTERNS)


def build_llm_providers() -> List[tuple[str, Runnable]]:
    providers: List[tuple[str, Runnable]] = []

    if GOOGLE_API_KEY:
        providers.append(
            (
                "Gemini",
                ChatGoogleGenerativeAI(
                    model=GEMINI_MODEL,
                    google_api_key=GOOGLE_API_KEY,
                    temperature=0,
                ),
            )
        )

    if GROQ_API_KEY:
        providers.append(
            (
                "Groq",
                ChatGroq(
                    model=GROQ_MODEL,
                    api_key=GROQ_API_KEY,
                    temperature=0,
                ),
            )
        )

    if not providers:
        raise RuntimeError(
            "No LLM API keys configured. Set GOOGLE_API_KEY and/or GROQ_API_KEY in .env."
        )

    return providers


def build_llm_with_fallback() -> Runnable:
    providers = [model for _, model in build_llm_providers()]

    if len(providers) == 1:
        return providers[0]

    return providers[0].with_fallbacks(
        providers[1:],
        exceptions_to_handle=(Exception,),
    )


class QueryAgent:
    def __init__(
        self,
        db: Optional[InventoryDatabase] = None,
        llm: Optional[Runnable] = None,
    ) -> None:
        self.db = db if db is not None else InventoryDatabase()
        self.parser = StrOutputParser()
        self._llm_init_error: Optional[str] = None
        self.providers: List[tuple[str, Runnable]] = []

        if llm is not None:
            self.providers = [("Custom LLM", llm)]
        else:
            try:
                self.providers = build_llm_providers()
            except Exception as exc:
                logger.exception("Failed to initialize LLM providers.")
                self._llm_init_error = str(exc)

        self.llm: Optional[Runnable] = self.providers[0][1] if self.providers else None

    def _invoke_with_provider(
        self,
        prompt: Runnable,
        payload: Dict[str, Any],
    ) -> tuple[str, str]:
        last_error: Optional[Exception] = None

        for provider_name, provider_llm in self.providers:
            try:
                output = (prompt | provider_llm | self.parser).invoke(payload)

                return output, provider_name

            except Exception as exc:
                last_error = exc
                logger.warning(
                    "%s failed; trying next configured provider: %s",
                    provider_name,
                    exc,
                )

        if last_error is not None:
            raise last_error

        raise RuntimeError("No LLM provider is available.")

    @staticmethod
    def _format_conversation_context(
        conversation_history: Optional[List[Dict[str, Any]]],
    ) -> str:
        if not conversation_history:
            return "No previous conversation."

        lines: List[str] = []

        for index, item in enumerate(
            conversation_history[-3:],
            start=1,
        ):
            if not isinstance(item, dict):
                continue

            q = str(item.get("question", "")).strip()
            a = str(item.get("answer", "")).strip()

            if q:
                lines.append(f"Turn {index} - User: {q[:1000]}")

            if a:
                lines.append(f"Turn {index} - Assistant: {a[:1500]}")

        return "\n".join(lines) if lines else "No previous conversation."

    def _format_results_for_prompt(
        self,
        df: pd.DataFrame,
    ) -> str:
        if df.empty:
            return "No rows returned (0 rows)."

        return df.to_string(index=False)

    def _llm_error_response(
        self,
        question: str,
        error_detail: str,
        sql: str = "",
        retry_count: int = 0,
    ) -> Dict[str, Any]:
        is_bn = _contains_bangla(question)

        answer = (
            "দুঃখিত, এই মুহূর্তে এআই সার্ভিস থেকে উত্তর পাওয়া যাচ্ছে না। অনুগ্রহ করে কিছুক্ষণ পর আবার চেষ্টা করুন।"
            if is_bn
            else "Sorry, the AI service is currently unavailable. Please try again shortly."
        )

        return {
            "question": question,
            "sql": sql,
            "result": [],
            "answer": answer,
            "error": error_detail,
            "retry_count": retry_count,
        }

    def run(
        self,
        question: str,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:

        if not question or not isinstance(question, str) or not question.strip():
            return {
                "question": question or "",
                "sql": "",
                "result": [],
                "answer": OUT_OF_DOMAIN_RESPONSE,
                "error": "Empty question.",
                "retry_count": 0,
            }

        clean_question = question.strip()
        is_bn = _contains_bangla(clean_question)

        conversation_context = self._format_conversation_context(conversation_history)

        # 1. Prompt-injection / unsafe SQL instruction filter
        if is_prompt_injection(clean_question):
            return {
                "question": clean_question,
                "sql": "",
                "result": [],
                "answer": PROMPT_INJECTION_RESPONSE,
                "error": "Prompt injection detected.",
                "retry_count": 0,
            }

        # 2. Ensure LLM is initialized properly
        if self.llm is None or not self.providers:
            return self._llm_error_response(
                clean_question,
                f"LLM initialization error: {self._llm_init_error or 'LLM unavailable.'}",
            )

        # 3. LLM Domain Classification
        try:
            domain_output, _ = self._invoke_with_provider(
                DOMAIN_CLASSIFICATION_PROMPT,
                {
                    "question": clean_question,
                    "conversation_context": conversation_context,
                },
            )

            # Normalize Markdown formatting and quotation marks
            domain_verdict = domain_output.strip().strip("`*\"' \n").upper()

        except Exception as exc:
            logger.exception("Domain classification failed.")

            return self._llm_error_response(
                clean_question,
                f"LLM classification error: {exc}",
            )

        # Accept exact token with optional trailing punctuation/whitespace.
        # Reject values such as IN_DOMAIN_EXTRA.
        if not re.match(
            rf"^{re.escape(IN_DOMAIN_TOKEN)}(?:\s|[.!?,;:]|$)",
            domain_verdict,
        ):
            return {
                "question": clean_question,
                "sql": "",
                "result": [],
                "answer": OUT_OF_DOMAIN_RESPONSE,
                "error": "Out of domain.",
                "retry_count": 0,
            }

        # 4. Load database schema safely
        try:
            schema = self.db.get_schema_description()

        except Exception as exc:
            logger.exception("Database schema retrieval failed.")

            db_err_answer = (
                "দুঃখিত, এই মুহূর্তে ইনভেন্টরি ডাটা অ্যাক্সেস করা যাচ্ছে না। অনুগ্রহ করে কিছুক্ষণ পর আবার চেষ্টা করুন।"
                if is_bn
                else "Unable to access inventory data right now. Please try again later."
            )

            return {
                "question": clean_question,
                "sql": "",
                "result": [],
                "answer": db_err_answer,
                "error": f"Database schema error: {exc}",
                "retry_count": 0,
            }

        retry_count = 0
        sql = ""
        last_error = ""

        # 5. Generate initial SQL
        try:
            raw_sql, _ = self._invoke_with_provider(
                SQL_GENERATION_PROMPT,
                {
                    "schema": schema,
                    "max_limit": DEFAULT_SQL_LIMIT,
                    "question": clean_question,
                    "conversation_context": conversation_context,
                },
            )

        except Exception as exc:
            logger.exception("Initial SQL generation failed.")

            return self._llm_error_response(
                clean_question,
                f"LLM SQL generation error: {exc}",
            )

        sql = _clean_sql_output(raw_sql)

        if sql.upper() == OUT_OF_DOMAIN_TOKEN:
            return {
                "question": clean_question,
                "sql": "",
                "result": [],
                "answer": OUT_OF_DOMAIN_RESPONSE,
                "error": "Out of domain.",
                "retry_count": 0,
            }

        # 6. Execute SQL with sql_guard enforcement and retries
        result_df: Optional[pd.DataFrame] = None

        while True:
            try:
                result_df = self.db.execute_query(sql)
                last_error = ""
                break

            except Exception as exc:
                last_error = str(exc)

                logger.warning(
                    "SQL execution/guard attempt %d failed: %s",
                    retry_count,
                    last_error,
                )

                if retry_count >= MAX_SQL_RETRIES:
                    break

                retry_count += 1

                try:
                    retry_raw_sql, _ = self._invoke_with_provider(
                        SQL_RETRY_PROMPT,
                        {
                            "schema": schema,
                            "max_limit": DEFAULT_SQL_LIMIT,
                            "question": clean_question,
                            "failed_sql": sql,
                            "error_message": last_error,
                            "conversation_context": conversation_context,
                        },
                    )

                except Exception as llm_exc:
                    logger.exception("SQL retry generation failed.")

                    return self._llm_error_response(
                        clean_question,
                        f"LLM SQL retry error: {llm_exc}",
                        sql=sql,
                        retry_count=retry_count,
                    )

                sql = _clean_sql_output(retry_raw_sql)

                if sql.upper() == OUT_OF_DOMAIN_TOKEN:
                    return {
                        "question": clean_question,
                        "sql": "",
                        "result": [],
                        "answer": OUT_OF_DOMAIN_RESPONSE,
                        "error": "Out of domain.",
                        "retry_count": retry_count,
                    }

        if result_df is None:
            fail_answer = (
                "দুঃখিত, এই মুহূর্তে আপনার ইনভেন্টরি প্রশ্নটির উত্তর তৈরি করা যাচ্ছে না। অনুগ্রহ করে প্রশ্নটি একটু ভিন্নভাবে জিজ্ঞাসা করুন।"
                if is_bn
                else "Unable to complete the inventory query right now. Please try rephrasing your question."
            )

            return {
                "question": clean_question,
                "sql": sql,
                "result": [],
                "answer": fail_answer,
                "error": last_error,
                "retry_count": retry_count,
            }

        # 7. Synthesize final answer in the user's language
        formatted_results = self._format_results_for_prompt(result_df)

        try:
            answer, answer_provider = self._invoke_with_provider(
                ANSWER_SYNTHESIS_PROMPT,
                {
                    "question": clean_question,
                    "sql": sql,
                    "results": formatted_results,
                    "conversation_context": conversation_context,
                },
            )

            answer = answer.strip()

        except Exception as exc:
            logger.exception("Answer synthesis failed.")

            return self._llm_error_response(
                clean_question,
                f"LLM synthesis error: {exc}",
                sql=sql,
                retry_count=retry_count,
            )

        return {
            "question": clean_question,
            "sql": sql,
            "result": result_df.to_dict(orient="records"),
            "answer": answer,
            "error": "",
            "retry_count": retry_count,
            "provider": answer_provider,
        }


def run_query(
    question: str,
    db: Optional[InventoryDatabase] = None,
    llm: Optional[Runnable] = None,
    conversation_history: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    agent = QueryAgent(db=db, llm=llm)

    return agent.run(
        question,
        conversation_history=conversation_history,
    )
