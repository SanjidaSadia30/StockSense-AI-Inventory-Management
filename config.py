import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

PRODUCTS_CSV = DATA_DIR / "products.csv"
SUPPLIERS_CSV = DATA_DIR / "suppliers.csv"
SALES_CSV = DATA_DIR / "sales.csv"

ALLOWED_TABLES = ("products", "sales", "suppliers")
DEFAULT_SQL_LIMIT = 50
MAX_SQL_RETRIES = 2
REORDER_MULTIPLIER = 2

# 1. Primary LLM (Gemini)
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
# 2. Fallback LLM (Groq)
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
