# StockSense: AI Inventory Management with LangGraph

StockSense is a **multi-agent inventory assistant** built with **LangGraph** and **LangChain**. Ask questions about products, stock, suppliers and sales in English or Bangla, and let a restock agent draft supplier purchase orders that wait for manager approval before anything is finalized.

Live Demo: [https://stocksenseinventory.streamlit.app/](https://stocksenseinventory.streamlit.app/)
## Interface

<table>
  <tr>
    <td align="center"><img src="screenshots/dashboard.png" width="430"><br><b>Dashboard</b><br>KPIs and charts</td>
    <td align="center"><img src="screenshots/database.png" width="430"><br><b>Database Viewer</b><br>Products, suppliers, sales</td>
  </tr>
  <tr>
    <td align="center"><img src="screenshots/addData.png" width="430"><br><b>Add or Edit Data</b><br>Forms and editable tables</td>
    <td align="center"><img src="screenshots/chat.png" width="430"><br><b>Query Assistant</b><br>Ask in English or Bangla</td>
  </tr>
  <tr>
    <td align="center"><img src="screenshots/restock1.png" width="430"><br><b>Restock Agent</b><br>Run a stock audit</td>
    <td align="center"><img src="screenshots/restock2.png" width="430"><br><b>Approval Gate</b><br>Review drafts, approve or reject</td>
  </tr>
</table>

## Key Features

- **Multi-agent workflow.** A LangGraph router sends each request to a text-to-SQL query agent or a procurement agent.
- **Chat in English or Bangla.** Quick-question buttons and short conversation history for follow-ups.
- **Safe SQL.** Only a single `SELECT` on the three allowed tables passes validation, and DuckDB runs with external file access disabled.
- **Human approval.** The restock flow pauses at an approval gate until a manager approves or rejects the orders.
- **Verified emails.** Every number in an LLM-written supplier email is checked against the real data, with a template email as fallback.
- **Dashboard and data editing.** KPIs, charts, and validated forms and editable tables to add, edit and delete products, suppliers and sales. Suppliers cannot be deleted, and a product that still has sales records is protected from deletion.
- **Provider fallback.** Gemini first, with Groq as fallback.

## Multi-Agent Design

| Agent | Role | Output |
|---|---|---|
| **Query agent** | Turns a natural-language question into validated SQL, retries on errors, and writes the final answer | Answer, SQL and result rows |
| **Procurement agent** | Audits low-stock products, calculates order quantities, drafts purchase order emails | Draft orders waiting for approval |

A LangGraph `StateGraph` connects them with a shared state:

1. A **router node** decides which agent handles the request and blocks empty or unsafe input early.
2. The **query node** runs the query agent and ends the flow.
3. The **procurement node** runs the procurement agent and passes the drafts to a **human approval node**, which pauses with `interrupt()` until a manager decides.

## How It Works

### Chat

1. **Route.** The router rejects empty questions and prompt-injection attempts before any LLM call.
2. **Classify.** The query agent asks the LLM whether the question is about inventory. Anything else ends with a clear message.
3. **Generate.** A LangChain prompt turns the question, and recent chat history, into SQL.
4. **Validate.** `sqlglot` parses the SQL. Only a single `SELECT` on the three allowed tables passes. Table functions and unsafe functions are blocked, and a `LIMIT` is added automatically.
5. **Execute.** The query runs in DuckDB with external file access disabled.
6. **Retry.** If the query fails, a retry prompt fixes the SQL using the error message.
7. **Answer.** The LLM writes the final answer from the returned rows.

### Restock

1. **Audit.** Products below their minimum threshold are found and joined with their suppliers.
2. **Calculate.** Order quantity is `min_threshold x 2 - current stock`, and estimated cost is quantity times unit price.
3. **Draft.** The LLM writes one purchase order email per order, and each number is verified.
4. **Approve.** `interrupt()` pauses the graph. The manager approves or rejects, and `Command(resume=...)` continues the workflow.

## Tech Stack

| Area | Tools |
|---|---|
| Interface | Streamlit, Plotly |
| Workflow | LangGraph (`StateGraph`, conditional edges, `interrupt`, `MemorySaver`) |
| LLM layer | LangChain (`ChatPromptTemplate`, `StrOutputParser`, `with_fallbacks`) |
| LLMs | Gemini (`gemini-3.5-flash-lite`), Groq (`llama-3.3-70b-versatile`) as fallback |
| Query engine | DuckDB |
| SQL validation | sqlglot |
| Data handling | Pandas, Pydantic |
| Configuration | python-dotenv |
| Testing | Pytest (24 tests) |

## Project Structure

```
app.py              Streamlit entry point
config.py           Settings and environment variables
requirements.txt    Python dependencies
agents/             Query agent, procurement agent, prompts
graph/              LangGraph state, nodes, workflow
core/               Data loader, DuckDB, SQL guard
ui/                 Dashboard, database viewer, data editor, chat, restock
data/               products.csv, sales.csv, suppliers.csv
tests/              Unit tests
screenshots/        Images used in this README
```

## Setup

1. Clone the repository and create a virtual environment.

   ```bash
   python -m venv .venv
   .venv\Scripts\activate        # Windows
   source .venv/bin/activate     # macOS / Linux
   ```

2. Install the dependencies.

   ```bash
   pip install -r requirements.txt
   ```

3. Create a `.env` file in the project root.

   ```
   GOOGLE_API_KEY=your_google_api_key
   GROQ_API_KEY=your_groq_api_key
   ```

   Optional: `GEMINI_MODEL`, `GROQ_MODEL`

4. Run the app.

   ```bash
   streamlit run app.py
   ```

## Tests

```bash
pytest
```

## Limitations

- **Decisions are not applied.** Approving or rejecting an order records the decision only. Emails are drafted, not sent, and stock levels are not updated.
- **In-memory approval state.** Pending approvals live in `MemorySaver` and are lost when the app restarts.
- **Single-user demo.** CSV files are shared and not locked, so the app is not built for concurrent users.
- **CSV storage.** Data is stored in CSV files and is loaded into DuckDB for querying.
- **Three tables.** Questions are limited to products, suppliers and sales.
- **Free-tier rate limits.** If a provider's quota is reached, the app falls back to the next provider.
