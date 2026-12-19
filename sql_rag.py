"""Component 4 - SQL RAG over mediassist.db

sql_rag_chain(question) does 3 explicit steps:
  1. LLM turns the question into SQL
  2. we clean the LLM output so only the SQL statement is left
  3. we run the SQL (with one auto-fix retry), then the LLM turns the result into a plain answer

Only billing_executive and admin may use it (checked in chat.py).
"""
import re
import sqlite3
from datetime import date
from config import (
    DB_PATH,
    SQL_ALLOWED_ROLES,
    MAX_ROWS,
    FORBIDDEN_SQL_KEYWORDS,
)
from langchain_core.prompts import ChatPromptTemplate

from models import llm

class NoSQLFound(ValueError):
    """LLM replied with text instead of a SELECT query."""
    
# ---------- database helpers ----------
def connect_read_only():
    con = sqlite3.connect(
        DB_PATH.resolve().as_uri() + "?mode=ro",
        uri=True,
    )
    con.execute("PRAGMA query_only = ON")
    return con


def get_schema() -> str:
    """Table definitions + 3 sample rows each (so the LLM sees real values/date formats)."""
    con = connect_read_only()
    try:
        tables = con.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()

        parts = []
        for name, create_sql in tables:
            rows = con.execute(f'SELECT * FROM "{name}" LIMIT 3').fetchall()
            sample = "\n".join(str(r) for r in rows) or "(no rows)"
            parts.append(f"{create_sql}\n-- sample rows:\n{sample}")
    finally:
        con.close()
    return "\n\n".join(parts)


# ---------- step 1: question -> SQL ----------
SQL_PROMPT = ChatPromptTemplate.from_template("""
You write SQLite queries.

Database schema:
{schema}

Rules:
- Generate ONE read-only SQL query that answers the question.
- Use only the tables and columns provided in the schema.
- Generate syntactically correct, executable SQLite SQL.
- Follow SQLite syntax and rules for all SQL operations and clauses.
- Today's date is {today}. For relative dates, use appropriate SQLite date functions.
- Return only the SQL query. No explanation.
- If the question cannot be answered from the schema (the data or columns do not
  exist), return exactly: I can't answer that from the database. It doesn't contain that information.

Question: {question}

SQL:
""")

CANT_ANSWER = "I can't answer that from the database. It doesn't contain that information."
FAILED = ("Sorry, I couldn't get a reliable answer from the database for that question. "
          "Try rephrasing it.")
def generate_sql(question: str, schema: str) -> str:
    chain = SQL_PROMPT | llm
    result = chain.invoke({
        "schema": schema,
        "today": date.today().isoformat(),
        "question": question,
    })
    return result.content


# ---------- step 2: clean + validate the LLM output ----------
def validate_sql(sql: str) -> None:
    """Raise ValueError if the query is not a single safe read-only statement."""
    if not re.match(r"^\s*(select|with)\b", sql, re.IGNORECASE):
        raise ValueError(f"Query must start with SELECT or WITH: {sql}")

    words = set(re.findall(r"[a-z_]+", sql.lower()))
    bad = words.intersection(FORBIDDEN_SQL_KEYWORDS)
    if bad:
        raise ValueError(f"Query not allowed (contains {bad}): {sql}")


def clean_sql(raw: str) -> str:
    text = raw.strip()

    fenced = re.search(r"```(?:sql|sqlite)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1)

    start = re.search(r"\b(select|with)\b", text, re.IGNORECASE)
    if not start:
        raise NoSQLFound(f"No SELECT query found in LLM output: {raw!r}")   # <-- not ValueError
    text = text[start.start():]

    text = text.split(";")[0].strip()
    validate_sql(text)
    return text


# ---------- step 3: run SQL (with one retry), then explain the result ----------
ANSWER_PROMPT = ChatPromptTemplate.from_template("""
Answer the question using ONLY the query result below.
If the result is empty, say that no matching records were found.
Do not invent numbers.

Question: {question}

SQL used:
{sql}

Result (columns: {columns}):
{rows}

Answer:
""")

SQL_FIX_PROMPT = ChatPromptTemplate.from_template("""
You are an expert SQLite developer.

The following SQL query generated an execution error.

Original question:
{question}

SQL query:
{sql}

SQLite error:
{error}

Correct the SQL query so that it answers the original question
and executes successfully in SQLite.

Use only the provided schema:
{schema}

Return only the corrected SQL query. No explanation.
""")


def run_sql(sql: str):
    con = connect_read_only()
    try:
        cursor = con.execute(sql)
        columns = [c[0] for c in cursor.description]
        rows = cursor.fetchmany(MAX_ROWS)
        return columns, rows
    finally:
        con.close()


MAX_RETRIES = 3   # fix attempts after the first try (so up to 4 runs in total)


def sql_rag_chain(question: str) -> dict:
    schema = get_schema()

    raw = generate_sql(question, schema)
    print("1. LLM output:", raw)

    sql = None
    last_error = None
    result = None

    for attempt in range(MAX_RETRIES + 1):
        try:
            sql = clean_sql(raw)
            print(f"2. Clean SQL (attempt {attempt + 1}):", sql)
            result = run_sql(sql)
            break

        except NoSQLFound as e:
            if attempt == 0:
                # first reply was a refusal: off-topic question, do not retry
                return {"answer": CANT_ANSWER, "sql": None, "error": None}
            # the fixer gave up on a retry
            return {"answer": FAILED, "sql": sql, "error": str(e)}

        except (sqlite3.Error, ValueError) as e:
            last_error = e
            print(f"Attempt {attempt + 1} failed:", e)

            if attempt == MAX_RETRIES:
                break

            print("Asking LLM to correct the SQL...")
            raw = (SQL_FIX_PROMPT | llm).invoke({
                "question": question,
                "sql": sql or raw,
                "error": str(e),
                "schema": schema,
            }).content

    if result is None:
        return {"answer": FAILED, "sql": sql, "error": str(last_error)}

    columns, rows = result

    # safety nets: constant queries like SELECT 0, or the UNANSWERABLE sentinel
    no_table = not re.search(r"\bfrom\b", sql, re.IGNORECASE)
    said_unanswerable = columns == ["error"] and rows and rows[0][0] == "UNANSWERABLE"
    if said_unanswerable or no_table:
        return {"answer": CANT_ANSWER, "sql": sql, "error": None}

    print("3. Rows      :", len(rows))
    rows_text = "\n".join(str(r) for r in rows) or "(no rows)"

    answer_text = (ANSWER_PROMPT | llm).invoke({
        "question": question,
        "sql": sql,
        "columns": ", ".join(columns),
        "rows": rows_text,
    }).content

    return {"answer": answer_text, "sql": sql, "error": None}

# ---------- routing: does this question need the database? ----------
ROUTER_PROMPT = ChatPromptTemplate.from_template("""
Decide where the answer to the question lives.

Database tables:
{tables}

- Reply SQL if it asks for counts, totals, lists or statistics about records in the database tables.
- Reply DOCS if it asks about policies, procedures, protocols, guidelines or how to do something.

Question: {question}

Reply with one word (SQL or DOCS):
""")


def needs_sql(question: str) -> bool:
    con = connect_read_only()
    try:
        tables = ", ".join(
            r[0] for r in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            )
        )
    finally:
        con.close()
    reply = (ROUTER_PROMPT | llm).invoke({"tables": tables, "question": question}).content
    return reply.strip().upper() == "SQL"


if __name__ == "__main__":
    question = "teach me sql"
    response = sql_rag_chain(question)
    print(response["answer"])
    print(response["sql"])

# if __name__ == "__main__":
#     a = get_schema()
#     print(a)