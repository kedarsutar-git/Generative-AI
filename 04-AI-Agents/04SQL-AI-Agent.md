# 🗄️ Build a SQL AI Agent with LangChain, Groq & OpenAI (AI Task Manager App)

---

## 📑 Contents

1. [Executive Overview & Architecture Flow](#1-executive-overview--architecture-flow)
2. [Environment Setup & Database Schema](#2-environment-setup--database-schema)
3. [The 4 Core Agent Building Blocks](#3-the-4-core-agent-building-blocks)
4. [CLI Agent Implementation](#4-cli-agent-implementation)
5. [Upgrading from CLI to Streamlit Web UI](#5-upgrading-from-cli-to-streamlit-web-ui)
6. [Complete, Annotated Final Code (`4_sql_agent.py`)](#6-complete-annotated-final-code-4_sql_agentpy)
7. [Intent-to-SQL Examples & Pitfalls](#7-intent-to-sql-examples--pitfalls)

---

## 1. Executive Overview & Architecture Flow

### What is being built

An **AI Task Manager**: you manage tasks in **plain English** ("I am watching a movie", "delete my completed tasks") and an **LLM agent** turns each message into **SQL** against a **SQLite** database. It runs first as a **CLI** chatbot, then as a **Streamlit** web app.

### Why SQL agents work

| Reason | Explanation |
|--------|-------------|
| **SQL is a structured, well-known language** | LLMs are good at writing it from natural language |
| **The schema is a contract** | Tables and columns tell the model exactly what exists |
| **Tools give hands** | The agent can list tables, read schemas, check and run queries |
| **Feedback loop** | If a query errors, the error text goes back to the model and it fixes the query (ReAct loop) |
| **Memory** | Follow-ups like "mark it as done" work because the conversation is stored |

### End-to-end flow

```
User prompt
   → Streamlit UI (st.chat_input)
   → LangChain agent (create_agent)
        ├── Groq LLM (ChatGroq)      reasons and writes SQL
        ├── SQL Toolkit (4 tools)    list tables · schema · check query · run query
        └── Memory (InMemorySaver)   thread_id keeps the conversation
   → SQLite DB (tasks.db)
   → Structured Markdown table response
```

```mermaid
flowchart TD
    U["👤 User: 'I am watching movie'"] --> UI["Streamlit UI<br/>st.chat_input"]
    UI --> AG["LangChain agent<br/>create_agent"]
    subgraph BRAIN["Agent building blocks"]
        LLM["Groq LLM<br/>(ChatGroq)"]
        TK["SQL Toolkit<br/>list_tables · schema · query_checker · query"]
        MEM["Memory<br/>InMemorySaver + thread_id"]
        SP["System prompt<br/>(rules + schema)"]
    end
    AG <--> LLM
    AG <--> TK
    AG <--> MEM
    SP --> AG
    TK <--> DB[("SQLite<br/>tasks.db")]
    AG --> R["📊 Markdown table response"]
    R --> UI
```

---

## 2. Environment Setup & Database Schema

### 2.1 Packages

```bash
pip install python-dotenv langchain langchain-groq langchain-community langgraph streamlit
```

| Package | Used for |
|---------|----------|
| `python-dotenv` | Load `GROQ_API_KEY` from `.env` |
| `langchain-groq` | `ChatGroq`, the LLM |
| `langchain-community` | `SQLDatabase`, `SQLDatabaseToolkit` |
| `langchain` | `create_agent` |
| `langgraph` | `InMemorySaver` (memory) |
| `streamlit` | Web UI |

> `SQLDatabase` uses **SQLAlchemy** under the hood. It is normally installed as a dependency of `langchain-community`; if you get an import error, run `pip install sqlalchemy`.

### 2.2 `.env`

```
GROQ_API_KEY=your_groq_key_here
```

If you also use an OpenAI key in this lecture, add `OPENAI_API_KEY` too. ⚠️ **Verify:** whether the lecture actually calls OpenAI directly, or only uses an OpenAI-family model hosted on Groq.

### 2.3 Exact imports

```python
import streamlit as st
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()
```

⚠️ **Verify:** the exact import path for `SQLDatabaseToolkit`. `langchain_community.agent_toolkits` is the usual one; the repo may import it from `langchain_community.agent_toolkits.sql.toolkit`.

### 2.4 SQLite connection

```python
db = SQLDatabase.from_uri("sqlite:///tasks.db")      # creates tasks.db if it doesn't exist
```

⚠️ **Verify:** the database file name (`tasks.db` is assumed).

### 2.5 Schema

```sql
CREATE TABLE IF NOT EXISTS tasks (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    title       TEXT NOT NULL,
    description TEXT,
    status      TEXT NOT NULL DEFAULT 'pending'
                CHECK (status IN ('pending', 'in-progress', 'completed')),
    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

| Column | Purpose |
|--------|---------|
| `id` | Unique task number, auto-generated |
| `title` | Short task name |
| `description` | Optional details |
| `status` | Restricted by a **`CHECK`** constraint and given a **`DEFAULT`** |
| `created_at` | Auto-filled with the **current timestamp** via `DEFAULT CURRENT_TIMESTAMP` |

⚠️ **Verify:** the table name (`tasks`), the allowed status values (the lecture mentions *in-progress* and *completed*; `pending` as the default is assumed), and whether `AUTOINCREMENT` is used.

**Why `CHECK` + `DEFAULT` matter:** the database itself rejects invalid statuses, so even if the LLM makes a mistake, bad data can't be written. `DEFAULT` means the agent doesn't need to supply a status or timestamp on insert.

### 2.6 Create the table from Python

```python
db.run("""CREATE TABLE IF NOT EXISTS tasks (...)""")        # use the schema from 2.5
```

⚠️ **Verify:** whether the lecture creates the table with `db.run(...)`, with the `sqlite3` module, or from a DB tool.

### 2.7 Inspect the `.db` file in VS Code

1. Install a **SQLite viewer extension** from the VS Code Extensions panel (search "SQLite").
2. Click `tasks.db` in the Explorer. The extension opens the tables.
3. Open the `tasks` table to see rows update live as the agent works.

⚠️ **Verify:** which extension is shown in the video.

---

## 3. The 4 Core Agent Building Blocks

```mermaid
flowchart LR
    A["Agent = LLM + Tools + Memory + System prompt"]
```

### 3.1 LLM: `ChatGroq`

```python
llm = ChatGroq(model="openai/gpt-oss-20b")
```

- **Groq** provides very fast inference for open models.
- ⚠️ **Verify the model string.** `openai/gpt-oss-20b` is the Groq model used in the earlier Google Search agent lecture; this lecture's title says "Groq & OpenAI", so it is likely an OpenAI open-weight model **hosted on Groq**. Confirm in the repo.
- The model must support **tool calling**, since the agent works by calling tools.

### 3.2 Tools: `SQLDatabaseToolkit`

```python
toolkit = SQLDatabaseToolkit(db=db, llm=llm)
tools = toolkit.get_tools()
```

`get_tools()` returns **4 prebuilt tools**:

| Tool | What it does |
|------|--------------|
| **`sql_db_list_tables`** | Lists the tables in the database |
| **`sql_db_schema`** | Returns the schema (columns, types) and sample rows for given tables |
| **`sql_db_query_checker`** | Uses the LLM to **double-check a SQL query** for mistakes before it runs |
| **`sql_db_query`** | **Executes** the SQL query and returns the result (or an error message) |

> The lecture refers to these as `db_query`, `db_schema`, `list_tables` and `db_query_checker`. In LangChain they appear with an `sql_db_` prefix.

#### Why the query checker runs *before* execution

```mermaid
flowchart LR
    A["LLM writes SQL"] --> B["sql_db_query_checker<br/>review the query"] --> C{"Looks correct?"}
    C -->|"fix issues"| A
    C -->|"OK"| D["sql_db_query<br/>runs it"] --> E[("DB")]
```

- **Running a bad query can do damage.** This agent can `INSERT`, `UPDATE` and `DELETE`, and a wrong `WHERE` clause could change or delete the wrong rows. You can't undo that after execution.
- The checker catches typical LLM mistakes first: wrong quoting, wrong column names, bad joins, missing `WHERE`.
- It **saves failed round trips**: one correction before running is cheaper than an error, a retry and another model call.
- It is itself an **LLM call**, so it adds a little latency and cost.

#### Typical tool order

```
list_tables → schema → (write SQL) → query_checker → query
```

In this lecture the schema is also placed in the system prompt (3.4), so the agent can often skip the first two steps.

### 3.3 Memory: `InMemorySaver`

```python
memory = InMemorySaver()
```

- Stores the conversation **in RAM** so follow-ups work ("mark **it** completed").
- It is attached to the agent as `checkpointer=memory`.
- Each conversation is identified by a **`thread_id`** in the **`configurable`** part of the config:

```python
config = {"configurable": {"thread_id": "1"}}      # ⚠️ Verify the thread_id value
agent.invoke({"messages": [...]}, config)
```

| Same `thread_id` | Different `thread_id` |
|------------------|-----------------------|
| History is loaded and continues | Fresh conversation, no context |

(See the earlier lecture on agent memory for details.)

### 3.4 System prompt engineering

The system prompt tells the agent **how to behave**. Rules enforced in this lecture:

| # | Rule | Why |
|---|------|-----|
| 1 | **Limit results to 10 rows** (`LIMIT 10` unless asked otherwise) | Keeps output readable and cheap |
| 2 | **`ORDER BY created_at DESC`** | Newest tasks first |
| 3 | **Re-verify Create / Update / Delete with a `SELECT`** | Confirms the change really happened before telling the user |
| 4 | **Format task lists as Markdown tables** | Clean display in the chat UI |
| 5 | **Inject the table schema** into the prompt | The model knows the exact table and columns without extra tool calls |

```python
SYSTEM_PROMPT = f"""
You are an AI task manager that works with a SQLite database.

Rules:
- Never return more than 10 rows. Use LIMIT 10 unless the user asks otherwise.
- Always ORDER BY created_at DESC when listing tasks.
- After any INSERT, UPDATE or DELETE, run a SELECT to verify the change, then report the result.
- Show lists of tasks as a Markdown table.

Database schema:
{SCHEMA}
"""
```

⚠️ **Verify:** the exact wording and any extra rules in the video. The structure above follows the five rules from the lecture outline.

```mermaid
flowchart LR
    R1["Row limit 10"] --> SP["System prompt"]
    R2["ORDER BY created_at DESC"] --> SP
    R3["Verify CUD with SELECT"] --> SP
    R4["Markdown tables"] --> SP
    R5["Schema injected"] --> SP
    SP --> AG["Agent behaviour"]
```

---

## 4. CLI Agent Implementation

```python
llm = ChatGroq(model="openai/gpt-oss-20b")
toolkit = SQLDatabaseToolkit(db=db, llm=llm)

agent = create_agent(
    model=llm,
    tools=toolkit.get_tools(),
    system_prompt=SYSTEM_PROMPT,
    checkpointer=InMemorySaver(),
)

config = {"configurable": {"thread_id": "1"}}

while True:
    query = input("You: ")
    if query.lower() == "quit":                      # ⚠️ Verify the exit word
        break

    response = agent.invoke(
        {"messages": [{"role": "user", "content": query}]},
        config,
    )
    print("AI:", response["messages"][-1].content)
```

### What each part does

| Piece | Purpose |
|-------|---------|
| `while True` | Keeps the test chat running until you exit |
| `agent.invoke(input, config)` | Runs the whole agent loop for one user message |
| Input dict | **`{"messages": [{"role": "user", "content": query}]}`** is the new message only |
| Config | **`{"configurable": {"thread_id": ...}}`** tells the memory which conversation to load |

### Why `response["messages"][-1].content`?

`response["messages"]` is the **full trace** of the run, not just the answer:

```
[ Human question,
  AI → tool call (list tables / schema),
  Tool result,
  AI → tool call (query checker),
  Tool result,
  AI → tool call (run query),
  Tool result,
  AI → tool call (verify SELECT),
  Tool result,
  AI → FINAL ANSWER ]          ← last element
```

- The **last message** is always the agent's **final reply** to the user.
- Everything before it is **intermediate steps** (tool calls and results).
- `.content` is the text of that message.

---

## 5. Upgrading from CLI to Streamlit Web UI

### The Streamlit rerun problem

> **Streamlit re-runs your entire script from top to bottom on every interaction**: each chat message, button click or widget change.

Two things break if you don't handle that:

| Problem | What goes wrong |
|---------|-----------------|
| **Agent recreated on every rerun** | A new `InMemorySaver()` each time means **memory is wiped**. The model also reconnects each run |
| **Chat history variable reset** | A plain Python list `messages = []` becomes empty on every rerun, so **old messages vanish from the screen** |

### The two fixes

| | **`@st.cache_resource` on `get_agent()`** | **`st.session_state.messages`** |
|---|------------------------------------------|----------------------------------|
| **Keeps alive** | The **agent** object and its **`InMemorySaver`** (the LLM's memory) | The **visible chat history** shown in the UI |
| **Solves** | Agent (and its memory) being recreated on each rerun | Chat bubbles disappearing on each rerun |
| **Lives** | Across reruns, **shared across all sessions** of the app | Per **browser session** |
| **Used for** | Expensive, unchanging objects: models, DB connections, agents | UI data that changes: the list of messages |
| **Without it** | Agent forgets the conversation | The screen shows only the latest exchange |

```mermaid
flowchart TD
    RR["Every user action → script reruns from the top"]
    RR --> A["get_agent()<br/>@st.cache_resource"]
    RR --> B["st.session_state.messages"]
    A --> A1["Agent + InMemorySaver<br/>created ONCE, reused ✅"]
    B --> B1["Chat history persists<br/>so the UI redraws it ✅"]
```

> 🔑 **Two memories, two jobs:** `InMemorySaver` is the **LLM's** memory (what the model sees). `st.session_state.messages` is the **UI's** memory (what the user sees).

### Streamlit components used

| Component | Role |
|-----------|------|
| `st.subheader("...")` | Page heading |
| `st.chat_input("...")` | Text box at the bottom; returns the typed text (or `None`) |
| `st.chat_message("user" / "assistant")` | Chat bubble container |
| `st.spinner("...")` | "Loading" indicator while the agent works |
| `st.markdown(...)` | Renders text, including Markdown tables |

---

## 6. Complete, Annotated Final Code (`4_sql_agent.py`)

> ⚠️ **Reconstructed from the lecture outline.** Compare it with the repo's `4_sql_agent.py` for exact strings (model, thread id, table name, status values, prompt wording).

```python
# 4_sql_agent.py
import streamlit as st
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()                                              # loads GROQ_API_KEY from .env

# ───────────────────────── DB ─────────────────────────
DB_URI = "sqlite:///tasks.db"                              # ⚠️ Verify file name

SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    title       TEXT NOT NULL,
    description TEXT,
    status      TEXT NOT NULL DEFAULT 'pending'
                CHECK (status IN ('pending', 'in-progress', 'completed')),
    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""                                                        # ⚠️ Verify table/status values

# ───────────────────── System prompt ──────────────────
SYSTEM_PROMPT = f"""
You are an AI task manager that works with a SQLite database.

Rules:
- Never return more than 10 rows. Use LIMIT 10 unless the user asks otherwise.
- Always ORDER BY created_at DESC when listing tasks.
- After any INSERT, UPDATE or DELETE, run a SELECT to verify the change, then report it.
- Show lists of tasks as a Markdown table.

Database schema:
{SCHEMA}
"""


# ──────────────── Agent (built once, cached) ───────────
@st.cache_resource                                         # survives Streamlit reruns
def get_agent():
    db = SQLDatabase.from_uri(DB_URI)                      # DB connection
    db.run(SCHEMA)                                         # create the table if missing

    llm = ChatGroq(model="openai/gpt-oss-20b")             # LLM  ⚠️ Verify model string

    toolkit = SQLDatabaseToolkit(db=db, llm=llm)           # Tools
    tools = toolkit.get_tools()                            # list_tables, schema, checker, query

    memory = InMemorySaver()                               # Memory (RAM)

    return create_agent(                                   # Agent = LLM + Tools + Memory + Prompt
        model=llm,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
        checkpointer=memory,
    )


agent = get_agent()
config = {"configurable": {"thread_id": "1"}}              # one conversation  ⚠️ Verify value

# ─────────────────────────── UI ────────────────────────
st.subheader("🗂️ AI Task Manager")

if "messages" not in st.session_state:                     # UI history survives reruns
    st.session_state.messages = []

for msg in st.session_state.messages:                      # redraw past messages
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if query := st.chat_input("Tell me about your tasks..."):
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = agent.invoke(
                {"messages": [{"role": "user", "content": query}]},
                config,
            )
            answer = response["messages"][-1].content      # final reply only
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
```

Run it:

```bash
streamlit run 4_sql_agent.py
```

### Section map

| Code section | Block |
|--------------|-------|
| `DB_URI`, `SCHEMA`, `db.run` | **DB** |
| `ChatGroq(...)` | **LLM** |
| `SQLDatabaseToolkit`, `get_tools()` | **Tools** |
| `InMemorySaver()` | **Memory** |
| `SYSTEM_PROMPT` | **System prompt** |
| `create_agent(...)` | **Agent** |
| `st.*` code | **UI** |

> **Extra Tip (beyond the lecture):** `@st.cache_resource` is shared across **all visitors** of the app, so a single hard-coded `thread_id` means everyone shares one conversation. For multiple users, generate a unique `thread_id` per browser session (e.g. store a UUID in `st.session_state`).

---

## 7. Intent-to-SQL Examples & Pitfalls

### Natural language → SQL

| User prompt | Agent intent | Example SQL (illustrative) |
|-------------|--------------|----------------------------|
| **"I am watching movie"** | Update the matching task to **in-progress** | `UPDATE tasks SET status='in-progress' WHERE title LIKE '%movie%';` |
| **"Just came back from movie"** | Update the matching task to **completed** | `UPDATE tasks SET status='completed' WHERE title LIKE '%movie%';` |
| **"Delete my completed tasks"** | Remove all rows with the completed status | `DELETE FROM tasks WHERE status='completed';` |
| *"Add a task to buy groceries"* (illustrative) | Insert a new task | `INSERT INTO tasks (title) VALUES ('Buy groceries');` |
| *"Show my tasks"* (illustrative) | List the newest 10 tasks | `SELECT * FROM tasks ORDER BY created_at DESC LIMIT 10;` |

> The first three prompts come from your lecture outline. The last two are **illustrative**, not confirmed from the video. The SQL is what the agent *might* generate; the exact query varies by run, and the prompts above the line are matched by meaning, not keywords.

```mermaid
sequenceDiagram
    participant U as User
    participant A as Agent
    participant T as SQL tools
    participant D as SQLite
    U->>A: "Just came back from movie"
    A->>T: query_checker (UPDATE ... completed)
    A->>T: query (run UPDATE)
    T->>D: UPDATE tasks ...
    A->>T: query (SELECT to verify)
    D-->>A: updated row
    A-->>U: "Done. Here is the updated task:" + Markdown table
```

### Pitfalls & security reminders

| ⚠️ Pitfall | Why it matters | Fix |
|-----------|----------------|-----|
| **Exposing `.env` / API keys** on a screen share or on GitHub | Anyone can use and bill your key | `.gitignore` the `.env`, never show it while recording, rotate a leaked key |
| **Ambiguous updates** ("update my task") | The agent may change the **wrong row** or several rows | Be specific; keep the verify-with-`SELECT` rule; consider human approval for `DELETE` |
| **Agent can write and delete data** | LLM-generated `DELETE` / `DROP` can be destructive | Use the least privilege, back up the DB, restrict allowed statements |
| **SQLite is a single local file** | Not meant for many concurrent users | Move to **PostgreSQL / MySQL** by changing the URI (see below) |
| **Shared `thread_id` + `@st.cache_resource`** | All users share one conversation | One `thread_id` per user session |
| **`InMemorySaver` loses memory on restart** | Conversation resets when the app restarts | Use a DB-backed checkpointer in production |
| **Wrong status text** | `CHECK` constraint rejects it, so the query errors | Keep status values in the schema and the system prompt |
| **Prompt injection via task text** | A task title could contain instructions for the agent | Treat DB content as untrusted data |

### Swap SQLite for PostgreSQL / MySQL

Only the **URI** changes. The agent code stays the same:

```python
# SQLite
db = SQLDatabase.from_uri("sqlite:///tasks.db")

# PostgreSQL (needs a driver such as psycopg2)
db = SQLDatabase.from_uri("postgresql+psycopg2://user:password@host:5432/dbname")

# MySQL (needs a driver such as pymysql)
db = SQLDatabase.from_uri("mysql+pymysql://user:password@host:3306/dbname")
```

> Keep the credentials in `.env`, not in the code. Also note the `CREATE TABLE` syntax differs slightly between databases (e.g. auto-increment keys).

### Swap `ChatGroq` for a local model (Ollama)

```python
from langchain_ollama import ChatOllama

llm = ChatOllama(model="MODEL_NAME")        # a locally pulled model that supports tool calling
```

| ✅ Pros | ❌ Cons |
|--------|---------|
| Free per request, data stays local | Needs good hardware |
| Works offline | Smaller models are weaker at writing correct SQL and calling tools |

> The model **must support tool calling**, or the agent can't use the SQL tools.