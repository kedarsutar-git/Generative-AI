# 🔎 Build a Google Search AI Agent with Python & LangChain

> **Goal:** give an LLM a **Google Search tool** so it can answer real-time and niche questions, then wrap it in a command-line chatbot. The agent works, but it has **no memory** (the setup for the next lecture).

---

## 📑 Contents

1. [Why LLMs need search agents](#1-why-llms-need-search-agents)
2. [Tool & environment setup](#2-tool--environment-setup)
3. [Core agent architecture (notebook build)](#3-core-agent-architecture-notebook-build)
4. [Invocation & the agent loop](#4-invocation--the-agent-loop)
5. [CLI Q&A chatbot (`2_google_agent.py`)](#5-cli-qa-chatbot-2_google_agentpy)
6. [Key limitation: no memory](#6-key-limitation-no-memory)
7. [Quick architecture flow](#7-quick-architecture-flow)

---

## 1. Why LLMs need search agents

A pre-trained LLM relies on **static training data**. It fails when the answer is **recent** or **niche**.

| Query type | Example | Why a plain LLM fails |
|------------|---------|-----------------------|
| **Real-time** | Recent sports results | Happened after its training cut-off |
| **Niche / local** | A local institute's address | Too obscure to be in training data |
| **Changing facts** | Current news, prices | Training data is a frozen snapshot |

**Fix:** attach a **Google Search tool**. The LLM decides when it needs fresh information, calls the tool, reads the result, and answers from it.

```mermaid
flowchart LR
    subgraph BEFORE["❌ Plain LLM"]
        Q1["Recent / niche question"] --> L1["LLM<br/>(static data)"] --> W["Guess or 'I don't know'"]
    end
    subgraph AFTER["✅ LLM + Search tool"]
        Q2["Recent / niche question"] --> L2["LLM"] --> S["Google Search tool"] --> L2 --> A["Grounded answer"]
    end
```

> 💡 **Key Takeaway:** a search tool turns a frozen LLM into one that can look things up live.

---

## 2. Tool & environment setup

### 2.1 Why Google Serper?

**Serper** (`serper.dev`) is a Google Search API.

- ✅ **Free tier** to start
- ✅ **Simple LangChain integration** (`GoogleSerperAPIWrapper`)
- ✅ Returns Google results as clean text

### 2.2 Install the packages

```bash
pip install langchain-community langchain-groq python-dotenv
```

| Package | Why |
|---------|-----|
| `langchain-community` | Contains the Serper wrapper (`GoogleSerperAPIWrapper`) |
| `langchain-groq` | `ChatGroq`, the LLM provider |
| `python-dotenv` | Loads API keys from a `.env` file |

> `create_agent` comes from the main `langchain` package (`from langchain.agents import create_agent`), so make sure `langchain` is installed too.

### 2.3 Get the API key and store it in `.env`

1. Create an account at **serper.dev** and generate an **API key**.
2. Create a file named **`.env`** in your project folder:

```
SERPER_API_KEY=your_serper_key_here
GROQ_API_KEY=your_groq_key_here
```

3. Load the variables in code:

```python
from dotenv import load_dotenv
load_dotenv()          # reads .env and sets environment variables
```

> 📌 `GoogleSerperAPIWrapper` looks for the variable named exactly **`SERPER_API_KEY`**. `ChatGroq` looks for **`GROQ_API_KEY`**.

```mermaid
flowchart LR
    ENV[".env<br/>SERPER_API_KEY<br/>GROQ_API_KEY"] -->|"load_dotenv()"| OS["Environment variables"]
    OS --> S["GoogleSerperAPIWrapper"]
    OS --> G["ChatGroq"]
```

> ⚠️ **Common Pitfall:** never push `.env` to GitHub. Add `.env` to `.gitignore`. A misspelled variable name (e.g. `SERPER_KEY`) causes an "API key not found" error.

---

## 3. Core agent architecture (notebook build)

### 3.1 Imports and environment

```python
from dotenv import load_dotenv
from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain_groq import ChatGroq
from langchain.agents import create_agent

load_dotenv()
```

### 3.2 Initialize the LLM

```python
llm = ChatGroq(model="openai/gpt-oss-20b")
```

### 3.3 Initialize the search tool and test it alone

```python
search = GoogleSerperAPIWrapper()

print(search.run("What is the capital of France?"))
```

**Example output** (a text snippet of Google results; content varies)

```
Paris
```

> ✅ **Always test the tool on its own first.** If `search.run(...)` fails here, the problem is your API key or network, not the agent.

### 3.4 Connect LLM + Tool with `create_agent`

```python
agent = create_agent(
    model=llm,                                   # the "brain"
    tools=[search.run],                          # the "hands": a LIST of callables
    system_prompt="You are a helpful assistant. Use Google Search for current or unknown information.",
)
```

### 3.5 Two details to understand

**Why is `tools` a list?**

- An agent can have **many tools** (search, database, weather, calculator...).
- The LLM sees all of them and **chooses which one** to call.
- A list lets you add more later: `tools=[search.run, weather_tool, db_tool]`.

**Why `search.run` and not `search.run()`?**

| Code | Meaning |
|------|---------|
| `search.run` | A **reference** to the function. The agent stores it and **calls it later**, only when the LLM decides to. ✅ |
| `search.run()` | **Calls it right now** (and errors, since it needs a query). It would pass the *result* instead of the function. ❌ |

```mermaid
flowchart LR
    A["tools=[search.run]<br/>reference, not called yet"] --> B["Agent stores it"]
    B --> C["LLM decides: 'I need to search'"]
    C --> D["Agent calls search.run('query')"]
```

> 📝 For the LLM to pick the tool correctly, it reads the function's **name, type hints and docstring**. That is how `search.run` is described to the model. For more control, wrap it in a function decorated with `@tool` and write your own description.

> ⚠️ **Common Pitfall:** writing `tools=search.run` (no list) or `tools=[search.run()]` (with parentheses). Use `tools=[search.run]`.

---

## 4. Invocation & the agent loop

### 4.1 Invoke the agent

```python
question = "Who won the most recent cricket match played by India?"

response = agent.invoke(
    {"messages": [{"role": "user", "content": question}]}
)
```

The input is a **dict with a `messages` list**, using the same `role` / `content` format as chat messages.

### 4.2 What is in `response["messages"]`?

The list records the whole **Think → Act → Observe → Final Answer** cycle as **4 message steps**:

| # | Message type | Step | What it contains |
|---|--------------|------|------------------|
| 1 | `HumanMessage` | **Input** | Your question |
| 2 | `AIMessage` | **Think → Act** | The LLM decides to search and emits a **tool call** (`search.run` with a query); `content` is usually empty |
| 3 | `ToolMessage` | **Observe** | The Serper search result returned by the tool |
| 4 | `AIMessage` | **Final Answer** | The LLM's answer, written using the observation |

```mermaid
sequenceDiagram
    participant U as User
    participant L as LLM
    participant T as Serper tool
    U->>L: 1. HumanMessage (question)
    L->>T: 2. AIMessage → tool call: search.run("query")
    T-->>L: 3. ToolMessage → search results (observation)
    L-->>U: 4. AIMessage → final answer
```

Inspect them yourself:

```python
for m in response["messages"]:
    m.pretty_print()          # shows each step: Human, AI (tool call), Tool, AI (final)
```

> 🔁 If the first search isn't enough, the LLM can loop again (Think → Act → Observe) before the final answer, so complex questions may produce **more than 4** messages.

### 4.3 Extract only the final answer

```python
print(response["messages"][-1].content)
```

- `response["messages"]` is a list; `[-1]` is the **last** message, the **final AI answer**.
- `.content` is its text.

**Example output** (varies with real-time data)

```
<The agent's answer based on the latest search results>
```

> ✅ **Key Takeaway:** `response["messages"][-1].content` is the one line you need for a clean answer.

> ⚠️ **Common Pitfall:** printing `response` directly shows a large dict of every message. Use `[-1].content` for just the answer.

---

## 5. CLI Q&A chatbot (`2_google_agent.py`)

Wrap the agent in a `while True` loop so you can keep asking questions from the terminal.

```python
# 2_google_agent.py
from dotenv import load_dotenv
from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain_groq import ChatGroq
from langchain.agents import create_agent

load_dotenv()                                           # load SERPER_API_KEY and GROQ_API_KEY

llm = ChatGroq(model="openai/gpt-oss-20b")              # the LLM
search = GoogleSerperAPIWrapper()                       # the Google Search tool

agent = create_agent(
    model=llm,
    tools=[search.run],                                 # pass the function itself (no parentheses)
    system_prompt="You are a helpful assistant. Use Google Search for current or unknown information.",
)

while True:
    query = input("You: ")

    if query.lower() == "quit":                         # exit cleanly
        print("Goodbye!")
        break

    response = agent.invoke(
        {"messages": [{"role": "user", "content": query}]}
    )

    print("AI:", response["messages"][-1].content, "\n")   # only the final answer
```

Run it:

```bash
python 2_google_agent.py
```

**Example session**

```
You: What is the capital of France?
AI: The capital of France is Paris.

You: quit
Goodbye!
```

```mermaid
flowchart TD
    A["query = input('You: ')"] --> B{"query.lower() == 'quit'?"}
    B -->|Yes| C(["Goodbye! → break"])
    B -->|No| D["agent.invoke(messages=[user query])"]
    D --> E["print response['messages'][-1].content"]
    E --> A
```

> 💡 `query.lower() == "quit"` makes `quit`, `Quit` and `QUIT` all work.

---

## 6. Key limitation: no memory

The agent is **stateless**. Every `agent.invoke()` call sends **only the current question**, so it has **no conversation history**.

**Example that fails**

```
You: Who is the CEO of Tesla?
AI: <answers correctly>

You: What is his age?
AI: <fails or asks who "his" refers to>
```

The second call contains only *"What is his age?"*. The agent can't know **who "his"** refers to.

```mermaid
flowchart LR
    subgraph T1["Call 1"]
        A1["'Who is the CEO of Tesla?'"] --> R1["Answer ✅"]
    end
    subgraph T2["Call 2"]
        A2["'What is his age?'<br/>(no history sent)"] --> R2["❌ Doesn't know who 'his' is"]
    end
    T1 -. "nothing carried over" .-> T2
```

| Without memory | With memory (next lecture) |
|----------------|----------------------------|
| Follow-up pronouns (*he, she, it, that*) fail | The agent sees earlier messages and resolves them |
| Each question is isolated | The conversation flows naturally |

> ➡️ **Next lecture:** adding **chat history / memory** so follow-ups work.

---

## 7. Quick architecture flow

```mermaid
flowchart LR
    U["👤 User Query"] --> L["🧠 LLM<br/>(ChatGroq)"]
    L -->|"needs fresh info"| T["🔎 Serper Tool<br/>(Google Search)"]
    T --> O["👁️ Observation<br/>(search results)"]
    O --> L
    L --> F["✅ Final Answer"]
```

```
User Query → LLM → Serper Tool → Observation → Final Answer
```

| Part | Role |
|------|------|
| **LLM** (`ChatGroq`, `openai/gpt-oss-20b`) | Thinks, decides to search, writes the answer |
| **Tool** (`search.run`) | Fetches live Google results |
| **Agent** (`create_agent`) | Runs the Think → Act → Observe loop |
| **System prompt** | Tells the agent its role and when to search |

---

> ⭐ **One-line takeaway:** *LLM + `search.run` + `create_agent` = an agent that can Google. Without memory, it forgets the previous question.*