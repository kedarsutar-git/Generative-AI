# 🧠 Build an AI Agent with Memory & Conversation History

> Google Search AI Agent **with short-term memory**, using a LangGraph **checkpointer** and a **`thread_id`**.
> *TechSimPlus Learnings: GenAI with Python & LangChain (2026)*

---

## 📑 Contents

1. [TL;DR](#1-tldr)
2. [Why Stateless Agents Fail](#2-why-stateless-agents-fail)
3. [Core Mechanism](#3-core-mechanism)
4. [Minimal Working Code Pattern](#4-minimal-working-code-pattern)
5. [Step-by-Step Execution Dry Run](#5-step-by-step-execution-dry-run)
6. [Demos & Walkthrough](#6-demos--walkthrough)
7. [Key Distinctions & Gotchas](#7-key-distinctions--gotchas)

---

## 1. TL;DR

- The earlier Google Search agent was **stateless**: each `invoke()` was independent, so follow-ups like "What is his age?" failed.
- **Short-term memory** lets an agent keep prior interactions, adapt to user preferences and learn from feedback within a conversation.
- The agent is built with **LangChain**, but its memory comes from **LangGraph** via a **checkpointer**: `create_agent(..., checkpointer=InMemorySaver())`.
- Each conversation is identified by a **`thread_id`** passed in the `config`. **Same ID → context continues. New ID → fresh chat.**
- `InMemorySaver` stores state in **RAM** (dev only). Production needs a **database-backed** checkpointer (e.g. PostgreSQL).

---

## 2. Why Stateless Agents Fail

```mermaid
flowchart LR
    subgraph BEFORE["❌ Stateless agent"]
        A1["Q1: 'Who is the PM of India?'"] --> R1["Answer"]
        A2["Q2: 'What is his age?'<br/>(only this message is sent)"] --> R2["❌ 'his' = who?"]
    end
    subgraph AFTER["✅ Agent with memory"]
        B1["Q1: 'Who is the PM of India?'"] --> S[("Saved state<br/>thread_id")]
        B2["Q2: 'What is his age?'"] --> S
        S --> R3["✅ Loads Q1 + answer → resolves 'his'"]
    end
```

| | Without memory | With memory (checkpointer + `thread_id`) |
|---|----------------|------------------------------------------|
| Each `invoke()` sees | Only the new message | Saved history **+** the new message |
| Pronouns ("his", "it", "that") | ❌ Fail | ✅ Resolved from context |
| Follow-up like "total runs" | ❌ No context | ✅ Knows the earlier topic |

---

## 3. Core Mechanism

### 3.1 Short-term memory

Memory that lasts **within one conversation (thread)**. It stores the **message history** (and any other agent state) so later turns can use it.

### 3.2 Package split: who does what?

| Layer | Package | Role |
|-------|---------|------|
| Agent building | **LangChain** | `create_agent(model, tools, system_prompt, ...)` |
| State + persistence | **LangGraph** | The **checkpointer** that saves and loads state |

`create_agent` runs on LangGraph under the hood. That is why memory is a LangGraph feature attached with `checkpointer=...`.

### 3.3 Checkpointer

A **checkpointer** **saves the agent's state after each step** and **loads it back** on the next call that uses the same `thread_id`.

```mermaid
flowchart LR
    I["agent.invoke(input, config)"] --> L{"Checkpointer:<br/>saved state for<br/>this thread_id?"}
    L -->|Yes| LD["Load previous messages"]
    L -->|No| NEW["Start empty"]
    LD --> RUN["Run agent<br/>(history + new message)"]
    NEW --> RUN
    RUN --> SV["Save updated state"]
    SV --> OUT["Return response"]
```

### 3.4 `InMemorySaver` / `MemorySaver`

- Imported from **`langgraph.checkpoint.memory`**
- Keeps state in **RAM** (a Python dictionary in the running process)
- Great for **notebooks, demos and development**

### 3.5 `configurable.thread_id`

```python
config = {"configurable": {"thread_id": "asd123"}}
agent.invoke(input, config)          # 2nd argument = the config dict
```

- The **`thread_id`** is the **key** under which the conversation is stored.
- **Same ID** → follow-up turns are linked and share context.
- **Different ID** → a separate, empty history (context "resets").

```mermaid
flowchart TD
    CP[("Checkpointer (RAM)")]
    CP --> T1["thread 'asd123'<br/>msgs: Q1, A1, Q2, A2"]
    CP --> T2["thread '1'<br/>msgs: (empty / its own)"]
```

> 🌐 **Real-world analogy:** ChatGPT's conversation URL contains a unique ID. Switching to another chat ID loads a **separate history**. Your `thread_id` plays exactly that role.

---

## 4. Minimal Working Code Pattern

```bash
pip install langgraph langchain langchain-community langchain-groq python-dotenv
```

```python
from dotenv import load_dotenv
from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain_groq import ChatGroq
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver   # lecture's alias: MemorySaver

load_dotenv()                                            # SERPER_API_KEY, GROQ_API_KEY

llm = ChatGroq(model="openai/gpt-oss-20b")
search = GoogleSerperAPIWrapper()

checkpointer = InMemorySaver()                           # 1. create the memory store (RAM)

agent = create_agent(
    model=llm,
    tools=[search.run],                                  # pass the function, no parentheses
    system_prompt="You are a helpful assistant. Use Google Search for current information.",
    checkpointer=checkpointer,                           # 2. attach memory to the agent
)

# ---- Same thread_id → context is remembered -------------------------------
config = {"configurable": {"thread_id": "asd123"}}       # 3. conversation ID

r1 = agent.invoke(
    {"messages": [{"role": "user", "content": "Who won India's 2025 World Cup?"}]},
    config,
)
print(r1["messages"][-1].content)

r2 = agent.invoke(
    {"messages": [{"role": "user", "content": "total runs"}]},   # no subject given...
    config,                                                      # ...same thread → uses context
)
print(r2["messages"][-1].content)

# ---- Different thread_id → fresh chat, context lost -----------------------
new_config = {"configurable": {"thread_id": "1"}}

r3 = agent.invoke(
    {"messages": [{"role": "user", "content": "total runs"}]},
    new_config,                                                  # no history under "1"
)
print(r3["messages"][-1].content)                                # can't know what "total runs" refers to
```

> ✅ Only send the **new** message each time. The checkpointer loads the earlier ones for you.

### Full script: CLI chatbot with memory

```python
from dotenv import load_dotenv
from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain_groq import ChatGroq
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()

llm = ChatGroq(model="openai/gpt-oss-20b")
search = GoogleSerperAPIWrapper()

agent = create_agent(
    model=llm,
    tools=[search.run],
    system_prompt="You are a helpful assistant. Use Google Search for current information.",
    checkpointer=InMemorySaver(),                        # created ONCE, outside the loop
)

config = {"configurable": {"thread_id": "chat-1"}}       # one conversation for the whole session

while True:
    query = input("You: ")
    if query.lower() == "quit":
        print("Goodbye!")
        break

    response = agent.invoke(
        {"messages": [{"role": "user", "content": query}]},
        config,                                          # same thread_id every turn
    )
    print("AI:", response["messages"][-1].content, "\n")
```

---

## 5. Step-by-Step Execution Dry Run

`thread_id = "asd123"`, three user messages, then a switch to `thread_id = "1"`.

### Turn 1: `"Who is the PM of India?"` (thread `asd123`)

| Step | What happens | Stored state for `asd123` |
|------|--------------|---------------------------|
| 1 | Checkpointer looks up `asd123`: **nothing found** → empty state | `[]` |
| 2 | Input added: Human message | `[Human₁]` |
| 3 | LLM decides to search → AI tool call; Serper tool returns results (ToolMessage); LLM writes the answer | `[Human₁, AI(tool call), Tool, AI₁]` |
| 4 | State **saved** | ✅ 4 messages |

### Turn 2: `"What is his age?"` (thread `asd123`)

| Step | What happens | Stored state |
|------|--------------|--------------|
| 1 | Checkpointer **loads** the 4 saved messages | `[Human₁, AI(tool call), Tool, AI₁]` |
| 2 | New Human message appended → LLM now **sees Q1 and the answer**, so "his" = the PM | `[..., Human₂]` |
| 3 | Search for the age → results → answer | `[..., Human₂, AI(tool call), Tool, AI₂]` |
| 4 | State **saved** | ✅ 8 messages |

### Turn 3: `"His father name?"` (thread `asd123`)

| Step | What happens | Stored state |
|------|--------------|--------------|
| 1 | Loads the 8 saved messages | context: PM + age |
| 2 | "His" resolved again from history; search + answer | `[..., Human₃, AI(tool call), Tool, AI₃]` |
| 3 | Saved | ✅ 12 messages |

### Turn 4: `"His age?"` but with `thread_id = "1"`

| Step | What happens | Stored state |
|------|--------------|--------------|
| 1 | Checkpointer looks up **`1`**: **nothing found** → empty | `[]` |
| 2 | LLM sees **only** this message → **no idea** who "his" is | `[Human₄]` |
| 3 | Answer/clarification saved under `1` | thread `1` has its own messages |
| — | Thread `asd123` is **untouched** (still 12 messages) | ✅ isolated |

```mermaid
flowchart TD
    subgraph A["thread_id = 'asd123'"]
        T1["Turn 1: Q1 → A1"] --> T2["Turn 2: loads Q1/A1 → Q2 → A2"] --> T3["Turn 3: loads Q1..A2 → Q3 → A3"]
    end
    subgraph B["thread_id = '1'"]
        T4["Turn 4: empty state → fresh chat"]
    end
```

> The message counts assume one search per turn. If the LLM searches more than once, there are more messages, but the idea is the same.

---

## 6. Demos & Walkthrough

| Demo | Setup | Result |
|------|-------|--------|
| **Notebook test, same ID** | `thread_id = "asd123"`. Ask about India's 2025 World Cup win, then just **"total runs"** | The agent uses context and gives the runs for that match |
| **Notebook test, new ID** | Change `thread_id` to `"1"`, ask **"total runs"** | Treated as a fresh chat → context lost |
| **Real-world analogy** | ChatGPT URL has a conversation ID | Switching IDs loads a separate history |
| **Full script test** | "Who is PM of India?" → "What is his age?" → "His father name?" | Live **Google Search** for fresh facts **+** memory to resolve "his" |

---

## 7. Key Distinctions & Gotchas

### 7.1 `InMemorySaver` vs `MemorySaver`

| | `InMemorySaver` | `MemorySaver` |
|---|-----------------|---------------|
| What it is | The **current name** in the official docs | The **older name**, used in the video |
| Same class? | ✅ Yes | ✅ Yes, `MemorySaver` is kept as an **alias** |
| Import | `from langgraph.checkpoint.memory import InMemorySaver` | `from langgraph.checkpoint.memory import MemorySaver` |

> **Extra Tip:** prefer `InMemorySaver` in new code to match the official docs. If an import of either name fails, check your installed `langgraph` version.

### 7.2 `thread_id` vs `user_id` vs chat session ID

| ID | What it is | Role in short-term memory |
|----|-----------|---------------------------|
| **`thread_id`** | The key LangGraph uses to store and load **one conversation** | ✅ **Required** for the checkpointer to work |
| **Chat session ID** | Your app's own ID for a chat (like the ChatGPT URL ID) | You typically use it **as the `thread_id`** |
| **`user_id`** | Identifies a **person** | ❌ Not used by the checkpointer. Useful in your app logic |

- One user can have **many threads** (many chats).
- **Extra Tip:** to remember things about a user **across** threads (long-term memory), LangGraph uses a separate **Store**, which is not covered in this lecture.

### 7.3 In-memory vs database-backed checkpointers

| | **`InMemorySaver`** (dev) | **DB-backed** (production) |
|---|---------------------------|----------------------------|
| Storage | RAM of the running process | Database (e.g. **PostgreSQL**, SQLite) |
| After restart | ❌ **All memory lost** | ✅ Persists |
| Multiple servers | ❌ Each server has its own separate RAM | ✅ All servers share one database |
| Scales to many users | ❌ Grows RAM | ✅ Yes |
| Use for | Notebooks, demos, testing | Real apps |

> **Extra Tip:** LangGraph ships separate packages, e.g. `langgraph-checkpoint-sqlite` and `langgraph-checkpoint-postgres`. The agent code stays the same and **only the `checkpointer=` object changes**. Check the LangGraph docs for the exact setup of each.

### 7.4 Other gotchas

| ❌ Gotcha | ✅ Fix |
|----------|--------|
| Forgetting the **`config`** (2nd argument) | Always pass `{"configurable": {"thread_id": ...}}`. Without a `thread_id` the checkpointer can't save or load a conversation |
| Creating a **new `InMemorySaver()` inside the loop** | Create it **once**, outside the loop, or each turn starts empty |
| Misspelling the key (`threadId`, `thread-id`) | Use exactly `configurable` → `thread_id` |
| Re-sending the full history manually | Not needed. Send only the **new message** |
| Typing "his age" under a **new** `thread_id` | Expect a context reset by design |
| Assuming memory survives a restart | It doesn't with `InMemorySaver` |

> **Extra Tip:** history grows with every turn, increasing **tokens and cost**. For long chats, trim or summarize older messages (not covered in this lecture).

---

> ⭐ **One-line takeaway:** *Checkpointer = where the memory is saved. `thread_id` = which conversation to load. Same ID continues the chat; a new ID starts fresh.*