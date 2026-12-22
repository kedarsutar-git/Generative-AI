# 🦜🔗 04 · Introduction to LangChain

> What LangChain is, why it exists, how its packages are organized, and your first working call.

**Navigation:** ⬅️ [03-API-Security-and-Cost](03-API-Security-and-Cost.md) · Next ➡️ [05-Models](05-Models.md)

---

## 📑 Contents

1. [What is LangChain?](#1-what-is-langchain)
2. [Why LangChain?](#2-why-langchain)
3. [The big picture](#3-the-big-picture)
4. [Package structure](#4-package-structure)
5. [Installation & setup](#5-installation--setup)
6. [Your first call](#6-your-first-call)
7. [The Runnable interface](#7-the-runnable-interface)
8. [Components overview](#8-components-overview)
9. [Chains vs agents](#9-chains-vs-agents)
10. [Learning path for this series](#10-learning-path-for-this-series)
11. [Version note](#11-version-note)
12. [Quick summary](#12-quick-summary)

---

## 1. What is LangChain?

**LangChain** is an open-source framework for building applications powered by **Large Language Models (LLMs)**. It provides **standard, composable building blocks** for models, prompts, parsing, retrieval, tools, agents and memory.

> 🧠 **One-line definition:** LangChain is the *glue* that connects an LLM to prompts, data, tools and memory.

---

## 2. Why LangChain?

| Without LangChain | With LangChain |
|-------------------|----------------|
| A different SDK and response shape per provider (see `02-Provider-APIs`) | **One interface** for all providers |
| Hand-written prompt strings | **Prompt templates** |
| Manual parsing of text replies | **Output parsers / structured output** |
| Custom RAG code | **Loaders, splitters, vector stores, retrievers** |
| DIY tool calling and loops | **Tools and agents** |
| Hard-to-debug pipelines | **LangSmith** tracing |

```mermaid
flowchart LR
    APP["Your app"] --> LC["LangChain<br/>(standard interface)"]
    LC --> P1["OpenAI"]
    LC --> P2["Anthropic"]
    LC --> P3["Gemini"]
    LC --> P4["Groq"]
    LC --> P5["Ollama"]
```

---

## 3. The big picture

```mermaid
flowchart LR
    IN["Input"] --> PT["Prompt<br/>template"] --> M["Model"] --> OP["Output<br/>parser"] --> OUT["Result"]
    R["Retrieval<br/>(your data)"] -.-> PT
    T["Tools"] -.-> M
    ME[("Memory")] -.-> PT
```

Everything in this series is a piece of this pipeline:

| Note | Piece |
|------|-------|
| `05-Models` | The model |
| `06-Prompt-Templates` | The prompt |
| `07-Output-Parsers` | The parser |
| `08-LCEL` | Connecting the pieces with `\|` |
| `09-Streaming` | Getting output as it's generated |
| `10-Async` | Running many calls concurrently |

---

## 4. Package structure

LangChain is split into packages so you install only what you need.

```mermaid
flowchart TD
    CORE["langchain-core<br/>base interfaces: messages · prompts · Runnables · parsers"]
    LC["langchain<br/>agents (create_agent), middleware, main building blocks"]
    PART["Provider packages<br/>langchain-openai · langchain-anthropic · langchain-groq · langchain-google-genai"]
    COM["langchain-community<br/>third-party integrations"]
    LG["LangGraph<br/>stateful agent runtime"]
    LS["LangSmith<br/>tracing & evaluation"]
    CORE --> LC
    CORE --> PART
    CORE --> COM
    LG --> LC
    LC -.-> LS
```

| Package | What's in it |
|---------|--------------|
| `langchain-core` | Messages, prompt templates, output parsers, Runnables (LCEL) |
| `langchain` | `create_agent`, `init_chat_model`, middleware |
| `langchain-openai`, `langchain-anthropic`, `langchain-groq`, `langchain-google-genai`, ... | Model classes for each provider |
| `langchain-community` | Many third-party integrations (loaders, tools, vector stores) |
| **LangGraph** | The runtime behind agents (persistence, memory, streaming) |
| **LangSmith** | Debugging, tracing, evaluation (separate product) |

---

## 5. Installation & setup

```bash
python -m venv .venv
source .venv/bin/activate                     # Windows: .venv\Scripts\activate

pip install langchain langchain-openai python-dotenv
# install the package(s) for the provider(s) you use:
# pip install langchain-anthropic langchain-groq langchain-google-genai
```

`.env`

```
OPENAI_API_KEY=your_key_here
```

> 🔒 Keep `.env` out of Git (see `03-API-Security-and-Cost`).

---

## 6. Your first call

```python
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()

llm = init_chat_model("openai:MODEL_NAME")        # "provider:model-name"

response = llm.invoke("Explain LangChain in one sentence.")

print(response.text)                              # the reply as plain text
print(type(response))                             # <class '...AIMessage'>
```

**Example output** (wording varies)

```
LangChain is a framework that helps developers build applications powered by language models.
<class 'langchain_core.messages.ai.AIMessage'>
```

Changing provider is one line:

```python
llm = init_chat_model("anthropic:MODEL_NAME")
llm = init_chat_model("groq:MODEL_NAME")
```

---

## 7. The Runnable interface

Almost every LangChain component (models, prompts, parsers, retrievers, chains) is a **Runnable**, so they share the same methods:

| Method | Meaning | Async version |
|--------|---------|---------------|
| `invoke(x)` | One input → one output | `ainvoke` |
| `stream(x)` | Output **in chunks** as it's produced | `astream` |
| `batch([x1, x2])` | Many inputs at once | `abatch` |

```mermaid
flowchart LR
    R["Any Runnable<br/>(prompt · model · parser · chain)"] --> I["invoke"]
    R --> S["stream"]
    R --> B["batch"]
    R --> AI["ainvoke · astream · abatch<br/>(async)"]
```

> 🔑 Because everything is a Runnable, components **plug together** with the `|` operator (`08-LCEL`).

---

## 8. Components overview

| Component | Job | Note |
|-----------|-----|------|
| **Models** | Chat and embedding models | `05-Models` |
| **Messages** | Role-tagged input (system, human, AI, tool) | `05-Models` |
| **Prompt templates** | Reusable prompts with variables | `06-Prompt-Templates` |
| **Output parsers** | Turn replies into strings, lists, JSON, objects | `07-Output-Parsers` |
| **LCEL** | Compose components with `\|` | `08-LCEL` |
| **Retrieval (RAG)** | Loaders, splitters, vector stores, retrievers | Later |
| **Tools** | Python functions the model can call | Later |
| **Agents** | The model decides which tools to call | Later |
| **Memory** | Remember the conversation | Later |

---

## 9. Chains vs agents

| | **Chain** | **Agent** |
|---|-----------|-----------|
| Steps | **Fixed** by you | **Chosen by the model** at run time |
| Example | `prompt \| model \| parser` | `create_agent(model, tools=[...])` |
| Predictability | High | Lower, more flexible |
| Use when | You know the exact workflow | The task needs decisions and tool use |

```mermaid
flowchart LR
    subgraph CH["Chain (fixed path)"]
        C1["Prompt"] --> C2["Model"] --> C3["Parser"]
    end
    subgraph AG["Agent (model decides)"]
        A1["Model"] <--> A2["Tool A"]
        A1 <--> A3["Tool B"]
    end
```

> This series starts with **chains** (notes 05 to 10).

---

## 10. Learning path for this series

```mermaid
flowchart LR
    N0["00 Python"] --> N1["01 API basics"] --> N2["02 Provider APIs"] --> N3["03 Security & cost"] --> N4["04 Intro"]
    N4 --> N5["05 Models"] --> N6["06 Prompts"] --> N7["07 Parsers"] --> N8["08 LCEL"] --> N9["09 Streaming"] --> N10["10 Async"]
```

---

## 11. Version note

These notes target **LangChain v1**. Many older tutorials use APIs such as `LLMChain`, `ConversationBufferMemory` or `initialize_agent`, which moved to **`langchain-classic`** or were replaced.

| Older style | Current style |
|-------------|---------------|
| `LLMChain(prompt=..., llm=...)` | `prompt \| llm` (LCEL) |
| `initialize_agent(...)` | `create_agent(...)` |
| `ConversationBufferMemory` | Checkpointers (LangGraph) |

> ⚠️ If a tutorial's imports fail, check its date. It probably targets pre-v1 LangChain.

---

## 12. Quick summary

| Concept | One-liner |
|---------|-----------|
| **LangChain** | Framework connecting LLMs to prompts, data, tools and memory |
| **Why** | One interface for all providers + ready-made building blocks |
| **Packages** | `langchain-core`, `langchain`, provider packages, community, LangGraph, LangSmith |
| **`init_chat_model`** | Create a chat model with `"provider:model"` |
| **Runnable** | Common interface: `invoke`, `stream`, `batch` (+ async versions) |
| **Chain** | Fixed pipeline: `prompt \| model \| parser` |
| **Agent** | Model chooses tools in a loop |

> ⭐ **Rule of thumb:** *Everything is a Runnable, and Runnables snap together with `|`.*