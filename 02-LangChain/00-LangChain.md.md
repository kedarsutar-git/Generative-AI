# 🦜🔗 LangChain: What It Is & Its Components

> Notes on **what LangChain is**, **why it exists**, and how its pieces are **organized**: models, prompts, chains, retrieval, tools, agents, memory, and the wider ecosystem (LangGraph, LangSmith).
>
> 📌 Written for **LangChain v1** (the current major version). Older tutorials may use APIs that moved to `langchain-classic`; see [Section 11](#11-version-note-v1-vs-older-tutorials).

---

## 📑 Table of Contents

1. [What is LangChain?](#1-what-is-langchain)
2. [Why do we need LangChain?](#2-why-do-we-need-langchain)
3. [The big picture: components map](#3-the-big-picture-components-map)
   - [3.1 Official component architecture (table + diagram)](#31-official-component-architecture)
4. [Component 1: Models](#4-component-1-models)
5. [Component 2: Messages & Prompts](#5-component-2-messages--prompts)
6. [Component 3: Output (structured output & parsers)](#6-component-3-output-structured-output--parsers)
7. [Component 4: Chains & LCEL](#7-component-4-chains--lcel)
8. [Component 5: Retrieval (RAG)](#8-component-5-retrieval-rag)
9. [Component 6: Tools, Agents & Middleware](#9-component-6-tools-agents--middleware)
10. [Component 7: Memory & Persistence](#10-component-7-memory--persistence)
11. [Version note: v1 vs older tutorials](#11-version-note-v1-vs-older-tutorials)
12. [The ecosystem: packages](#12-the-ecosystem-packages)
13. [Putting it all together](#13-putting-it-all-together)
14. [Common mistakes](#14-common-mistakes)
15. [Quick summary](#15-quick-summary)

---

## 1. What is LangChain?

**LangChain** is an open-source framework for building applications powered by **Large Language Models (LLMs)**.

An LLM on its own can only take text in and give text out. A real application also needs to:

- talk to **different model providers** (OpenAI, Anthropic, Google, local models…)
- build **prompts** from templates and user input
- read **your own data** (PDFs, websites, databases)
- call **tools** (search, calculator, APIs)
- **remember** the conversation
- run **multi-step** logic

LangChain gives you **ready-made, composable building blocks** for all of this, with one consistent interface.

```mermaid
flowchart LR
    U[User] --> APP["Your App<br/>(built with LangChain)"]
    APP --> LLM["LLM<br/>OpenAI · Anthropic · Gemini · Ollama..."]
    APP --> DATA["Your data<br/>PDFs · DBs · Web"]
    APP --> TOOLS["Tools<br/>Search · APIs · Code"]
    APP --> MEM["Memory<br/>Conversation state"]
    LLM --> APP
    APP --> U
```

> 🧠 **One-line definition:** LangChain is the *glue* that connects an LLM to prompts, data, tools and memory.

---

## 2. Why do we need LangChain?

Without a framework, every provider has a different SDK, every app re-invents prompt building, retrieval and tool calling, and switching models means rewriting code.

| Problem | LangChain's answer |
|---------|--------------------|
| Each provider has a different API | **One standard model interface**, so you swap providers by changing one string |
| Prompts get messy | **Prompt templates** with variables |
| LLM doesn't know your data | **Retrieval** components (loaders, splitters, vector stores) |
| LLM can't take actions | **Tools** and **agents** |
| Chat has no memory | **Persistence** (checkpointers, built on LangGraph) |
| Hard to debug | **LangSmith** tracing |

```mermaid
flowchart LR
    subgraph Without["❌ Without LangChain"]
        A1[Provider A SDK]
        A2[Provider B SDK]
        A3[Custom prompt code]
        A4[Custom RAG code]
        A5[Custom tool-calling code]
    end
    subgraph With["✅ With LangChain"]
        B1["One interface<br/>for models, prompts,<br/>retrieval, tools, agents"]
    end
```

---

## 3. The big picture: components map

LangChain's pieces are **organized in layers**, from basic building blocks up to full agents.

```mermaid
flowchart TD
    subgraph L1["Layer 1: Core building blocks"]
        M["Models<br/>(chat + embeddings)"]
        MS["Messages"]
        P["Prompts"]
        O["Output<br/>(structured / parsers)"]
    end
    subgraph L2["Layer 2: Composition"]
        C["Chains / LCEL<br/>(Runnables with | )"]
    end
    subgraph L3["Layer 3: Knowledge & Actions"]
        R["Retrieval<br/>(loaders · splitters · vector stores · retrievers)"]
        T["Tools"]
    end
    subgraph L4["Layer 4: Autonomy"]
        AG["Agents<br/>create_agent + middleware"]
        ME["Memory / Persistence"]
    end
    L1 --> L2 --> L3 --> L4
```

| # | Component | What it does |
|---|-----------|--------------|
| 1 | **Models** | Talk to LLMs and embedding models |
| 2 | **Messages & Prompts** | Structure the input to the model |
| 3 | **Output** | Get structured / parsed results back |
| 4 | **Chains (LCEL)** | Connect steps into a pipeline |
| 5 | **Retrieval** | Let the LLM use *your* data (RAG) |
| 6 | **Tools / Agents** | Let the LLM take actions and decide the steps |
| 7 | **Memory** | Remember conversation state |

### 3.1 Official component architecture

The LangChain docs ("Conceptual overviews → Component architecture") group everything into **7 categories**:

| Category | Purpose | Key Components | Use Cases |
|----------|---------|----------------|-----------|
| **Models** | AI reasoning and generation | Chat models, LLMs, Embedding models | Text generation, reasoning, semantic understanding |
| **Tools** | External capabilities | APIs, databases, etc. | Web search, data access, computations |
| **Agents** | Orchestration and reasoning | ReAct agents, tool calling agents | Nondeterministic workflows, decision making |
| **Memory** | Context preservation | Message history, custom state | Conversations, stateful interactions |
| **Retrievers** | Information access | Vector retrievers, web retrievers | RAG, knowledge base search |
| **Document processing** | Data ingestion | Loaders, splitters, transformers | PDF processing, web scraping |
| **Vector Stores** | Semantic search | Chroma, Pinecone, FAISS | Similarity search, embeddings storage |

**How the 7 categories connect:**

```mermaid
flowchart TD
    subgraph INGEST["📥 Data ingestion (done once)"]
        DP["<b>Document processing</b><br/>Loaders · Splitters · Transformers<br/><i>PDF processing, web scraping</i>"]
        VS[("<b>Vector Stores</b><br/>Chroma · Pinecone · FAISS<br/><i>Similarity search, embeddings storage</i>")]
        DP -->|chunks| EMB
        EMB -->|vectors| VS
    end

    subgraph BRAIN["🧠 Reasoning"]
        MOD["<b>Models</b><br/>Chat models · LLMs<br/><i>Text generation, reasoning</i>"]
        EMB["<b>Embedding models</b><br/><i>Semantic understanding</i>"]
    end

    subgraph ACCESS["🔎 Information access"]
        RET["<b>Retrievers</b><br/>Vector retrievers · Web retrievers<br/><i>RAG, knowledge base search</i>"]
    end

    subgraph ACT["⚙️ Orchestration"]
        AG["<b>Agents</b><br/>ReAct agents · Tool calling agents<br/><i>Nondeterministic workflows, decision making</i>"]
        TL["<b>Tools</b><br/>APIs · Databases · etc.<br/><i>Web search, data access, computations</i>"]
        MEM[("<b>Memory</b><br/>Message history · Custom state<br/><i>Conversations, stateful interactions</i>")]
    end

    VS --> RET
    RET -->|"as a tool or context"| AG
    MOD <--> AG
    AG <--> TL
    AG <--> MEM
    U(["👤 User"]) <--> AG
```

> 🧠 **Read it as:** *Document processing + Embedding models + Vector stores* **prepare your knowledge** → *Retrievers* **fetch it** → *Agents* **decide** how to use *Models*, *Tools* and *Memory* to answer the user.

**Each category answers one question:**

```mermaid
mindmap
  root((LangChain<br/>components))
    Models
      Chat models
      LLMs
      Embedding models
    Tools
      APIs
      Databases
    Agents
      ReAct agents
      Tool calling agents
    Memory
      Message history
      Custom state
    Retrievers
      Vector retrievers
      Web retrievers
    Document processing
      Loaders
      Splitters
      Transformers
    Vector Stores
      Chroma
      Pinecone
      FAISS
```

| Question | Category |
|----------|----------|
| "Who thinks and writes?" | **Models** |
| "How does it act on the outside world?" | **Tools** |
| "Who decides what to do next?" | **Agents** |
| "How does it remember?" | **Memory** |
| "How does it find the right information?" | **Retrievers** |
| "How does my raw data get ready?" | **Document processing** |
| "Where is the searchable knowledge stored?" | **Vector Stores** |

The rest of these notes explain each category in detail (Models → §4, Agents/Tools → §9, Memory → §10, Document processing / Vector stores / Retrievers → §8).

---

## 4. Component 1: Models

Three kinds of models (as listed in the component architecture):

| Model type | Input → Output | Used for |
|------------|----------------|----------|
| **Chat model** | messages → message | Chatbots, reasoning, agents (the default choice today) |
| **LLM** (text-in, text-out) | string → string | Plain text generation with the older completion-style interface |
| **Embedding model** | text → vector (list of numbers) | Search, RAG, similarity |

```mermaid
flowchart LR
    T1["Text / messages"] --> CM["Chat model"] --> R1["AI message"]
    T2["Text"] --> EM["Embedding model"] --> V["[0.12, -0.8, 0.33, ...]"]
```

```python
from langchain.chat_models import init_chat_model

# format: "provider:model-name"  (API key comes from an environment variable)
model = init_chat_model("openai:gpt-4o-mini")

response = model.invoke("Explain LangChain in one sentence.")
print(response.content)
```

Changing provider = changing **one string**:

```python
model = init_chat_model("anthropic:claude-sonnet-4-5")   # same code afterwards
```

Common calling methods (all models share them):

| Method | Meaning |
|--------|---------|
| `invoke()` | One input → one output |
| `stream()` | Get the output **token by token** |
| `batch()` | Run many inputs together |

---

## 5. Component 2: Messages & Prompts

### Messages

Chat models take a **list of messages**, each with a role:

| Message | Role |
|---------|------|
| `SystemMessage` | Sets behaviour ("You are a helpful tutor") |
| `HumanMessage` | What the user says |
| `AIMessage` | What the model replied |
| `ToolMessage` | Result of a tool call |

```mermaid
flowchart LR
    S["SystemMessage<br/>'You are a tutor'"] --> L[List of messages]
    H["HumanMessage<br/>'What is RAG?'"] --> L
    L --> M[Chat model] --> A["AIMessage<br/>'RAG is...'"]
```

### Prompt templates

A **prompt template** is a reusable prompt with **variables**.

```python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a {role}."),
    ("human", "Explain {topic} in simple words."),
])

filled = prompt.invoke({"role": "teacher", "topic": "embeddings"})
```

```mermaid
flowchart LR
    V["{role: 'teacher',<br/>topic: 'embeddings'}"] --> PT["Prompt template"]
    PT --> MSG["[System: You are a teacher.<br/>Human: Explain embeddings...]"]
```

---

## 6. Component 3: Output (structured output & parsers)

By default a model returns free text. Often you need **structured data** (JSON, objects) that your code can use.

```python
from pydantic import BaseModel

class Movie(BaseModel):
    title: str
    year: int

structured_model = model.with_structured_output(Movie)
result = structured_model.invoke("Tell me about the movie Inception")
# result is a Movie object, e.g. Movie(title='Inception', year=2010)
```

```mermaid
flowchart LR
    TXT["Free text<br/>'Inception came out in 2010'"] -.->|hard to use| X["❌ string parsing"]
    PYD["Pydantic schema<br/>Movie(title, year)"] --> SM["with_structured_output"]
    SM --> OBJ["✅ Movie(title='Inception', year=2010)"]
```

> 💡 This connects directly to the Pydantic models you use in FastAPI: the same `BaseModel` describes the shape of the LLM's output.

For plain text you can still use `StrOutputParser` to convert the model's message into a simple string.

---

## 7. Component 4: Chains & LCEL

A **chain** connects several steps so the output of one becomes the input of the next.

LangChain's **LCEL** (LangChain Expression Language) uses the **pipe operator `|`**:

```python
from langchain_core.output_parsers import StrOutputParser

chain = prompt | model | StrOutputParser()

answer = chain.invoke({"role": "teacher", "topic": "embeddings"})
print(answer)
```

```mermaid
flowchart LR
    I["Input dict"] --> P["Prompt<br/>template"] -->|"|"| M["Chat<br/>model"] -->|"|"| O["Output<br/>parser"] --> R["String answer"]
```

Every piece is a **Runnable**, which means they all share the same methods (`invoke`, `stream`, `batch`) and can be **chained with `|`**.

| Benefit | Why |
|---------|-----|
| Readable | One line describes the whole pipeline |
| Reusable | Swap the model or prompt without touching the rest |
| Streaming & batching | Work out of the box |

---

## 8. Component 5: Retrieval (RAG)

LLMs don't know **your** documents. **RAG** (Retrieval-Augmented Generation) fetches relevant text first and gives it to the model.

LangChain organizes retrieval into small components:

| Component | Job |
|-----------|-----|
| **Document loader** | Read PDFs, web pages, text files into `Document` objects |
| **Text splitter** | Cut long documents into smaller **chunks** |
| **Embedding model** | Turn each chunk into a vector |
| **Vector store** | Store vectors and search by similarity (FAISS, Chroma, Qdrant, Pinecone…) |
| **Retriever** | Given a question, return the most relevant chunks |

### Step 1: Indexing (done once)

```mermaid
flowchart LR
    D["📄 Documents<br/>PDF · Web · Text"] --> L[Loader]
    L --> S["Text splitter<br/>(chunks)"]
    S --> E["Embedding model"]
    E --> VS[("Vector store")]
```

### Step 2: Answering (every question)

```mermaid
flowchart LR
    Q["❓ User question"] --> R["Retriever"]
    VS[("Vector store")] --> R
    R --> CH["Relevant chunks"]
    CH --> PR["Prompt:<br/>context + question"]
    Q --> PR
    PR --> LLM["Chat model"]
    LLM --> A["✅ Grounded answer"]
```

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(docs)            # docs come from a document loader

vector_store = InMemoryVectorStore(OpenAIEmbeddings())
vector_store.add_documents(chunks)

retriever = vector_store.as_retriever(search_kwargs={"k": 3})
relevant = retriever.invoke("What is the refund policy?")
```

### 🔍 Retrieval components in detail

The architecture table splits retrieval into **three categories**: Document processing, Vector Stores and Retrievers.

#### 📄 Document processing: *Data ingestion*

| Component | Job | Examples |
|-----------|-----|----------|
| **Loaders** | Read raw sources into `Document` objects (text + metadata) | PDF loader, web page loader, text/CSV loaders |
| **Splitters** | Cut long documents into smaller chunks | `RecursiveCharacterTextSplitter` |
| **Transformers** | Clean or enrich documents (e.g. convert HTML to text, add metadata) | HTML-to-text, metadata taggers |

```mermaid
flowchart LR
    A["📄 PDF"] --> L["Loader"]
    B["🌐 Web page"] --> L
    L --> D["Documents<br/>(page_content + metadata)"]
    D --> T["Transformers<br/>(clean / enrich)"]
    T --> S["Splitter"]
    S --> C["Chunks"]
```

```python
from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader

pdf_docs = PyPDFLoader("notes.pdf").load()                      # PDF processing
web_docs = WebBaseLoader("https://example.com/article").load()  # web scraping
docs = pdf_docs + web_docs
```

Each `Document` looks like: `Document(page_content="...text...", metadata={"source": "notes.pdf", "page": 0})`.

#### 🗄️ Vector Stores: *Semantic search*

A vector store **stores embeddings** and finds the chunks whose meaning is closest to a query (**similarity search**).

| Vector store | Type | Good for |
|--------------|------|----------|
| **FAISS** | Local library (in memory / on disk) | Fast local experiments |
| **Chroma** | Local / embedded database | Simple projects and prototypes |
| **Pinecone** | Hosted cloud service | Production and large scale |

```python
# FAISS (local)
from langchain_community.vectorstores import FAISS
db = FAISS.from_documents(chunks, embeddings)

# Chroma (local database)
from langchain_chroma import Chroma
db = Chroma.from_documents(chunks, embeddings)

# Pinecone (cloud) needs an index and API key
from langchain_pinecone import PineconeVectorStore
db = PineconeVectorStore.from_documents(chunks, embeddings, index_name="my-index")

# similarity search works the same everywhere
db.similarity_search("What is the refund policy?", k=3)
```

> All vector stores share the **same interface**, so you can start with FAISS and move to Pinecone later by changing a few lines.

```mermaid
flowchart LR
    Q["Query: 'refund policy'"] --> E["Embedding model"] --> QV["Query vector"]
    QV --> VS[("Vector store<br/>Chroma · Pinecone · FAISS")]
    VS --> R["Top-k closest chunks"]
```

#### 🔎 Retrievers: *Information access*

A **retriever** takes a **question** and returns **relevant documents**. It is a simpler interface than a vector store: it only has to *return documents*, wherever they come from.

| Retriever | Where the documents come from | Use case |
|-----------|-------------------------------|----------|
| **Vector retriever** | A vector store | RAG over your own documents |
| **Web retriever** | The internet or a web/search API (e.g. a Wikipedia or search-API retriever) | Fresh or public information |

```python
vector_retriever = db.as_retriever(search_kwargs={"k": 3})   # vector retriever
docs = vector_retriever.invoke("What is the refund policy?")
```

```mermaid
flowchart TD
    Q["❓ Question"] --> R{"Retriever"}
    R -->|Vector retriever| V[("Vector store")]
    R -->|Web retriever| W["🌐 Web / search API"]
    V --> D["Relevant documents"]
    W --> D
    D --> LLM["Chat model → grounded answer"]
```

> ℹ️ Some retrievers and loaders live in `langchain-community` or partner packages, and a few older ones moved to `langchain-classic` in v1. If an import fails, check which package it now lives in.

> 🔗 This is the same RAG idea as the final project of your FastAPI roadmap: LangChain supplies the loaders, splitters, vector stores and retrievers, and FastAPI serves it as an API.

---

## 9. Component 6: Tools, Agents & Middleware

### Tools

A **tool** is a normal Python function the model is allowed to call (search the web, query a DB, send an email, do maths).

```python
from langchain.tools import tool

@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return f"It is sunny in {city}."
```

The function's **name, type hints and docstring** tell the model what the tool does, so write a clear docstring.

### Agents

A chain follows **fixed steps**. An **agent** lets the model **decide** which tool to call and when to stop.

```python
from langchain.agents import create_agent

agent = create_agent(
    model="openai:gpt-4o-mini",
    tools=[get_weather],
    system_prompt="You are a helpful assistant.",
)

result = agent.invoke(
    {"messages": [{"role": "user", "content": "What's the weather in Pune?"}]}
)
```

`create_agent` is the standard way to build agents in LangChain v1. It runs the **agent loop**:

```mermaid
flowchart TD
    U["User question"] --> M["Call the model"]
    M --> D{"Model wants<br/>a tool?"}
    D -->|Yes| T["Run the tool"]
    T --> M
    D -->|No| F["✅ Final answer"]
```

### Chain vs Agent

| | Chain | Agent |
|---|-------|-------|
| Steps | Fixed in code | Chosen by the model at run time |
| Predictability | High | Lower, more flexible |
| Use when | You know the exact workflow | The task needs decisions and tool use |

### Agent types: ReAct vs Tool calling

The architecture table lists two kinds of agents:

| Agent type | How it works |
|------------|--------------|
| **ReAct agent** | **Re**asoning + **Act**ing. The model writes its *thought*, picks an *action* (tool), reads the *observation*, then repeats. |
| **Tool calling agent** | The model uses the provider's **native tool-calling feature** and returns a *structured tool call* (tool name + arguments) instead of free text. |

```mermaid
flowchart TD
    Q["Question"] --> TH["💭 Thought<br/>'I need the weather'"]
    TH --> AC["🛠️ Action<br/>get_weather('Pune')"]
    AC --> OB["👁️ Observation<br/>'Sunny, 30°C'"]
    OB --> TH2["💭 Thought<br/>'I can answer now'"]
    TH2 --> ANS["✅ Final answer"]
```

> 📝 Modern chat models support tool calling natively, which is more reliable than parsing text. `create_agent` in v1 runs a **tool-calling loop** in the ReAct style (think → act → observe → repeat).

### Middleware

**Middleware** lets you hook into each step of the agent loop to customise it (v1 feature). Built-in examples include **summarization** (condense long chats), **human-in-the-loop** (ask for approval before sensitive tool calls) and **PII redaction** (hide sensitive info before it reaches the model).

```mermaid
flowchart LR
    S["Agent starts"] --> B1["before model"] --> M["Model call"] --> A1["after model"] --> T["Tools"] --> E["Agent ends"]
```

---

## 10. Component 7: Memory & Persistence

LLMs are **stateless**: each call forgets the previous one unless you resend the history.

In LangChain v1, agents are built on **LangGraph**, so conversation state is saved with a **checkpointer**:

```python
from langgraph.checkpoint.memory import InMemorySaver

agent = create_agent(
    model="openai:gpt-4o-mini",
    tools=[get_weather],
    checkpointer=InMemorySaver(),
)

config = {"configurable": {"thread_id": "user-1"}}   # one thread = one conversation
agent.invoke({"messages": [{"role": "user", "content": "My name is Kedar"}]}, config)
agent.invoke({"messages": [{"role": "user", "content": "What is my name?"}]}, config)
# the agent can answer, because both calls share thread_id "user-1"
```

```mermaid
sequenceDiagram
    participant U as User
    participant A as Agent
    participant C as Checkpointer
    U->>A: "My name is Kedar" (thread user-1)
    A->>C: save state
    U->>A: "What is my name?" (thread user-1)
    C-->>A: load saved state
    A-->>U: "Your name is Kedar"
```

| Type | Lifetime | Example |
|------|----------|---------|
| **Short-term** | One conversation thread | `InMemorySaver` |
| **Long-term** | Across threads and sessions | Database-backed store |

### What gets remembered: Message history & Custom state

The architecture table lists two kinds of memory content:

| Memory content | What it holds | Use case |
|----------------|---------------|----------|
| **Message history** | The list of human / AI / tool messages so far | Conversations |
| **Custom state** | Extra fields you define (user name, preferences, a cart, a step counter…) | Stateful interactions |

```python
from langchain.agents import create_agent, AgentState
from langgraph.checkpoint.memory import InMemorySaver

class CustomState(AgentState):      # AgentState already contains "messages"
    user_name: str                  # your own extra field

agent = create_agent(
    model="openai:gpt-4o-mini",
    tools=[],
    state_schema=CustomState,
    checkpointer=InMemorySaver(),
)

agent.invoke(
    {"messages": [{"role": "user", "content": "Hi!"}], "user_name": "Kedar"},
    {"configurable": {"thread_id": "user-1"}},
)
```

```mermaid
flowchart LR
    subgraph STATE["Agent state (saved per thread_id)"]
        MH["messages<br/>(message history)"]
        CS["user_name, ...<br/>(custom state)"]
    end
    STATE --> CP[("Checkpointer")]
```

For production, use a database-backed checkpointer instead of the in-memory one.

---

## 11. Version note: v1 vs older tutorials

LangChain **v1** streamlined the main `langchain` package to focus on the essential building blocks for **agents**. Older features moved to **`langchain-classic`**.

| Older tutorial uses | In v1 |
|---------------------|-------|
| `LLMChain`, legacy chains | Use **LCEL** (`prompt \| model \| parser`) or **agents**; legacy chains live in `langchain-classic` |
| `ConversationBufferMemory` etc. | Use **checkpointers / LangGraph persistence** |
| `initialize_agent`, `create_react_agent` | Use **`create_agent`** |
| Old retrievers / `langchain.hub` | Moved to `langchain-classic` |

> ⚠️ If a tutorial's code doesn't import, check its date. It was probably written for pre-v1 LangChain. You can install `langchain-classic` to keep legacy code running while you migrate.

---

## 12. The ecosystem: packages

LangChain is split into several packages, so you install only what you need.

```mermaid
flowchart TD
    CORE["langchain-core<br/>base abstractions:<br/>messages · prompts · Runnables · tools"]
    LC["langchain<br/>agents, middleware,<br/>core building blocks"]
    PART["Partner packages<br/>langchain-openai · langchain-anthropic · ..."]
    COM["langchain-community<br/>third-party integrations"]
    CLASSIC["langchain-classic<br/>legacy chains & old APIs"]
    LG["LangGraph<br/>stateful, long-running workflows"]
    LS["LangSmith<br/>tracing · debugging · evaluation"]

    CORE --> LC
    CORE --> PART
    CORE --> COM
    LC --> CLASSIC
    LG --> LC
    LC -.-> LS
```

| Package | Purpose |
|---------|---------|
| `langchain-core` | Base interfaces: messages, prompts, Runnables, tools |
| `langchain` | `create_agent`, middleware, the main building blocks |
| `langchain-openai`, `langchain-anthropic`, … | Provider integrations (models, embeddings) |
| `langchain-community` | Many third-party integrations |
| `langchain-classic` | Legacy chains and older APIs |
| **LangGraph** | Low-level framework for stateful, controllable agent workflows (powers `create_agent`) |
| **LangSmith** | Observability: trace each step, debug and evaluate |

```bash
pip install langchain langchain-openai
```

---

## 13. Putting it all together

One question flowing through a typical LangChain app:

```mermaid
flowchart TD
    U["User: 'Summarize our refund policy'"] --> AG["Agent<br/>(create_agent)"]
    AG --> PR["Prompt + Messages"]
    PR --> MODEL["Chat model"]
    MODEL --> DEC{"Need data<br/>or a tool?"}
    DEC -->|Yes| TOOL["Retriever tool<br/>(vector store search)"]
    TOOL --> MODEL
    DEC -->|No| OUT["Structured / text output"]
    MEM[("Checkpointer<br/>memory")] <--> AG
    OUT --> U
    LS["LangSmith<br/>traces every step"] -.-> AG
```

---

## 14. Common mistakes

| ❌ Mistake | ✅ Fix |
|-----------|--------|
| Following a pre-v1 tutorial and hitting import errors | Check the version; use `create_agent`, LCEL and checkpointers, or `langchain-classic` |
| Using an agent when a simple chain is enough | If the steps are fixed, use a chain: cheaper and more predictable |
| Vague tool docstrings | The model reads the docstring to choose tools; be specific |
| Chunks too big or too small | Tune `chunk_size` / `chunk_overlap` and test retrieval quality |
| Hard-coding API keys in code | Use environment variables or a `.env` file, and never push keys to GitHub |
| Assuming the model remembers earlier chats | Use a checkpointer with a `thread_id` |

---

## 15. Quick summary

| Concept | One-liner |
|---------|-----------|
| **LangChain** | Framework that connects LLMs to prompts, data, tools and memory. |
| **Models** | Chat models (text/messages) and embedding models (vectors), one interface for all providers. |
| **Messages & Prompts** | Structured input; templates with variables. |
| **Structured output** | Get Pydantic objects instead of free text. |
| **Chains / LCEL** | Connect steps with `\|`: `prompt \| model \| parser`. |
| **Retrieval (RAG)** | Loader → splitter → embeddings → vector store → retriever. |
| **Document processing** | Loaders, splitters, transformers: get raw data (PDF, web) ready as chunks. |
| **Vector Stores** | Chroma, Pinecone, FAISS: store embeddings and do similarity search. |
| **Retrievers** | Vector retrievers and web retrievers: return relevant documents for a question. |
| **ReAct vs tool calling agents** | Thought → action → observation loop vs structured native tool calls. |
| **Message history vs custom state** | Chat messages vs your own extra fields, both saved by the checkpointer. |
| **Tools** | Python functions the model can call. |
| **Agents** | The model decides which tools to call, via `create_agent`. |
| **Middleware** | Hooks into the agent loop (summarize, approve, redact). |
| **Memory** | Checkpointers keep state per `thread_id`. |
| **LangGraph / LangSmith** | Workflow engine underneath / tracing and debugging on top. |

> ⭐ **Rule of thumb:** *Start with a model + prompt. Add a chain for fixed steps, retrieval for your data, and an agent only when the model must decide what to do.*