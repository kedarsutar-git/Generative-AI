# Build an Agentic RAG System from Scratch

---

## 📑 Contents

1. [Concept Breakdown](#1-concept-breakdown)
2. [Diagram 1: Normal RAG](#2-diagram-1-normal-rag)
3. [Diagram 2: Agentic RAG](#3-diagram-2-agentic-rag)
4. [Annotated Python Code](#4-annotated-python-code)
5. [Key Takeaways](#5-key-takeaways)

> 🖱️ A separate **interactive diagram page** (hover for details, toggle views, step through the tool-call trace) was created alongside these notes. It uses its own box layout.

---

## 1. Concept Breakdown

### 1.1 Normal RAG recap

```
Document Loading → Chunking → Vector Embeddings → Vector DB
                                                     ↓
      User query → ONE similarity search → Context + Query → LLM → Answer
```

| Step | What happens |
|------|--------------|
| **Document loading** | Read the source into `Document` objects |
| **Chunking** | Split into smaller chunks |
| **Vector embeddings** | Convert each chunk to a vector |
| **Vector DB** | Store the vectors for similarity search |
| **Single similarity search** | Embed the query once and fetch the top-k chunks |
| **Context + query → LLM** | The LLM answers from the retrieved chunks |

### 1.2 Limitation of normal RAG: one search, one shot

Normal RAG runs **exactly one** similarity search per question. That works for single-topic questions but breaks down on **multi-part queries**.

> **Lecture example:** a user asks for **course fees and the latest movies in the same prompt**, and the Vector DB stores **mixed domains**.

| Problem | Why it hurts |
|---------|--------------|
| **One query vector for two topics** | The combined query is a blend of both topics, so it matches neither topic well |
| **Only k slots** | The top-k chunks may fill up with one topic (or unrelated text), so the **other part's context is never retrieved** |
| **LLM sees incomplete context** | It answers one part, misses the other, or guesses |

This is where **context is lost**: at the single retrieval step.

### 1.3 How Agentic RAG solves it

An **AI agent** owns the retrieval. Instead of one fixed search, it **reasons and acts in a loop**:

1. **Analyze** the user query.
2. **Split** it into **sub-questions** (for example "course fees" and "latest movies").
3. **Call the retriever tool multiple times**, once per sub-question, and refine the search if the results aren't good enough.
4. **Aggregate** all retrieved context.
5. **Synthesize** one complete final answer.

> It can also **query multiple separate Vector DBs**, with each sub-question routed to the most suitable store.

### 1.4 Normal RAG vs Agentic RAG

| | **Normal RAG** | **Agentic RAG** |
|---|----------------|-----------------|
| **Who controls retrieval** | A fixed pipeline | An **AI agent** deciding at run time |
| **Number of searches** | **One** | **One or many** (as needed) |
| **Multi-part queries** | ❌ Context loss | ✅ Decomposed into sub-questions |
| **Query refinement** | None | ✅ Agent can rewrite and retry the query |
| **Multiple vector DBs** | Not natural | ✅ Can call different retriever tools |
| **Checks its own context?** | No | ✅ Judges whether context is enough |
| **Latency and cost** | Lower (1 retrieval + 1 LLM call) | Higher (several LLM and tool calls) |
| **Predictability** | High | Lower (the number of calls can vary) |

---

## 2. Diagram 1: Normal RAG

%%{init: {'themeVariables': { 'fontSize': '20px' }, 'flowchart': { 'nodeSpacing': 50, 'rankSpacing': 65, 'padding': 22 }}}%%
flowchart TB
    subgraph IDX["INDEXING (run once)"]
        direction TB
        PDF["PDF"] --> LS["Document Loader<br/>and Text Splitter"]
        LS --> C1["Text Chunk 1"]
        LS --> C2["Text Chunk 2"]
        LS --> C3["Text Chunk 3"]
        LS --> C4["Text Chunk 4"]
        C1 & C2 & C3 & C4 --> EM["Embedding<br/>Generation Model"]
    end

    EM -->|"Embeddings"| DB[("Vector Database")]

    subgraph QRY["QUERYING (one search)"]
        direction TB
        U(["User"]) --> Q(["Query"])
        Q --> EM2["Embedding<br/>Generation Model"]
        EM2 --> QE["Query Embedding"]
        Q --> LLM["LLM"]
        LLM --> A["Answer"]
        A --> UR(["User gets the answer"])
    end

    QE -->|"Similarity search"| DB
    DB -->|"Top-k matches"| LLM

    style DB fill:#e8f0fe,stroke:#1f4fbf,stroke-width:3px,color:#000,font-size:20px
    style LLM fill:#efe7fd,stroke:#7c5ccf,stroke-width:3px,color:#000,font-size:20px


<details>
<summary>Text version (shows in any viewer)</summary>

```text
INDEXING (run once)
  [PDF] --> [Document Loader + Text Splitter] --> [Text Chunk 1]
                                              --> [Text Chunk 2]  --> [Embedding        ] --Embeddings--> ( Vector     )
                                              --> [Text Chunk 3]      [Generation Model ]                 ( Database   )
                                              --> [Text Chunk 4]                                          (            )
                                                                                                          (            )
QUERYING (one search)                                                                                     (            )
  [User] --> (Query) --> [Embedding Model] --> [Query Embedding] ------Similarity search----------------> (            )
                |                                                                                         (            )
                v                                                                                         (            )
              [LLM] <-----------------------------Top-k matches---------------------------------------- (            )
                |
                v
            [Answer] --> [User]
```

</details>

- **Indexing (once):** PDF → document loader and text splitter → text chunks → embedding generation model → **embeddings** stored in the vector database.
- **Querying:** user query → embedding model → query embedding → **one similarity search** → top-k matches → LLM (with the query) → answer.

> *Takeaway:* there is exactly **one** retrieval step between the query and the LLM, and nothing checks whether the retrieved context is enough. On a multi-part query over mixed-domain data, this is where context is lost.

---

## 3. Diagram 2: Agentic RAG
%%{init: {'themeVariables': { 'fontSize': '20px' }, 'flowchart': { 'nodeSpacing': 50, 'rankSpacing': 65, 'padding': 22 }}}%%
flowchart TB
    subgraph IDX["INDEXING (run once)"]
        direction TB
        PDF["PDF"] --> LS["Document Loader<br/>and Text Splitter"]
        LS --> C1["Text Chunk 1"]
        LS --> C2["Text Chunk 2"]
        LS --> C3["Text Chunk 3"]
        LS --> C4["Text Chunk 4"]
        C1 & C2 & C3 & C4 --> EM["Embedding<br/>Generation Model"]
    end

    EM -->|"Embeddings"| DB[("Vector Database")]

    subgraph QRY["QUERYING (agentic loop)"]
        direction TB
        U(["User"]) --> Q(["Query"])
        Q --> AG["AI Agent<br/>LLM + system prompt<br/>decomposes the query"]
        AG --> SQ["Sub-question 1<br/>Sub-question 2<br/>...<br/>Sub-question N"]
        SQ --> RT["retriever_tool(query)<br/>embed query + similarity_search<br/>k = 4"]
        AGG["Aggregate context<br/>(observation)"] --> CHK{"Relevant and<br/>complete?"}
        CHK -.->|"No: refine the query,<br/>call the tool again"| AG
        CHK -->|"Yes"| LLM["LLM<br/>final answer"]
        LLM --> A["Answer"]
        A --> UR(["User gets the answer"])
    end

    RT -->|"Similarity search"| DB
    DB -->|"Top-k matches"| AGG

    style DB fill:#e8f0fe,stroke:#1f4fbf,stroke-width:3px,color:#000,font-size:20px
    style AG fill:#efe7fd,stroke:#7c5ccf,stroke-width:3px,color:#000,font-size:20px
    style RT fill:#fff1df,stroke:#e08a1e,stroke-width:3px,color:#000,font-size:20px
    style CHK fill:#fff7d6,stroke:#c99a06,stroke-width:3px,color:#000,font-size:20px
    style LLM fill:#dcf5e1,stroke:#2e9e4f,stroke-width:3px,color:#000,font-size:20px


<details>
<summary>Text version (shows in any viewer)</summary>

```text
INDEXING (run once)  -- same as normal RAG
  [PDF] --> [Document Loader + Text Splitter] --> [Text Chunks 1..4] --> [Embedding Model] --Embeddings--> ( Vector Database )

QUERYING (agentic loop)
  [User] --> (Query) --> [AI Agent: LLM + system prompt, splits the query]
                              ^                    |
                              |                    v
                              |            [Sub-question 1 .. N]
                              |                    |
                              |                    v
                              |      [retriever_tool(query): embed query + similarity_search, k=4]
                              |                    |
                              |                    +----Similarity search----> ( Vector Database )
                              |                                                        |
                              |                                                 Top-k matches
                              |                                                        |
                              |                                                        v
                              |                                      [Aggregate context (observation)]
                              |                                                        |
                              |                                                        v
                              +---- No: refine the query, call tool again ---- <Relevant and complete?>
                                                                                       |
                                                                                      Yes
                                                                                       v
                                                                      [LLM final answer] --> [Answer] --> [User]
```

</details>

- **Phase A: Indexing (once):** identical to normal RAG (`PyPDFLoader` → splitter → embeddings → vector store).
- **Phase B: Agentic loop (per query):** user query → **AI agent** (LLM + system prompt) → **sub-questions** → `retriever_tool(query)` (embeds the query and runs `similarity_search` with `k = 4`) → top-k matches → **aggregate context** (observation) → **relevant and complete?**
  - **No** → the agent refines the query and calls the tool again (dashed loop).
  - **Yes** → the LLM writes the **final answer** → user.

> *Takeaway:* the straight line of normal RAG becomes a **loop**: the agent retrieves, checks the context, and retrieves again until it can answer completely.

### What changes between the two diagrams

| Position in the diagram | Normal RAG | Agentic RAG |
|-------------------------|------------|-------------|
| Query lane, after the query | Embedding model, query embedding | **AI agent** that decomposes the query |
| Number of searches | One | One per sub-question, repeated as needed |
| Between retrieval and the LLM | Nothing | **Aggregate context + completeness check** |
| Flow shape | Straight line | **Loop** (No: refine and search again) |
| Indexing lane | Same | Same |

### Verification trace (from the lecture)

Query: **"What is the name of patient and what is the name of doctors?"**

```mermaid
sequenceDiagram
    participant U as User
    participant A as Agent
    participant T as retriever_tool
    participant L as LLM answer

    U->>A: What is the name of patient and what is the name of doctors?
    A->>T: Call 1 - patient name and doctor name
    T-->>A: 4 chunks (mixed)
    A->>T: Call 2 - doctor name
    T-->>A: 4 chunks
    A->>T: Call 3 - patient name
    T-->>A: 4 chunks
    Note over A: Context is now accurate for both parts
    A->>L: Synthesize from all retrieved context
    L-->>U: Final answer
```

> *Takeaway:* the agent first tries a **combined** query, then **refines it into two focused ones**. This iterative behaviour is what a fixed pipeline can't do.

---

## 4. Annotated Python Code

### 4.1 Setup and imports

```python
# rag_ai_agent.ipynb
from dotenv import load_dotenv
load_dotenv()                                   # loads OPENAI_API_KEY from .env

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.vectorstores import InMemoryVectorStore
from langchain.tools import tool
from langchain.agents import create_agent
```

```bash
pip install langchain langchain-community langchain-openai langchain-text-splitters pypdf python-dotenv
```

### 4.2 Phase A: Indexing pipeline

```python
# 1. Load the PDF (one Document per page)
loader = PyPDFLoader("../data/medical_report.pdf")      # ⚠️ path as in your notebook
docs = loader.load()
print(len(docs))                                        # lecture: 9 pages

# 2. Split into chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(docs)
print(len(chunks))                                      # lecture: 26 chunks

# 3. Embedding model
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# 4. Embed every chunk and keep the vectors in memory
vector_store = InMemoryVectorStore.from_documents(chunks, embeddings)
```

> `InMemoryVectorStore` lives in **RAM**, so the index disappears when the notebook stops. For persistence, use a database-backed store such as Chroma.

### 4.3 The three core agent components

| Component | In this lecture |
|-----------|-----------------|
| **Tools** | `retriever_tool` (searches the vector store) |
| **LLM** | `ChatOpenAI` |
| **System prompt** | Instructions telling the agent how to use the tool |

### 4.4 The retriever tool

```python
@tool
def retriever_tool(query: str) -> str:
    """Search the medical report and return the most relevant passages.
    Use this tool whenever you need facts from the report. If the context
    is incomplete, call it again with a more specific query."""
    # ↑ The docstring is what the LLM reads to decide WHEN to call this tool.

    print(f"🔧 retriever_tool called with query: {query!r}")   # verification log

    results = vector_store.similarity_search(query=query, k=4)  # top-4 chunks
    return "\n\n".join(doc.page_content for doc in results)     # blank line between chunks
```

| Detail | Why it matters |
|--------|----------------|
| **`@tool`** | Turns the function into a LangChain tool the agent can call |
| **Docstring** | The model's only description of the tool, so write it clearly |
| **Type hint `query: str`** | Defines the tool's input schema |
| **`k=4`** | Retrieve the 4 most similar chunks per call |
| **`"\n\n".join(...)`** | Returns one string with chunks separated by blank lines |
| **Return type `str`** | The tool result goes back to the LLM as text |

> ⚠️ **A decorated tool is no longer a plain function.** Call it manually with **`.invoke()`**, not `retriever_tool("...")`:
>
> ```python
> print(retriever_tool.invoke({"query": "patient name"}))     # test the tool on its own
> ```

### 4.5 Create and invoke the agent

```python
llm = ChatOpenAI(model="MODEL_NAME")            # ⚠️ Verify: model used in the lecture

system_prompt = (
    "You are a helpful assistant that answers questions about a medical report. "
    "Use the retriever_tool to find information. If the question has several parts, "
    "search for each part separately and make sure you have accurate context before "
    "answering. Answer only from the retrieved context."
)                                               # ⚠️ Verify: wording from the lecture

agent = create_agent(
    model=llm,
    tools=[retriever_tool],                     # a LIST of tools
    system_prompt=system_prompt,
)

query = "What is the name of patient and what is the name of doctors?"

response = agent.invoke(
    {"messages": [{"role": "user", "content": query}]}
)

print(response["messages"][-1].content)         # last message = final answer
```

### 4.6 Verification trace

With the `print` inside the tool, the lecture's query shows **three tool calls**:

```text
🔧 retriever_tool called with query: 'patient name and doctor name'
🔧 retriever_tool called with query: 'doctor name'
🔧 retriever_tool called with query: 'patient name'
```

> The three queries come from the lecture. The `🔧 ...` print format is illustrative. The exact number and wording of calls is chosen by the LLM, so it can **vary between runs**.

**What this proves:** the agent started with a **combined** query, then **refined it into focused sub-queries** until it had accurate context for both the patient and the doctors.

### 4.7 Why `response["messages"][-1].content`?

`response["messages"]` holds the **whole trace**: user message, each tool call, each tool result, then the final AI message. The **last** one is the final answer.

---

## 5. Key Takeaways

### Key takeaways

- **Normal RAG = one retrieval.** Multi-part queries over mixed-domain data lose context at that single search.
- **Agentic RAG = an agent that loops:** decompose the query, call the retriever tool as many times as needed, aggregate the context, then answer.
- **Three components:** a **tool** (`@tool retriever_tool`), an **LLM** (`ChatOpenAI`) and a **system prompt**, wired together with `create_agent(model, tools=[...], system_prompt)`.
- **The docstring is the tool's interface.** The LLM decides when to call it from the description, and decorated tools are called manually with `.invoke()`.
- **Trade-off:** better answers for complex questions, at the cost of **more LLM and tool calls** (higher latency and cost) and **less predictable** behaviour.

> **Beyond the lecture (Extra Tip):** add guardrails for agent loops, such as a cap on tool calls or iterations, and evaluate the agent on multi-part questions to confirm the extra calls are worth the cost.