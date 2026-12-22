# ⛓️ 08 · LCEL (LangChain Expression Language)

> Build pipelines by connecting components with the **pipe operator `|`**: `prompt | model | parser`. Covers Runnables, parallel branches, passthrough, custom functions, retries and fallbacks.

**Navigation:** ⬅️ [07-Output-Parsers](07-Output-Parsers.md) · Next ➡️ [09-Streaming](09-Streaming.md)

---

## 📑 Contents

1. [What is LCEL?](#1-what-is-lcel)
2. [The Runnable interface](#2-the-runnable-interface)
3. [The pipe operator `|`](#3-the-pipe-operator-)
4. [How data flows](#4-how-data-flows)
5. [`RunnableParallel`](#5-runnableparallel)
6. [`RunnablePassthrough`](#6-runnablepassthrough)
7. [`RunnableLambda`](#7-runnablelambda)
8. [Routing / branching](#8-routing--branching)
9. [Retries & fallbacks](#9-retries--fallbacks)
10. [`invoke`, `stream`, `batch` on chains](#10-invoke-stream-batch-on-chains)
11. [Complete example](#11-complete-example)
12. [Common mistakes](#12-common-mistakes)
13. [Quick summary](#13-quick-summary)

---

## 1. What is LCEL?

**LCEL** is a short, declarative way to **compose** LangChain components into a pipeline.

```python
chain = prompt | llm | parser
```

| Benefit | Why |
|---------|-----|
| **Short & readable** | One line describes the whole flow |
| **Uniform methods** | Every chain has `invoke`, `stream`, `batch` and async versions |
| **Streaming built in** | Chains stream end to end |
| **Easy to modify** | Swap the model or parser without touching the rest |
| **Observable** | Works with LangSmith tracing |

---

## 2. The Runnable interface

Prompts, models, parsers, retrievers and chains are all **Runnables**, so they share one interface:

| Method | Meaning | Async |
|--------|---------|-------|
| `invoke(input)` | One input → one output | `ainvoke` |
| `stream(input)` | Output in chunks | `astream` |
| `batch([inputs])` | Many inputs | `abatch` |

```mermaid
flowchart LR
    A["Prompt template<br/>(Runnable)"] --> B["Chat model<br/>(Runnable)"] --> C["Parser<br/>(Runnable)"]
    A & B & C -.-> D["All have invoke / stream / batch"]
```

> Because they share one interface, the **output of one fits the input of the next**.

---

## 3. The pipe operator `|`

`a | b` means: *run `a`, then send its output into `b`*. The result is a new Runnable (a `RunnableSequence`).

```python
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()
llm = init_chat_model("openai:MODEL_NAME")

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful tutor."),
    ("human",  "Explain {topic} in two sentences."),
])

chain = prompt | llm | StrOutputParser()

print(chain.invoke({"topic": "embeddings"}))
```

**Example output**

```
Embeddings turn text into lists of numbers that capture meaning. Similar texts get similar numbers, which makes semantic search possible.
```

---

## 4. How data flows

```mermaid
flowchart LR
    I["{'topic': 'embeddings'}<br/>dict"] --> P["ChatPromptTemplate<br/>→ PromptValue (messages)"]
    P --> M["Chat model<br/>→ AIMessage"]
    M --> O["StrOutputParser<br/>→ str"]
    O --> R["'Embeddings turn text...'"]
```

| Step | Input type | Output type |
|------|-----------|-------------|
| Prompt | `dict` | `PromptValue` |
| Model | `PromptValue` / messages | `AIMessage` |
| Parser | `AIMessage` | `str` |

> 🔎 **Debug tip:** run each step separately to see the data at each stage:
> `prompt.invoke(...)`, then `llm.invoke(that)`, then `parser.invoke(that)`.

---

## 5. `RunnableParallel`

Run **several chains at the same time** on the **same input**; results come back as a **dict**.

```python
from langchain_core.runnables import RunnableParallel

summary_chain = (
    ChatPromptTemplate.from_template("Summarize in one sentence: {text}")
    | llm | StrOutputParser()
)
keywords_chain = (
    ChatPromptTemplate.from_template("List 3 keywords for: {text}")
    | llm | StrOutputParser()
)

parallel = RunnableParallel(summary=summary_chain, keywords=keywords_chain)

result = parallel.invoke({"text": "LangChain is a framework for building LLM apps."})
print(result["summary"])
print(result["keywords"])
```

A plain dict inside a chain is also converted to a `RunnableParallel`:

```python
chain = {"summary": summary_chain, "keywords": keywords_chain} | some_next_step
```

```mermaid
flowchart LR
    IN["{'text': ...}"] --> A["summary_chain"]
    IN --> B["keywords_chain"]
    A --> OUT["{'summary': ..., 'keywords': ...}"]
    B --> OUT
```

> ⚡ Both branches run **concurrently**, so total time is about the slower branch, not the sum.

---

## 6. `RunnablePassthrough`

Passes the input **unchanged**, which is handy when you need the original input **alongside** another result (e.g. RAG: pass the question through while retrieving context).

```python
from langchain_core.runnables import RunnablePassthrough

chain = {
    "context": retriever,                    # runs the retriever on the question
    "question": RunnablePassthrough(),       # passes the original question unchanged
} | prompt | llm | StrOutputParser()

chain.invoke("What is the refund policy?")
```

```mermaid
flowchart LR
    Q["question"] --> R["retriever → context"]
    Q --> PT["RunnablePassthrough → question"]
    R & PT --> P["{context, question} → prompt"]
```

### `RunnablePassthrough.assign(...)`

Keep the input **and add new keys**:

```python
chain = RunnablePassthrough.assign(upper=lambda x: x["text"].upper())
print(chain.invoke({"text": "hello"}))
```

**Output**

```
{'text': 'hello', 'upper': 'HELLO'}
```

---

## 7. `RunnableLambda`

Wrap **any Python function** as a Runnable so it can sit inside a chain.

```python
from langchain_core.runnables import RunnableLambda

def word_count(text: str) -> int:
    return len(text.split())

chain = prompt | llm | StrOutputParser() | RunnableLambda(word_count)

print(chain.invoke({"topic": "tokens"}))      # e.g. 24
```

> A plain function placed after `|` is **automatically wrapped**: `chain | word_count` also works. Use `RunnableLambda` explicitly when you want clarity.

---

## 8. Routing / branching

Choose a different path depending on the input:

```python
from langchain_core.runnables import RunnableLambda

def route(info: dict):
    if info["type"] == "math":
        return math_chain
    return general_chain

router = RunnableLambda(route)
router.invoke({"type": "math", "question": "What is 12 * 8?"})
```

Returning a Runnable from a `RunnableLambda` runs it, which is a simple, flexible way to branch.

```mermaid
flowchart TD
    IN["Input"] --> R{"route()"}
    R -->|"type == math"| M["math_chain"]
    R -->|"otherwise"| G["general_chain"]
```

> LangChain also has `RunnableBranch` for condition/runnable pairs, but a `RunnableLambda` router is often simpler.

---

## 9. Retries & fallbacks

### Retry on failure

```python
robust_llm = llm.with_retry(stop_after_attempt=3)
chain = prompt | robust_llm | StrOutputParser()
```

### Fallback to another model

```python
primary  = init_chat_model("openai:MODEL_NAME")
backup   = init_chat_model("anthropic:MODEL_NAME")

llm = primary.with_fallbacks([backup])         # if primary fails, try backup
```

```mermaid
flowchart LR
    I["Input"] --> P["Primary model"]
    P -->|"✅ success"| O["Output"]
    P -->|"❌ error"| B["Fallback model"] --> O
```

| Method | Purpose |
|--------|---------|
| `.with_retry()` | Re-run on transient errors |
| `.with_fallbacks([...])` | Use alternatives if the main runnable fails |
| `.bind(**kwargs)` | Pre-set call arguments (e.g. `stop`) |
| `.with_config({...})` | Attach config such as tags or run name |

---

## 10. `invoke`, `stream`, `batch` on chains

The same chain supports all three:

```python
chain = prompt | llm | StrOutputParser()

# one
print(chain.invoke({"topic": "RAG"}))

# many
print(chain.batch([{"topic": "RAG"}, {"topic": "LCEL"}]))

# streaming (strings, thanks to StrOutputParser)
for piece in chain.stream({"topic": "agents"}):
    print(piece, end="", flush=True)
```

| Method | Returns |
|--------|---------|
| `invoke` | One final output |
| `batch` | List of outputs |
| `stream` | Iterator of output pieces |
| `ainvoke` / `abatch` / `astream` | Async equivalents (`10-Async`) |

---

## 11. Complete example

**Task:** explain a topic, then also produce a 3-item quiz idea list, **in parallel**.

```python
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel

load_dotenv()
llm = init_chat_model("openai:MODEL_NAME", temperature=0.3)
parser = StrOutputParser()

explain = (
    ChatPromptTemplate.from_template("Explain {topic} to a beginner in 3 sentences.")
    | llm | parser
)
quiz = (
    ChatPromptTemplate.from_template("Write 3 short quiz questions about {topic}.")
    | llm | parser
)

study_pack = RunnableParallel(explanation=explain, quiz=quiz)

result = study_pack.invoke({"topic": "vector databases"})
print("EXPLANATION:\n", result["explanation"])
print("\nQUIZ:\n", result["quiz"])
```

```mermaid
flowchart LR
    IN["{'topic': 'vector databases'}"] --> E["explain chain"]
    IN --> Q["quiz chain"]
    E --> OUT["{'explanation': ..., 'quiz': ...}"]
    Q --> OUT
```

---

## 12. Common mistakes

| ❌ Mistake | ✅ Fix |
|-----------|--------|
| Passing a string to a prompt that needs a dict | `chain.invoke({"topic": "..."})` |
| Mismatched input keys (`{topic}` vs `"subject"`) | Dict keys must match template variables |
| Forgetting the parser, so the output is an `AIMessage` | Add `\| StrOutputParser()` |
| Using `.content` after a Pydantic parser | The output is already an object |
| Expecting parallel branches to share results | Each branch gets the **same input** and runs independently |
| Using `RunnableLambda` on a function with several arguments | The function takes **one** input (use a dict) |
| Not inspecting intermediate steps | Run each component separately, or use LangSmith |

---

## 13. Quick summary

| Concept | One-liner |
|---------|-----------|
| **LCEL** | Compose Runnables with `\|` |
| **Runnable** | Common interface: `invoke`, `stream`, `batch` (+ async) |
| **`a \| b`** | Run `a`, feed its output to `b` |
| **`RunnableParallel`** | Run branches on the same input; return a dict |
| **`RunnablePassthrough`** | Forward the input unchanged (or `.assign` new keys) |
| **`RunnableLambda`** | Wrap a Python function as a step |
| **`with_retry` / `with_fallbacks`** | Resilience for model calls |

> ⭐ **Rule of thumb:** *Start with `prompt | llm | parser`. Add parallel, passthrough and lambda steps only when you need them.*