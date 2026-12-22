# 🧠 05 · Models

> How to create and call **chat models** and **embedding models** in LangChain: initialization, parameters, messages, response objects, and the three calling styles (`invoke`, `stream`, `batch`).

**Navigation:** ⬅️ [04-Introduction](04-Introduction.md) · Next ➡️ [06-Prompt-Templates](06-Prompt-Templates.md)

---

## 📑 Contents

1. [Model types](#1-model-types)
2. [Creating a chat model](#2-creating-a-chat-model)
3. [Model parameters](#3-model-parameters)
4. [Messages](#4-messages)
5. [The response object (`AIMessage`)](#5-the-response-object-aimessage)
6. [`invoke`, `stream`, `batch`](#6-invoke-stream-batch)
7. [Switching providers](#7-switching-providers)
8. [Embedding models](#8-embedding-models)
9. [Handling errors, retries & timeouts](#9-handling-errors-retries--timeouts)
10. [Common mistakes](#10-common-mistakes)
11. [Quick summary](#11-quick-summary)

---

## 1. Model types

| Type | Input → Output | Used for |
|------|----------------|----------|
| **Chat model** | messages → `AIMessage` | Chatbots, reasoning, agents (the default today) |
| **LLM** (text-in, text-out) | string → string | Older completion-style interface |
| **Embedding model** | text → vector (list of numbers) | Search, RAG, similarity |

```mermaid
flowchart LR
    T1["Messages / text"] --> CM["Chat model"] --> R1["AIMessage"]
    T2["Text"] --> EM["Embedding model"] --> V["[0.12, -0.8, 0.33, ...]"]
```

---

## 2. Creating a chat model

### Option A: `init_chat_model` (provider-agnostic)

```python
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()

llm = init_chat_model("openai:MODEL_NAME")         # format: "provider:model-name"
```

### Option B: provider class

```python
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI

llm = ChatOpenAI(model="MODEL_NAME")
llm = ChatAnthropic(model="MODEL_NAME")
llm = ChatGroq(model="MODEL_NAME")
llm = ChatGoogleGenerativeAI(model="MODEL_NAME")
```

| | `init_chat_model` | Provider class |
|---|-------------------|----------------|
| Switching providers | Change one string | Change import and class |
| Provider-specific options | Passed as extra arguments | Fully typed constructor |
| Best for | Flexible, portable code | When you need provider-specific features |

> 📝 Replace `MODEL_NAME` with a current model from the provider's docs. Each provider needs its own package (`langchain-openai`, ...) and API key variable.

---

## 3. Model parameters

```python
llm = init_chat_model(
    "openai:MODEL_NAME",
    temperature=0,
    max_tokens=300,
    timeout=30,
    max_retries=2,
)
```

| Parameter | Meaning | Tip |
|-----------|---------|-----|
| `temperature` | Randomness. `0` = focused and repeatable, higher = more varied | `0` for extraction and facts, `0.7+` for creative writing |
| `max_tokens` | Cap on **reply length** | Controls cost and verbosity |
| `timeout` | Seconds to wait for a response | Always set in apps |
| `max_retries` | Automatic retries on transient errors | `2` or `3` is typical |

```mermaid
flowchart LR
    A["temperature = 0"] --> B["Same question → nearly the same answer"]
    C["temperature = 1"] --> D["Same question → varied answers"]
```

> Some models (especially reasoning models) restrict or ignore certain parameters. If you get a parameter error, check that model's docs.

---

## 4. Messages

Chat models take a **list of messages**, each with a **role**.

| Message class | Role | Purpose |
|---------------|------|---------|
| `SystemMessage` | `system` | Sets behaviour: "You are a helpful tutor" |
| `HumanMessage` | `user` / `human` | The user's input |
| `AIMessage` | `ai` / `assistant` | The model's earlier replies |
| `ToolMessage` | `tool` | The result of a tool call |

### Three equivalent ways to send input

```python
from langchain_core.messages import SystemMessage, HumanMessage

# 1. A plain string (becomes one HumanMessage)
llm.invoke("What is Python?")

# 2. A list of dicts
llm.invoke([
    {"role": "system", "content": "You are a helpful tutor."},
    {"role": "user",   "content": "What is Python?"},
])

# 3. A list of message objects
llm.invoke([
    SystemMessage(content="You are a helpful tutor."),
    HumanMessage(content="What is Python?"),
])
```

```mermaid
flowchart LR
    S["SystemMessage<br/>'You are a tutor'"] --> L["messages list"]
    H["HumanMessage<br/>'What is Python?'"] --> L
    L --> M["Chat model"] --> A["AIMessage"]
```

> Multi-turn conversations are just a **longer list** of messages: the model has no memory except what you send.

---

## 5. The response object (`AIMessage`)

```python
response = llm.invoke("Explain APIs in one sentence.")
```

| Attribute | What it holds |
|-----------|---------------|
| `response.text` | The reply as a **plain string** |
| `response.content` | The raw content (a string, or a list of content blocks for multimodal or reasoning models) |
| `response.usage_metadata` | Token counts: `input_tokens`, `output_tokens`, `total_tokens` |
| `response.response_metadata` | Provider details: model name, finish reason, etc. |
| `response.tool_calls` | Tool calls the model requested (used by agents) |

```python
print(response.text)
print(response.usage_metadata)
```

**Example output**

```
An API is a set of rules that lets one program talk to another.
{'input_tokens': 14, 'output_tokens': 16, 'total_tokens': 30}
```

> 💡 Use `.text` when you want a string. `.content` can be a list for some models.

---

## 6. `invoke`, `stream`, `batch`

### `invoke`: one input, one output

```python
response = llm.invoke("Name a Python web framework.")
print(response.text)
```

### `stream`: output in chunks

```python
for chunk in llm.stream("Write a short poem about Python."):
    print(chunk.text, end="", flush=True)
```

(Full coverage in `09-Streaming`.)

### `batch`: many inputs at once

```python
questions = ["What is Python?", "What is Java?", "What is Rust?"]

responses = llm.batch(questions)

for r in responses:
    print(r.text[:60])
```

Limit concurrency to respect rate limits:

```python
responses = llm.batch(questions, config={"max_concurrency": 2})
```

| Method | Input | Output | Best for |
|--------|-------|--------|----------|
| `invoke` | 1 prompt | 1 `AIMessage` | Single calls |
| `stream` | 1 prompt | Iterator of chunks | Chat UIs |
| `batch` | List of prompts | List of `AIMessage` | Processing many items |

```mermaid
flowchart LR
    I["invoke"] --> R1["wait → full reply"]
    S["stream"] --> R2["chunk, chunk, chunk..."]
    B["batch"] --> R3["[reply1, reply2, reply3]"]
```

---

## 7. Switching providers

Because every chat model follows the same interface, the rest of your code **doesn't change**:

```python
def ask(llm, question):
    return llm.invoke(question).text

ask(init_chat_model("openai:MODEL_NAME"), "What is RAG?")
ask(init_chat_model("anthropic:MODEL_NAME"), "What is RAG?")
ask(init_chat_model("groq:MODEL_NAME"), "What is RAG?")
```

---

## 8. Embedding models

An **embedding model** converts text into a **vector** so that similar meanings have similar vectors.

```python
from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings(model="EMBEDDING_MODEL_NAME")

vector = embeddings.embed_query("What is machine learning?")
print(len(vector))                      # e.g. 1536 numbers (depends on the model)

vectors = embeddings.embed_documents(["Doc one", "Doc two"])
print(len(vectors))                     # 2
```

| Method | Input | Output |
|--------|-------|--------|
| `embed_query(text)` | One string | One vector |
| `embed_documents(list)` | List of strings | List of vectors |

```mermaid
flowchart LR
    T["'cat'"] --> E["Embedding model"] --> V1["[0.2, 0.9, ...]"]
    T2["'kitten'"] --> E --> V2["[0.21, 0.88, ...] (close)"]
    T3["'car'"] --> E --> V3["[0.8, 0.1, ...] (far)"]
```

> Used later for RAG: store vectors in a vector store and search by similarity.

---

## 9. Handling errors, retries & timeouts

| Error | Likely cause | Fix |
|-------|--------------|-----|
| Authentication / 401 | Wrong or missing key | Check the `.env` variable name |
| Model not found / 404 | Wrong model name | Check the provider's current model list |
| Rate limit / 429 | Too many requests | `max_retries`, lower `max_concurrency`, wait |
| Timeout | Slow response | Raise `timeout`, retry |

```python
try:
    response = llm.invoke("Hello")
except Exception as e:
    print("LLM call failed:", e)
```

> LangChain can also add retries and fallbacks at the chain level: `.with_retry()` and `.with_fallbacks([...])` (see `08-LCEL`).

---

## 10. Common mistakes

| ❌ Mistake | ✅ Fix |
|-----------|--------|
| Printing `response` and getting a messy object | Print `response.text` |
| Expecting memory between `invoke` calls | Send the history yourself, or use an agent with a checkpointer |
| Hard-coding the provider everywhere | Use `init_chat_model` and keep the model in one place |
| Not setting `max_tokens` / `timeout` | Set them in apps to control cost and hangs |
| Wrong key variable name for the provider | `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GROQ_API_KEY`, `GOOGLE_API_KEY` |
| Using an outdated model name | Check the provider's current model list |

---

## 11. Quick summary

| Concept | One-liner |
|---------|-----------|
| **Chat model** | messages → `AIMessage` |
| **Embedding model** | text → vector |
| **`init_chat_model("provider:model")`** | Portable way to create a chat model |
| **Parameters** | `temperature`, `max_tokens`, `timeout`, `max_retries` |
| **Messages** | System / Human / AI / Tool |
| **`response.text`** | The reply string |
| **`usage_metadata`** | Token counts for cost tracking |
| **`invoke` / `stream` / `batch`** | One, chunks, many |

> ⭐ **Rule of thumb:** *Create the model once, use the same interface everywhere, and read the answer from `.text`.*