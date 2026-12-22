# 🌊 09 · Streaming

> Show the model's reply **as it is generated**, token by token, instead of waiting for the full response. Covers `stream()`, chunks, chains, FastAPI streaming and a brief look at agent streaming.

**Navigation:** ⬅️ [08-LCEL](08-LCEL.md) · Next ➡️ [10-Async](10-Async.md)

---

## 📑 Contents

1. [Why stream?](#1-why-stream)
2. [Streaming a model](#2-streaming-a-model)
3. [Understanding chunks](#3-understanding-chunks)
4. [Streaming a chain](#4-streaming-a-chain)
5. [Collecting the full text](#5-collecting-the-full-text)
6. [Streaming in a chat loop](#6-streaming-in-a-chat-loop)
7. [Streaming from FastAPI](#7-streaming-from-fastapi)
8. [Streaming agents (brief)](#8-streaming-agents-brief)
9. [Streaming vs non-streaming](#9-streaming-vs-non-streaming)
10. [Common mistakes](#10-common-mistakes)
11. [Quick summary](#11-quick-summary)

---

## 1. Why stream?

LLMs generate text **one token at a time**. Without streaming, the user stares at a blank screen until the whole reply is ready.

```mermaid
flowchart LR
    subgraph N["Without streaming"]
        N1["Send question"] --> N2["⏳ wait 8 seconds ..."] --> N3["Full answer appears"]
    end
    subgraph S["With streaming"]
        S1["Send question"] --> S2["First words after ~0.5s"] --> S3["Text keeps appearing"]
    end
```

| Benefit | Why it matters |
|---------|----------------|
| **Lower perceived latency** | The user sees progress immediately |
| **Better UX** | Feels like a live conversation |
| **Early cancel** | The user can stop a long reply |
| **Progress visibility** | Useful for long agent runs |

> Total generation time is about the same. Streaming just makes **time-to-first-word** much shorter.

---

## 2. Streaming a model

Use **`.stream()`** instead of `.invoke()`. It returns an iterator of chunks.

```python
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()
llm = init_chat_model("openai:MODEL_NAME")

for chunk in llm.stream("Write a 3-line poem about Python."):
    print(chunk.text, end="", flush=True)
```

**Output** appears gradually:

```
Python, so clear and kind,
Readable code for every mind,
Simple power, elegantly designed.
```

| Piece | Meaning |
|-------|---------|
| `for chunk in llm.stream(...)` | Loop over pieces as they arrive |
| `chunk.text` | The text in this piece |
| `end=""` | Don't add a newline after each piece |
| `flush=True` | Print immediately (don't wait for buffering) |

---

## 3. Understanding chunks

Each chunk is an **`AIMessageChunk`**: a small piece of an `AIMessage`.

```python
for chunk in llm.stream("Hi"):
    print(repr(chunk.text))
```

**Example output**

```
'Hello'
'!'
' How'
' can'
' I'
' help'
' you'
'?'
```

```mermaid
flowchart LR
    C1["'Hello'"] --> C2["'!'"] --> C3["' How'"] --> C4["' can I help?'"]
    C1 & C2 & C3 & C4 --> F["Combined = full reply"]
```

- Chunk sizes and counts vary by provider and model.
- Chunks can be added together: `chunk1 + chunk2` builds up a larger `AIMessageChunk`.

---

## 4. Streaming a chain

Chains stream **end to end**. With `StrOutputParser` at the end, you get **plain string pieces**.

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompt = ChatPromptTemplate.from_template("Explain {topic} in 3 sentences.")
chain = prompt | llm | StrOutputParser()

for piece in chain.stream({"topic": "embeddings"}):
    print(piece, end="", flush=True)
```

```mermaid
flowchart LR
    P["Prompt"] --> M["Model<br/>(streams chunks)"] --> O["StrOutputParser<br/>(passes strings through)"] --> U["Your loop receives pieces"]
```

> ⚠️ Some parsers (like those that need the **complete JSON**) can't output anything useful until the full reply is there. Streaming works best with text; structured outputs may arrive as partial or complete objects depending on the parser.

---

## 5. Collecting the full text

Show pieces live **and** keep the final string:

```python
full_text = ""

for piece in chain.stream({"topic": "tokens"}):
    print(piece, end="", flush=True)
    full_text += piece

print("\n\nLength:", len(full_text))
```

Or use a list and join (faster for long replies):

```python
pieces = []
for piece in chain.stream({"topic": "tokens"}):
    pieces.append(piece)
full_text = "".join(pieces)
```

---

## 6. Streaming in a chat loop

```python
history = [{"role": "system", "content": "You are a friendly assistant."}]

while True:
    query = input("You: ").strip()
    if not query:
        continue
    if query.lower() == "exit":
        break

    history.append({"role": "user", "content": query})

    print("AI: ", end="", flush=True)
    reply = ""
    for chunk in llm.stream(history):
        print(chunk.text, end="", flush=True)
        reply += chunk.text
    print("\n")

    history.append({"role": "ai", "content": reply})      # save the full reply as memory
```

> ✅ Streaming doesn't change memory logic: **collect the full reply, then append it** to the history.

---

## 7. Streaming from FastAPI

Send chunks to the browser as they are produced using **`StreamingResponse`**.

```python
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

app = FastAPI()

class ChatRequest(BaseModel):
    message: str

def token_generator(message: str):
    for piece in chain.stream({"topic": message}):       # chain from section 4
        yield piece                                      # send each piece to the client

@app.post("/chat/stream")
def chat_stream(req: ChatRequest):
    return StreamingResponse(token_generator(req.message), media_type="text/plain")
```

```mermaid
sequenceDiagram
    participant B as Browser
    participant F as FastAPI
    participant L as LLM
    B->>F: POST /chat/stream
    F->>L: chain.stream(...)
    L-->>F: piece 1
    F-->>B: piece 1
    L-->>F: piece 2
    F-->>B: piece 2
    Note over B: text appears live
```

| Detail | Note |
|--------|------|
| `yield` | Makes `token_generator` a **generator** (see `00-Python-Prerequisites`) |
| `media_type="text/plain"` | Raw text stream |
| For browsers using `EventSource` | Use **Server-Sent Events** (`text/event-stream`) with `data: ...\n\n` framing |
| Async apps | Use `astream` inside an `async def` generator (`10-Async`) |

---

## 8. Streaming agents (brief)

> **Extra Tip:** this goes beyond the model and chain basics above. Check the current docs for exact options.

Agents built with `create_agent` can stream **progress**, not just text. Agents expose `.stream()` with a `stream_mode`:

| `stream_mode` | You receive |
|---------------|-------------|
| `"updates"` | The state update after **each step** (model call, tool call) |
| `"messages"` | **Message tokens** as the model writes them |
| `"values"` | The **full state** after each step |

```python
for chunk in agent.stream(
    {"messages": [{"role": "user", "content": "What's the weather in Pune?"}]},
    stream_mode="updates",
):
    print(chunk)
```

```mermaid
flowchart LR
    A["Agent run"] --> U1["update: model asks for tool"] --> U2["update: tool result"] --> U3["update: final answer"]
```

---

## 9. Streaming vs non-streaming

| | `invoke` | `stream` |
|---|----------|----------|
| Returns | One complete result | Iterator of pieces |
| Time to first output | After the full reply | Very quick |
| Total time | About the same | About the same |
| Code | `result = chain.invoke(x)` | `for p in chain.stream(x): ...` |
| Good for | Scripts, APIs returning JSON, structured data | Chat UIs, long replies, progress display |
| Token usage info | Easy (`usage_metadata`) | May arrive only in the last chunk (provider-dependent) |

---

## 10. Common mistakes

| ❌ Mistake | ✅ Fix |
|-----------|--------|
| No `flush=True`, so output appears in bursts | Add `flush=True` |
| Printing `chunk` and seeing object clutter | Print `chunk.text` (or use `StrOutputParser` in chains) |
| Saving each chunk as a separate history message | Join the pieces and append **one** AI message |
| Using `return` in a FastAPI streaming generator | Use `yield` |
| Streaming into a parser that needs the full JSON | Use `invoke`, or a streaming-capable parser |
| Forgetting that errors can occur mid-stream | Wrap the loop in `try / except` |
| Expecting faster total time | Streaming improves **perceived** speed |

---

## 11. Quick summary

| Concept | One-liner |
|---------|-----------|
| **Streaming** | Receive output piece by piece as it's generated |
| **`.stream()`** | Returns an iterator of chunks |
| **`AIMessageChunk`** | One piece; use `chunk.text` |
| **Chain streaming** | Works end to end; `StrOutputParser` gives string pieces |
| **FastAPI** | `StreamingResponse` + a generator that `yield`s |
| **Memory + streaming** | Join the chunks, then save the full reply |
| **Why** | Lower time-to-first-word, better UX |

> ⭐ **Rule of thumb:** *Stream for anything a human reads live; use `invoke` for anything a program consumes.*