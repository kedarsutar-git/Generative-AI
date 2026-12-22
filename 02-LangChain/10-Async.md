# ⚡ 10 · Async

> Run many LLM calls **concurrently** with `ainvoke`, `astream` and `abatch`, use `asyncio.gather`, and serve requests efficiently from **async FastAPI** endpoints.

**Navigation:** ⬅️ [09-Streaming](09-Streaming.md)

---

## 📑 Contents

1. [Why async for LLM apps?](#1-why-async-for-llm-apps)
2. [Async basics refresher](#2-async-basics-refresher)
3. [Async methods in LangChain](#3-async-methods-in-langchain)
4. [`ainvoke`](#4-ainvoke)
5. [Concurrent calls with `asyncio.gather`](#5-concurrent-calls-with-asynciogather)
6. [`abatch`](#6-abatch)
7. [`astream`](#7-astream)
8. [Limiting concurrency](#8-limiting-concurrency)
9. [Async in notebooks](#9-async-in-notebooks)
10. [Async FastAPI endpoints](#10-async-fastapi-endpoints)
11. [Sync vs async: when to use which](#11-sync-vs-async-when-to-use-which)
12. [Common mistakes](#12-common-mistakes)
13. [Quick summary](#13-quick-summary)

---

## 1. Why async for LLM apps?

An LLM call is **I/O-bound**: your program mostly **waits** for the network. While it waits, the CPU is idle. Async lets other work run during that wait.

```mermaid
gantt
    title 3 LLM calls of 2 seconds each
    dateFormat  s
    axisFormat  %Ss
    section Sequential (≈ 6s)
    Call 1 :a1, 0, 2s
    Call 2 :a2, after a1, 2s
    Call 3 :a3, after a2, 2s
    section Concurrent (≈ 2s)
    Call 1 :b1, 0, 2s
    Call 2 :b2, 0, 2s
    Call 3 :b3, 0, 2s
```

| Situation | Benefit |
|-----------|---------|
| Many independent prompts | Finish in about the time of the slowest one |
| Web server with many users | One server handles many requests at once |
| Multi-step pipelines with parallel branches | Lower latency |

> ⚠️ Async helps with **waiting**, not **computing**. It won't speed up CPU-heavy work (local ML inference, big matrix maths).

---

## 2. Async basics refresher

| Keyword | Meaning |
|---------|---------|
| `async def` | Defines a **coroutine** function that can pause |
| `await` | Pause here until the result is ready, and let other tasks run |
| `asyncio.run(main())` | Start the **event loop** and run `main()` |
| `asyncio.gather(a, b, c)` | Run several awaitables **concurrently** |

```python
import asyncio

async def work(name):
    await asyncio.sleep(1)
    return name

async def main():
    print(await asyncio.gather(work("A"), work("B")))

asyncio.run(main())            # ['A', 'B'] after about 1 second
```

```mermaid
flowchart LR
    E(("Event loop")) --> T1["Task A: await"] 
    E --> T2["Task B: await"]
    E --> T3["Task C: await"]
    T1 & T2 & T3 --> R["Run whichever task is ready"]
```

---

## 3. Async methods in LangChain

Every Runnable (models, prompts, parsers, chains) has an **async twin** of each method:

| Sync | Async | Use |
|------|-------|-----|
| `invoke` | **`ainvoke`** | One call |
| `stream` | **`astream`** | Chunks (`async for`) |
| `batch` | **`abatch`** | Many inputs |

```mermaid
flowchart LR
    A["invoke"] --- B["ainvoke"]
    C["stream"] --- D["astream"]
    E["batch"] --- F["abatch"]
```

---

## 4. `ainvoke`

```python
import asyncio
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()
llm = init_chat_model("openai:MODEL_NAME")

async def main():
    response = await llm.ainvoke("Explain async in one sentence.")
    print(response.text)

asyncio.run(main())
```

> `await` is required: `llm.ainvoke(...)` alone only creates a **coroutine object**, not a result.

---

## 5. Concurrent calls with `asyncio.gather`

```python
import asyncio
import time
from langchain.chat_models import init_chat_model

llm = init_chat_model("openai:MODEL_NAME")

questions = ["What is Python?", "What is Java?", "What is Rust?"]

async def ask(q: str) -> str:
    response = await llm.ainvoke(q)
    return response.text

async def main():
    start = time.perf_counter()

    answers = await asyncio.gather(*(ask(q) for q in questions))   # all at once

    for q, a in zip(questions, answers):
        print(q, "→", a[:50])
    print(f"Total: {time.perf_counter() - start:.1f}s")

asyncio.run(main())
```

**Example output** (timing varies)

```
What is Python? → Python is a high-level programming language...
What is Java? → Java is a class-based, object-oriented...
What is Rust? → Rust is a systems programming language...
Total: 2.3s          # instead of roughly 3 x 2s sequentially
```

```mermaid
sequenceDiagram
    participant M as main()
    participant L as LLM API
    M->>L: ask(q1)
    M->>L: ask(q2)
    M->>L: ask(q3)
    Note over L: all three in flight together
    L-->>M: answer 2
    L-->>M: answer 1
    L-->>M: answer 3
    Note over M: gather returns results in the ORIGINAL order
```

> `gather` returns results in the **same order** as the inputs, even though they finish in a different order.

---

## 6. `abatch`

LangChain's built-in async batching:

```python
async def main():
    responses = await llm.abatch(["What is Python?", "What is Java?", "What is Rust?"])
    for r in responses:
        print(r.text[:50])

asyncio.run(main())
```

With a chain:

```python
chain = prompt | llm | StrOutputParser()

results = await chain.abatch([{"topic": "RAG"}, {"topic": "LCEL"}, {"topic": "agents"}])
```

| Approach | When |
|----------|------|
| `abatch([...])` | Simple: same chain, many inputs |
| `asyncio.gather(...)` | Flexible: different chains or custom logic |

---

## 7. `astream`

Stream chunks asynchronously with **`async for`**:

```python
async def main():
    async for chunk in llm.astream("Write a haiku-style line about async."):
        print(chunk.text, end="", flush=True)

asyncio.run(main())
```

For a chain:

```python
async for piece in chain.astream({"topic": "tokens"}):
    print(piece, end="", flush=True)
```

| Sync | Async |
|------|-------|
| `for chunk in llm.stream(x):` | `async for chunk in llm.astream(x):` |

---

## 8. Limiting concurrency

Firing hundreds of calls at once triggers **rate limits (429)**. Cap the number running together.

### Option A: built-in config

```python
results = await llm.abatch(prompts, config={"max_concurrency": 5})
```

### Option B: `asyncio.Semaphore`

```python
semaphore = asyncio.Semaphore(5)                 # at most 5 at once

async def ask_limited(q: str) -> str:
    async with semaphore:
        response = await llm.ainvoke(q)
        return response.text

answers = await asyncio.gather(*(ask_limited(q) for q in many_questions))
```

```mermaid
flowchart LR
    Q["100 questions"] --> S{"Semaphore<br/>5 slots"} --> L["LLM API<br/>(max 5 at a time)"]
```

---

## 9. Async in notebooks

Jupyter already runs an **event loop**, so `asyncio.run()` fails there. Use **top-level `await`** instead:

```python
# In a Jupyter cell:
response = await llm.ainvoke("Hello!")
print(response.text)
```

| Environment | How to run async code |
|-------------|----------------------|
| Python script | `asyncio.run(main())` |
| Jupyter / IPython | `await main()` directly in a cell |
| FastAPI | Declare the endpoint `async def` and `await` inside |

> If you see *"asyncio.run() cannot be called from a running event loop"*, you're in a notebook. Use `await`.

---

## 10. Async FastAPI endpoints

```python
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

class AskRequest(BaseModel):
    question: str

class AskResponse(BaseModel):
    answer: str

@app.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest):
    response = await llm.ainvoke(req.question)       # doesn't block other requests
    return {"answer": response.text}
```

```mermaid
flowchart LR
    U1["User A"] --> F["FastAPI event loop"]
    U2["User B"] --> F
    U3["User C"] --> F
    F --> L["LLM API<br/>(waiting)"]
    L --> F
    F -.->|"while A waits, B and C are handled"| F
```

### Async streaming endpoint

```python
from fastapi.responses import StreamingResponse

@app.post("/ask/stream")
async def ask_stream(req: AskRequest):
    async def generator():
        async for chunk in llm.astream(req.question):
            yield chunk.text
    return StreamingResponse(generator(), media_type="text/plain")
```

### `def` vs `async def` in FastAPI

| Your code uses | Endpoint |
|----------------|----------|
| `await llm.ainvoke(...)` (async library) | `async def` ✅ |
| `llm.invoke(...)` (blocking call) | Plain `def` (FastAPI runs it in a thread pool) |

> ⚠️ **Never call blocking code (`llm.invoke`, `time.sleep`, `requests.get`) inside `async def`.** It blocks the whole event loop and stalls **every** user.

---

## 11. Sync vs async: when to use which

| Situation | Choice |
|-----------|--------|
| Quick script, one call | Sync (`invoke`) |
| Many independent calls | **Async** (`gather` / `abatch`) |
| Web API with many users | **Async** endpoints |
| Streaming to many clients | **Async** (`astream`) |
| CPU-heavy local model inference | Not an async problem: use processes, workers or a GPU |
| Notebook experiments | `await` at top level |

```mermaid
flowchart TD
    Q{"Waiting on network I/O<br/>with other work available?"}
    Q -->|Yes| A["✅ Use async"]
    Q -->|"No, CPU-bound"| P["Use processes / workers / GPU"]
    Q -->|"Single simple call"| S["Sync is fine"]
```

---

## 12. Common mistakes

| ❌ Mistake | ✅ Fix |
|-----------|--------|
| Forgetting `await` (`llm.ainvoke(...)` returns a coroutine object) | `await llm.ainvoke(...)` |
| Awaiting in a loop, so calls run one by one | Use `asyncio.gather` or `abatch` |
| `asyncio.run()` inside Jupyter | Use top-level `await` |
| Blocking calls inside `async def` | Use async equivalents (`ainvoke`) |
| Launching hundreds of calls at once | `max_concurrency` or a `Semaphore` |
| Expecting async to speed up CPU work | It only overlaps **waiting** |
| Ignoring failures inside `gather` | Use `return_exceptions=True` to collect errors |
| Mixing sync and async checkpointers or tools carelessly | Use the async-capable versions in async apps |

### Loop vs gather

```python
# ❌ Sequential: ~6 seconds
answers = []
for q in questions:
    answers.append(await ask(q))

# ✅ Concurrent: ~2 seconds
answers = await asyncio.gather(*(ask(q) for q in questions))
```

### Handling errors in `gather`

```python
results = await asyncio.gather(*(ask(q) for q in questions), return_exceptions=True)

for q, r in zip(questions, results):
    if isinstance(r, Exception):
        print(q, "→ failed:", r)
    else:
        print(q, "→", r[:40])
```

---

## 13. Quick summary

| Concept | One-liner |
|---------|-----------|
| **Why async** | LLM calls are mostly waiting; async overlaps the waiting |
| **`ainvoke` / `astream` / `abatch`** | Async versions of `invoke` / `stream` / `batch` |
| **`await`** | Required to get the actual result |
| **`asyncio.gather`** | Run many calls concurrently; results keep input order |
| **`max_concurrency` / `Semaphore`** | Respect rate limits |
| **Notebook** | Use top-level `await` |
| **FastAPI** | `async def` + `await llm.ainvoke(...)` |
| **Rule** | Never block the event loop |

> ⭐ **Rule of thumb:** *Use async when you have many independent LLM calls or many users, and always `await` the async methods.*