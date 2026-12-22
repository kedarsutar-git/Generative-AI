# 🧠 Adding Memory to an LLM: Manual vs Automatic (LangChain + Gemini)

> LLMs forget everything between calls. The simplest way to give a model memory is to **keep a list of messages and send the whole list every time**. These notes show two hands-on versions using **LangChain** and **Google Gemini**:
>
> 1. **Manual memory:** you write the conversation by hand.
> 2. **Automatic memory:** a loop appends every user and AI message to a history list for you.

---

## 📑 Table of Contents

1. [Why memory is needed](#1-why-memory-is-needed)
2. [Setup](#2-setup)
3. [Without memory (the problem)](#3-without-memory-the-problem)
4. [Part 1: Manual memory](#4-part-1-manual-memory)
5. [Message format and roles](#5-message-format-and-roles)
6. [Part 2: Automatic memory (chat loop)](#6-part-2-automatic-memory-chat-loop)
7. [How the history grows](#7-how-the-history-grows)
8. [Manual vs Automatic](#8-manual-vs-automatic)
9. [Limitations of this approach](#9-limitations-of-this-approach)
10. [Improvements](#10-improvements)
11. [Where to go next](#11-where-to-go-next)
12. [Common mistakes](#12-common-mistakes)
13. [Quick summary](#13-quick-summary)

---

## 1. Why memory is needed

An LLM is **stateless**: every `invoke()` call is independent, and the model does not remember earlier calls.

```mermaid
sequenceDiagram
    participant U as You
    participant M as LLM
    U->>M: "My name is Kedar"
    M-->>U: "Nice to meet you!"
    Note over M: ❌ nothing saved
    U->>M: "What is my name?"
    M-->>U: "I don't know"
```

**The fix:** store the earlier messages yourself and **send them again** with the new question.

```mermaid
flowchart LR
    H[("history list<br/>old messages")] --> P["old messages + new question"]
    N["New question"] --> P
    P --> L["LLM"] --> A["Answer"]
    A -->|"append"| H
    N -->|"append"| H
```

---

## 2. Setup

Install the libraries:

```bash
pip install langchain-google-genai python-dotenv
```

Create a `.env` file in your project folder with your Gemini API key:

```
GOOGLE_API_KEY=your_api_key_here
```

> 🔒 **Never push `.env` to GitHub.** Add `.env` to your `.gitignore` file.

Load the key and create the model:

```python
from dotenv import load_dotenv
load_dotenv()
```

**Output**

```
True
```

`True` means the `.env` file was found and loaded.

```python
from langchain_google_genai import ChatGoogleGenerativeAI

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
```

> 📝 Model names change over time. If you get a "model not found" error, check Google's current list of Gemini model names and replace the `model=` value.

```mermaid
flowchart LR
    ENV[".env file<br/>GOOGLE_API_KEY"] -->|"load_dotenv()"| OS["Environment variables"]
    OS --> LLM["ChatGoogleGenerativeAI<br/>(Gemini)"]
```

---

## 3. Without memory (the problem)

```python
llm.invoke("Hello, my name is Kedar")
result = llm.invoke("What is my name?")
print(result.text)
```

**Example output** (wording varies)

```
I don't have access to your name. Could you tell me?
```

The second call knows nothing about the first one.

---

## 4. Part 1: Manual memory

Here **you write the whole conversation yourself** as a list of messages, then send it in one call:

```python
prompts = [
    {"role": "user", "content": "Hello, My name is kedar"},
    {"role": "ai",   "content": "Hello Kedar! It's nice to meet you. How can I help you today?"},
    {"role": "user", "content": "What is my name ?"}
]

result = llm.invoke(prompts)
print(result.text)
```

**Output**

```
Your name is Kedar!
```

The model answers correctly because the **name is inside the prompt it received**.

```mermaid
flowchart TD
    A["user: Hello, My name is kedar"] --> L["prompts list"]
    B["ai: Hello Kedar! It's nice to meet you..."] --> L
    C["user: What is my name ?"] --> L
    L --> M["llm.invoke(prompts)"]
    M --> R["'Your name is Kedar!'"]
```

> 💡 The model never "remembered" anything. It **read the earlier lines** in the same request.

### Proof: remove the first two messages

```python
llm.invoke([{"role": "user", "content": "What is my name ?"}]).text
```

**Example output**

```
I don't know your name yet. What should I call you?
```

Same question, but **no history** means **no memory**.

---

## 5. Message format and roles

Each message is a dictionary with a **role** and **content**:

```python
{"role": "user", "content": "Hello"}
```

| Role | Who speaks | Notes |
|------|-----------|-------|
| `"user"` (or `"human"`) | The person | Your questions |
| `"ai"` (or `"assistant"`) | The model | Earlier model replies |
| `"system"` | The developer | Rules and behaviour (e.g. "Answer briefly") |

The same conversation using LangChain message classes:

```python
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

prompts = [
    SystemMessage(content="You are a friendly assistant."),
    HumanMessage(content="Hello, My name is kedar"),
    AIMessage(content="Hello Kedar! It's nice to meet you. How can I help you today?"),
    HumanMessage(content="What is my name ?"),
]
print(llm.invoke(prompts).text)
```

> ✅ Dictionaries and message classes are interchangeable. Dictionaries are shorter; classes are more explicit.

### What `invoke()` returns

```python
result = llm.invoke(prompts)
```

`result` is an **`AIMessage`**:

| Attribute | Meaning |
|-----------|---------|
| `result.text` | The reply as plain text (used in these notes) |
| `result.content` | The raw content of the reply |
| `result.response_metadata` | Extra details (finish reason, etc.) |

---

## 6. Part 2: Automatic memory (chat loop)

Writing the history by hand does not scale. Instead, use a **`while` loop** that adds every message to a `history` list automatically:

```python
history = []

while True:
    query = input("User: ")

    if query.lower() == "exit":
        print("Nice to meet you !")
        break

    history.append({"role": "user", "content": query})   # 1. save the user message
    res = llm.invoke(history)                            # 2. send ALL history

    history.append({"role": "ai", "content": res.text})  # 3. save the AI reply

    print(f"AI : {res.text}\n")
```

### Example session

> The loop runs in your notebook or terminal. The text below is an **illustrative** run; the AI's wording will vary.

```
User: hii
AI : Hi there! How can I help you today?

User: My name is Kedar
AI : Nice to meet you, Kedar! What can I do for you?

User: What is my name?
AI : Your name is Kedar.

User: exit
Nice to meet you !
```

### How the loop works

```mermaid
flowchart TD
    S(["history = []"]) --> I["query = input('User: ')"]
    I --> E{"query == 'exit'?"}
    E -->|Yes| B(["print message, break"])
    E -->|No| U["history.append(user message)"]
    U --> L["res = llm.invoke(history)"]
    L --> A["history.append(ai message)"]
    A --> P["print(AI reply)"]
    P --> I
```

### Line by line

| Code | What it does |
|------|--------------|
| `history = []` | Empty memory at the start |
| `while True:` | Keep chatting until we `break` |
| `input("User: ")` | Read what the user types |
| `query.lower() == "exit"` | `.lower()` makes `Exit`, `EXIT`, `exit` all work |
| `history.append({"role": "user", ...})` | Save the user's message |
| `llm.invoke(history)` | Send the **whole** history, not just the last message |
| `history.append({"role": "ai", ...})` | Save the model's reply so it is remembered next turn |
| `print(f"AI : {res.text}\n")` | Show the reply (`\n` adds a blank line) |

---

## 7. How the history grows

After each turn, the list gets **two more messages**: one from the user and one from the AI.

**After turn 1** (`"hii"`):

```python
[
  {"role": "user", "content": "hii"},
  {"role": "ai",   "content": "Hi there! How can I help you today?"},
]
```

**After turn 2** (`"My name is Kedar"`):

```python
[
  {"role": "user", "content": "hii"},
  {"role": "ai",   "content": "Hi there! How can I help you today?"},
  {"role": "user", "content": "My name is Kedar"},
  {"role": "ai",   "content": "Nice to meet you, Kedar! What can I do for you?"},
]
```

**On turn 3** (`"What is my name?"`) the model receives **5 messages**, including the one with the name.

```mermaid
flowchart LR
    T1["Turn 1<br/>sends 1 message"] --> T2["Turn 2<br/>sends 3 messages"]
    T2 --> T3["Turn 3<br/>sends 5 messages"]
    T3 --> T4["Turn 4<br/>sends 7 messages"]
    T4 --> TN["Turn N<br/>sends 2N-1 messages"]
```

| Turn | Messages sent to the model |
|------|---------------------------|
| 1 | 1 |
| 2 | 3 |
| 3 | 5 |
| N | 2N − 1 |

> ⚠️ Every turn re-sends everything. That is why long chats get **slower and more expensive**.

---

## 8. Manual vs Automatic

| | **Manual memory** | **Automatic memory (loop)** |
|---|-------------------|-----------------------------|
| Who writes the history? | You, by hand | The code, using `append()` |
| User input | Fixed in the code | Typed with `input()` |
| Number of turns | Fixed | Unlimited, until `exit` |
| Use for | Understanding how memory works | A real chatbot in a notebook or terminal |
| Needs a loop? | No | Yes |
| Survives restart? | No | No |

```mermaid
flowchart LR
    subgraph MAN["✍️ Manual"]
        M1["You write all messages"] --> M2["invoke() once"]
    end
    subgraph AUTO["🔁 Automatic"]
        A1["input()"] --> A2["append user"] --> A3["invoke(history)"] --> A4["append AI"] --> A1
    end
```

---

## 9. Limitations of this approach

| ❌ Limitation | Why it matters |
|--------------|----------------|
| **Lost on restart** | `history` lives in RAM; closing the notebook erases it |
| **Grows forever** | Eventually hits the model's **token / context limit**, and costs more |
| **One global list** | In a web app, every user would share the same memory |
| **No system message** | The model has no fixed instructions or personality |
| **No error handling** | An API error or empty input stops or confuses the loop |

---

## 10. Improvements

### 10.1 Add a system message

```python
history = [
    {"role": "system", "content": "You are a friendly assistant. Keep answers short."}
]
```

### 10.2 Ignore empty input

```python
query = input("User: ").strip()
if not query:
    continue
```

### 10.3 Limit the history (keep the last N messages)

```python
MAX_MESSAGES = 10

messages_to_send = [history[0]] + history[-MAX_MESSAGES:]   # system message + last 10
res = llm.invoke(messages_to_send)
```

```mermaid
flowchart LR
    H["Full history (100 messages)"] --> T["system message<br/>+ last 10 messages"] --> L["LLM"]
```

> The trade-off: the model **forgets** anything older than the window.

### 10.4 Save and load the history (survive restarts)

```python
import json

# save
with open("history.json", "w") as f:
    json.dump(history, f)

# load
with open("history.json") as f:
    history = json.load(f)
```

### 10.5 Handle errors

```python
try:
    res = llm.invoke(history)
except Exception as e:
    print("Error:", e)
    history.pop()          # remove the user message that failed
    continue
```

### 10.6 A nicer exit message

```python
if query.lower() == "exit":
    print("Goodbye! 👋")
    break
```

### 10.7 The improved loop (all together)

```python
import json
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

MAX_MESSAGES = 10
history = []                                   # only user / ai messages
system = {"role": "system", "content": "You are a friendly assistant. Keep answers short."}

while True:
    query = input("User: ").strip()
    if not query:
        continue
    if query.lower() == "exit":
        print("Goodbye! 👋")
        break

    history.append({"role": "user", "content": query})

    try:
        res = llm.invoke([system] + history[-MAX_MESSAGES:])
    except Exception as e:
        print("Error:", e)
        history.pop()
        continue

    history.append({"role": "ai", "content": res.text})
    print(f"AI : {res.text}\n")

with open("history.json", "w") as f:
    json.dump(history, f)
```

---

## 11. Where to go next

This list-of-messages approach is the **foundation** of every memory feature in LangChain. The next steps build on the same idea:

```mermaid
flowchart LR
    A["Manual list<br/>(these notes)"] --> B["RunnableWithMessageHistory<br/>(per-session history)"]
    B --> C["create_agent + checkpointer<br/>(thread_id per user)"]
    C --> D["Persistent DB + summaries<br/>+ long-term Store"]
```

| Step | Adds |
|------|------|
| `RunnableWithMessageHistory` | History **per session id**, so many users are possible |
| `create_agent` + checkpointer | Memory handled for you, plus tools; one `thread_id` per user |
| SQLite / Postgres checkpointer | Memory that survives restarts |
| Trim / summarize | Controls growth of long chats |
| Store | Long-term memory across conversations |

---

## 12. Common mistakes

| ❌ Mistake | ✅ Fix |
|-----------|--------|
| Sending only the latest question | Send the **whole** `history` list |
| Forgetting to append the AI reply | Always `history.append(ai message)` after `invoke()` |
| Appending the AI reply **before** the call | Order: user → invoke → AI |
| Using a typo'd role like `"usr"` | Use `user`, `ai` / `assistant`, `system` |
| Putting API keys in the notebook | Use `.env` + `load_dotenv()` and add `.env` to `.gitignore` |
| Letting history grow forever | Trim or summarize |
| Using one list for many users | One history per user / session |
| Typos in prompts (e.g. "Wha is my name") | Models usually cope, but clean prompts give clearer results |

---

## 13. Quick summary

| Concept | One-liner |
|---------|-----------|
| **LLMs are stateless** | Each call is independent. |
| **Memory** | A list of messages that you re-send every time. |
| **Manual memory** | You write the conversation list by hand. |
| **Automatic memory** | A `while` loop appends each user and AI message to `history`. |
| **Roles** | `user`, `ai` / `assistant`, `system`. |
| **`llm.invoke(history)`** | Sends the full history and returns an `AIMessage` (`.text` = reply). |
| **Growth** | Messages sent per turn = 2N − 1, so cost and latency rise. |
| **Limits** | Lost on restart, unbounded growth, not multi-user. |
| **Next level** | `RunnableWithMessageHistory`, agents with checkpointers, summaries, Store. |

> ⭐ **Rule of thumb:** *The model only knows what you send it. Memory = saving the conversation and sending it again.*