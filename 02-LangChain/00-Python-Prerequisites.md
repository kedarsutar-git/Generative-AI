# 🐍 00 · Python Prerequisites

> The Python skills you need **before** building LLM apps with LangChain. If you're comfortable with everything on this page, move on to the next note.

**Navigation:** Next ➡️ [01-API-Fundamentals](01-API-Fundamentals.md)

---

## 📑 Contents

1. [Setup: virtual environments & pip](#1-setup-virtual-environments--pip)
2. [Core data types](#2-core-data-types)
3. [Strings & f-strings](#3-strings--f-strings)
4. [Dictionaries, lists & JSON](#4-dictionaries-lists--json)
5. [Functions & type hints](#5-functions--type-hints)
6. [Classes & Pydantic](#6-classes--pydantic)
7. [Decorators](#7-decorators)
8. [Error handling](#8-error-handling)
9. [Environment variables & `.env`](#9-environment-variables--env)
10. [Generators (needed for streaming)](#10-generators-needed-for-streaming)
11. [`async` / `await` preview (needed for async)](#11-async--await-preview-needed-for-async)
12. [Skills checklist](#12-skills-checklist)

---

## 1. Setup: virtual environments & pip

A **virtual environment** gives each project its own isolated set of packages.

```bash
python -m venv .venv                 # create
source .venv/bin/activate            # activate (Mac/Linux)
.venv\Scripts\activate               # activate (Windows)

pip install langchain langchain-openai python-dotenv
pip freeze > requirements.txt        # save versions
pip install -r requirements.txt      # recreate elsewhere
```

```mermaid
flowchart LR
    P["Project A<br/>.venv"] --> A["langchain 1.x"]
    Q["Project B<br/>.venv"] --> B["langchain 0.x"]
```

> ✅ Always work inside a virtual environment, so package versions from different projects never clash.

---

## 2. Core data types

| Type | Example | Notes |
|------|---------|-------|
| `str` | `"hello"` | Text |
| `int`, `float` | `22`, `0.7` | Numbers (e.g. `temperature=0.7`) |
| `bool` | `True` | Flags (e.g. `streaming=True`) |
| `list` | `[1, 2, 3]` | Ordered, changeable |
| `dict` | `{"role": "user"}` | Key-value pairs |
| `None` | `None` | "No value" |
| `tuple` | `("system", "Hi")` | Ordered, **fixed** (used in prompt templates) |

---

## 3. Strings & f-strings

```python
name, topic = "Kedar", "embeddings"

prompt = f"Explain {topic} to {name} in simple words."
print(prompt)
```

**Output**

```
Explain embeddings to Kedar in simple words.
```

Multi-line strings use triple quotes:

```python
prompt = """You are a helpful tutor.
Answer in 3 bullet points."""
```

> 🔗 LangChain **prompt templates** are a safer version of f-strings (see `06-Prompt-Templates`).

---

## 4. Dictionaries, lists & JSON

LLM APIs send and receive **lists of dictionaries**.

```python
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user",   "content": "Hello!"},
]

print(messages[1]["content"])           # Hello!
messages.append({"role": "ai", "content": "Hi there!"})
```

### JSON ↔ dict

```python
import json

data = {"name": "Kedar", "age": 22}
text = json.dumps(data)                 # dict → JSON string
back = json.loads(text)                 # JSON string → dict
```

| Task | Code |
|------|------|
| Read a key safely | `data.get("email", "n/a")` |
| Loop over items | `for k, v in data.items():` |
| Loop over a list | `for m in messages:` |
| Build a list | `[m["content"] for m in messages]` |

---

## 5. Functions & type hints

```python
def get_weather(city: str, unit: str = "C") -> str:
    """Return the weather for a city."""
    return f"It is sunny in {city} (unit: {unit})."

print(get_weather("Pune"))
```

- **Type hints** (`city: str`, `-> str`) document what goes in and out.
- **Docstrings** (`"""..."""`) describe the function.
- **Default arguments** (`unit="C"`) make parameters optional.

> 🔗 In LangChain, **tools** are plain Python functions. The model reads the **name, type hints and docstring** to decide when to call them.

### `*args` and `**kwargs`

```python
def show(*args, **kwargs):
    print(args)       # tuple of positional args
    print(kwargs)     # dict of keyword args

show(1, 2, model="gpt", temperature=0)
# (1, 2)
# {'model': 'gpt', 'temperature': 0}
```

You'll see `**kwargs` everywhere in LangChain model settings.

---

## 6. Classes & Pydantic

```python
class Person:
    def __init__(self, name: str, age: int):
        self.name = name
        self.age = age

p = Person("Kedar", 22)
print(p.name)
```

**Pydantic** models add **automatic validation**, which is how LangChain gets structured output:

```python
from pydantic import BaseModel, Field

class User(BaseModel):
    name: str = Field(description="Full name")
    age: int

u = User(name="Kedar", age="22")       # "22" is converted to int 22
print(u.model_dump())                  # {'name': 'Kedar', 'age': 22}
```

```mermaid
flowchart LR
    A["Raw data<br/>{'name': 'Kedar', 'age': '22'}"] --> B["Pydantic model"] --> C["Validated object<br/>age = 22 (int)"]
```

---

## 7. Decorators

A **decorator** wraps a function to add behaviour. You'll meet `@tool` in LangChain.

```python
def log_call(func):
    def wrapper(*args, **kwargs):
        print("calling", func.__name__)
        return func(*args, **kwargs)
    return wrapper

@log_call
def add(a, b):
    return a + b

print(add(2, 3))
```

**Output**

```
calling add
5
```

---

## 8. Error handling

APIs fail (network, rate limits, bad keys). Handle errors instead of crashing:

```python
try:
    result = risky_api_call()
except TimeoutError:
    print("Request timed out, retrying...")
except Exception as e:
    print("Something went wrong:", e)
finally:
    print("Done")
```

---

## 9. Environment variables & `.env`

**Never hard-code API keys.** Store them in a `.env` file and load them at runtime.

`.env`

```
OPENAI_API_KEY=your_key_here
```

```python
import os
from dotenv import load_dotenv

load_dotenv()                                   # reads .env
key = os.getenv("OPENAI_API_KEY")               # None if missing
print(bool(key))                                # True
```

> 🔒 Add `.env` to `.gitignore`. See `03-API-Security-and-Cost`.

---

## 10. Generators (needed for streaming)

A **generator** produces values **one at a time** using `yield`, instead of building everything first.

```python
def count_up(n):
    for i in range(1, n + 1):
        yield i                                  # pause here, hand back one value

for number in count_up(3):
    print(number)
```

**Output**

```
1
2
3
```

> 🔗 `model.stream(...)` returns a generator-like iterator: you loop over it and get **chunks** as they are produced (`09-Streaming`).

---

## 11. `async` / `await` preview (needed for async)

```python
import asyncio

async def fetch(name):
    await asyncio.sleep(1)                       # simulates waiting for an API
    return f"{name} done"

async def main():
    results = await asyncio.gather(fetch("A"), fetch("B"), fetch("C"))
    print(results)

asyncio.run(main())
```

**Output** (finishes in about 1 second, not 3)

```
['A done', 'B done', 'C done']
```

> 🔗 Full coverage in `10-Async`.

---

## 12. Skills checklist

| Skill | Why LangChain needs it |
|-------|------------------------|
| Virtual env + pip | Install and isolate packages |
| f-strings, str methods | Build prompts |
| dict / list / JSON | Messages and API payloads |
| Functions + type hints + docstrings | Tools |
| Classes + Pydantic | Structured output |
| Decorators | `@tool` |
| try / except | Handle API failures |
| `.env` + `os.getenv` | Keep API keys safe |
| Generators / iterators | Streaming |
| `async` / `await` | Concurrent LLM calls |

> ⭐ **Rule of thumb:** *If you can read and write the snippets on this page, you're ready for the rest of the series.*