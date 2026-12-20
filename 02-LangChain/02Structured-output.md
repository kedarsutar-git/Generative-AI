# 🧱 #9 Structured Output in LangChain

> **TechSimPlus Learnings:** study notes on getting **typed, predictable data** out of an LLM instead of free-form text, using **Pydantic** and `with_structured_output()`.

---

## 📑 Contents

1. [TL;DR](#1-tldr)
2. [The Core Problem: Unstructured Output](#2-the-core-problem-unstructured-output)
3. [The Solution: Pydantic + `with_structured_output()`](#3-the-solution-pydantic--with_structured_output)
4. [Advanced Pattern: Nested & List Outputs](#4-advanced-pattern-nested--list-outputs)
5. [Common Pitfalls & Debugging Notes](#5-common-pitfalls--debugging-notes)
6. [Real-World Use Cases](#6-real-world-use-cases)
7. [Quick Revision Cheatsheet](#7-quick-revision-cheatsheet)
8. [Active-Recall Check Questions](#8-active-recall-check-questions)

---

## 1. TL;DR

- **Structured output** means the LLM returns data that matches a **schema you define** (fields + types), not a loose paragraph.
- By default `llm.invoke()` returns an `AIMessage` whose `.content` is a plain **`str`**. Code can't safely read `name` or `age` from a string.
- In LangChain you define the schema with a **Pydantic `BaseModel`**, then call **`llm.with_structured_output(Schema)`**. The result is a **validated Python object** (`response.name`, `response.age`).
- Plain strings break real apps (APIs, databases, other agents), which all expect **predictable keys and types**.

```mermaid
flowchart LR
    subgraph BEFORE["❌ Plain LLM"]
        A1["Prompt"] --> A2["LLM"] --> A3["'Name: Kedar, Age: 22...'<br/>(str)"]
        A3 --> A4["Fragile string parsing"]
    end
    subgraph AFTER["✅ Structured output"]
        B1["Prompt + Pydantic schema"] --> B2["LLM"] --> B3["Person(name='Kedar', age=22)<br/>(validated object)"]
        B3 --> B4["Use directly / model_dump()"]
    end
```

---

## 2. The Core Problem: Unstructured Output

**Goal:** extract `name`, `email` and `age` from a sentence.

```python
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()                                  # loads OPENAI_API_KEY from .env
llm = ChatOpenAI(model="gpt-4o-mini")

text = "Hi, I'm Kedar Sutar. I'm 22 years old and my email is kedar@example.com."

response = llm.invoke(f"Extract the name, email and age from this text: {text}")

print(response.content)
print(type(response.content))
```

**Example output** (wording and format vary on every run)

```
Name: Kedar Sutar
Email: kedar@example.com
Age: 22
<class 'str'>
```

### Why this is a problem

`response.content` is a **`str`**. To use `age` in your code you'd have to parse it yourself:

```python
age = int(response.content.split("Age:")[1].strip())   # 😬 fragile
```

| Run | Model might return | Your parser |
|-----|--------------------|-------------|
| 1 | `Name: Kedar Sutar \n Age: 22` | ✅ works |
| 2 | `The person is Kedar, aged 22.` | ❌ breaks |
| 3 | `{"name": "Kedar", "age": "twenty-two"}` | ❌ wrong type |

- ❌ No guaranteed **format**: the layout changes between runs
- ❌ No guaranteed **keys**: a field may be missing or renamed
- ❌ No guaranteed **types**: `age` might be `"22"`, `22` or `"twenty-two"`
- ❌ Every consumer (API, database, agent) needs its own **brittle parsing code**

---

## 3. The Solution: Pydantic + `with_structured_output()`

### Step 1: Define the schema with `BaseModel` and `Field`

```python
from pydantic import BaseModel, Field

class ResponseStructure(BaseModel):
    name: str = Field(description="Full name of the person")
    email: str = Field(description="Email address of the person")
    age: int = Field(description="Age of the person in years")
```

### Step 2: What does `Field(description=...)` do?

The `description` is **sent to the LLM along with the schema**. It tells the model *what each field means*, so it fills the right value in the right place.

| Part | Role |
|------|------|
| `name: str` | The **type**: the output is validated against it |
| `Field(description="...")` | The **instruction** the LLM reads for that field |

> 💡 Think of the field names, types and descriptions as the "form" the LLM must fill in. Clear descriptions give better extraction.

### Step 3: Bind the schema to the model

```python
structured_llm = llm.with_structured_output(ResponseStructure)
```

`with_structured_output()` returns a **new runnable**. Calling it now returns a `ResponseStructure` object instead of an `AIMessage`.

### Step 4: Invoke and use the result

```python
response = structured_llm.invoke(
    f"Extract the name, email and age from this text: {text}"
)

print(type(response))
print(response)
print(response.name)
print(response.age)
```

**Example output**

```
<class '__main__.ResponseStructure'>
name='Kedar Sutar' email='kedar@example.com' age=22
Kedar Sutar
22
```

- `type(response)` is your **Pydantic class**, not `str`
- Fields are accessed with **dot notation**: `response.name`, `response.email`, `response.age`
- `response.age` is a real **`int`**, so `response.age + 1` works

### Step 5: Convert to a Python dict with `model_dump()`

```python
data = response.model_dump()
print(data)
print(type(data))
```

**Output**

```
{'name': 'Kedar Sutar', 'email': 'kedar@example.com', 'age': 22}
<class 'dict'>
```

```mermaid
flowchart LR
    S["ResponseStructure<br/>(BaseModel + Field)"] --> W["llm.with_structured_output(...)"]
    P["Prompt + text"] --> I["structured_llm.invoke()"]
    W --> I
    I --> O["Pydantic object<br/>response.name · response.age"]
    O -->|"model_dump()"| D["dict<br/>{'name': ..., 'age': ...}"]
```

### Full working example

```python
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI

load_dotenv()

class ResponseStructure(BaseModel):
    name: str = Field(description="Full name of the person")
    email: str = Field(description="Email address of the person")
    age: int = Field(description="Age of the person in years")

llm = ChatOpenAI(model="gpt-4o-mini")
structured_llm = llm.with_structured_output(ResponseStructure)

text = "Hi, I'm Kedar Sutar. I'm 22 years old and my email is kedar@example.com."
response = structured_llm.invoke(f"Extract the name, email and age from this text: {text}")

print(response.name, response.age)
print(response.model_dump())
```

---

## 4. Advanced Pattern: Nested & List Outputs

**Goal:** get **several movies**, each with its own fields. Use a **child schema** inside a **parent schema**.

```python
from typing import List
from pydantic import BaseModel, Field

class Movies(BaseModel):                       # child: ONE movie
    title: str = Field(description="Title of the movie")
    year: int = Field(description="Release year of the movie")
    director: str = Field(description="Name of the director")

class AllMovies(BaseModel):                    # parent: a LIST of movies
    movies: List[Movies] = Field(description="List of movies")
```

Bind the **parent** schema and invoke:

```python
structured_llm = llm.with_structured_output(AllMovies)   # 👈 parent, not Movies

response = structured_llm.invoke("Give me 3 popular sci-fi movies")

for movie in response.movies:
    print(movie.title, "-", movie.year, "-", movie.director)

print(response.model_dump())
```

**Example output** (the model's choices vary)

```
Inception - 2010 - Christopher Nolan
Interstellar - 2014 - Christopher Nolan
The Matrix - 1999 - The Wachowskis
{'movies': [{'title': 'Inception', 'year': 2010, 'director': 'Christopher Nolan'},
            {'title': 'Interstellar', 'year': 2014, 'director': 'Christopher Nolan'},
            {'title': 'The Matrix', 'year': 1999, 'director': 'The Wachowskis'}]}
```

### Visual hierarchy

```
AllMovies
└── movies: List[Movies]
    ├── [0] Movies
    │       ├── title:    "Inception"
    │       ├── year:     2010
    │       └── director: "Christopher Nolan"
    ├── [1] Movies
    │       ├── title:    "Interstellar"
    │       ├── year:     2014
    │       └── director: "Christopher Nolan"
    └── [2] Movies
            ├── title:    "The Matrix"
            ├── year:     1999
            └── director: "The Wachowskis"
```

```mermaid
classDiagram
    class AllMovies {
        +List~Movies~ movies
    }
    class Movies {
        +str title
        +int year
        +str director
    }
    AllMovies "1" *-- "many" Movies : contains
```

> 🔑 **Why the wrapper?** The top-level schema must be **one object**. To get many items, wrap them in a parent with a `List[...]` field.

---

## 5. Common Pitfalls & Debugging Notes

| # | ❌ Pitfall | What happens | ✅ Fix |
|---|-----------|--------------|--------|
| 1 | Binding `Movies` but expecting a list (forgetting to change it to `AllMovies`) | You get **one** movie, and `response.movies` raises `AttributeError` | `llm.with_structured_output(AllMovies)` |
| 2 | Missing `Field(description=...)` | The LLM guesses from field names alone, giving wrong or empty values for vague names like `data` or `value` | Add a clear description to every field |
| 3 | Using `response.content` on the result | `AttributeError: 'ResponseStructure' object has no attribute 'content'`. `.content` belongs to `AIMessage`, not a Pydantic object | Use `response.name`, `response.age` |
| 4 | Treating the result like a dict: `response["name"]` | `TypeError: 'ResponseStructure' object is not subscriptable` | `response.name`, or `response.model_dump()["name"]` |
| 5 | Sending the Pydantic object as JSON directly | Not JSON-serializable in plain `json.dumps` | `json.dumps(response.model_dump())` |
| 6 | Wrong type hint (`age: str`) | The value arrives as a string and arithmetic fails | Use the real type (`int`) |
| 7 | Prompt doesn't contain the information | The model can only fill fields from what it has, so it may leave gaps or invent values | Give the text to extract from, and make uncertain fields optional |

### Debug checklist

```python
print(type(response))      # <class '...ResponseStructure'> or AllMovies → structured ✔
                           # <class 'langchain_core.messages.ai.AIMessage'> → NOT bound ✘
print(response)            # inspect all fields
print(response.model_dump())
```

```mermaid
flowchart TD
    A["Got an error?"] --> B{"type(response)?"}
    B -->|"AIMessage"| C["You didn't use<br/>with_structured_output()"]
    B -->|"Movies (single)"| D["Bound the child schema.<br/>Bind AllMovies instead"]
    B -->|"AllMovies / your parent"| E{"Values wrong?"}
    E -->|Yes| F["Improve Field descriptions<br/>and the prompt"]
    E -->|No| G["✅ Working"]
```

---

## 6. Real-World Use Cases

### 6.1 Sending payloads to a backend API (FastAPI)

An LLM extracts data, then you turn it into a **dict/JSON** and send it to your backend.

```python
import requests

payload = response.model_dump()                       # dict
requests.post("http://localhost:8000/users", json=payload)
```

And the receiving FastAPI endpoint can use the **same kind of Pydantic model**:

```python
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

class UserIn(BaseModel):
    name: str
    email: str
    age: int

@app.post("/users")
def create_user(user: UserIn):
    return {"status": "created", "user": user}
```

```mermaid
flowchart LR
    T["Unstructured text<br/>(email, form, chat)"] --> L["LLM + schema"]
    L --> O["Pydantic object"]
    O -->|"model_dump()"| J["JSON payload"]
    J --> API["FastAPI endpoint"]
    API --> DB[("Database")]
```

### 6.2 Machine-to-machine communication & Agentic AI pipelines

In multi-step AI systems, one model's output becomes **another step's input**. Free text is ambiguous; a **schema is a contract**.

```mermaid
flowchart LR
    A["LLM 1<br/>Extractor"] -->|"structured object<br/>(typed fields)"| B["LLM 2<br/>Decision / Planner"]
    B -->|"structured object"| C["Tool / API call"]
    C --> D["LLM 3<br/>Report writer"]
```

| Use case | Why structure helps |
|----------|---------------------|
| Chaining LLMs / agents | The next step reads exact fields, with no guessing |
| Tool and API calls | Arguments must match a signature |
| Databases | Columns need fixed names and types |
| Classification / routing | Return `category: Literal[...]` to route reliably |
| Data extraction (resumes, invoices, emails) | Turn messy text into rows |
| Validation | Pydantic rejects wrong types automatically |

---

## 7. Quick Revision Cheatsheet

| Method / Concept | Purpose |
|------------------|---------|
| `BaseModel` (Pydantic) | Base class for defining a schema: fields, types and validation |
| `Field(description=...)` | Explains each field to the LLM so it fills it correctly |
| `llm.with_structured_output(Schema)` | Returns a runnable whose output is a validated `Schema` object |
| `structured_llm.invoke(prompt)` | Calls the model and returns the Pydantic object |
| `response.field_name` | Dot-notation access to values (`response.name`) |
| `response.model_dump()` | Converts the Pydantic object into a plain Python `dict` |
| `typing.List[Model]` | A list of child objects (nested output) |
| Parent / child schema | Wrap a `List[Child]` inside a parent to return many items |
| `response.content` | ❌ Only exists on `AIMessage`, not on structured results |

---

## 8. Active-Recall Check Questions

**Q1. You call `llm.invoke(prompt)` to extract `age`, then run `response.age + 1`, and it fails. Why, and what are two ways to fix it?**

<details>
<summary>Show answer</summary>

`llm.invoke()` returns an `AIMessage` whose `.content` is a **plain `str`**, so there is no `age` attribute and no guaranteed type. Fixes:

1. Define a Pydantic schema with `age: int` and use `llm.with_structured_output(Schema)` so `response.age` is a real `int`.
2. (Worse) Parse the string yourself, which is fragile.

</details>

**Q2. Your code uses `llm.with_structured_output(Movies)` but you asked for "5 movies" and only get one back. What is wrong and how do you fix it?**

<details>
<summary>Show answer</summary>

`Movies` describes **one** movie, so the model returns a single object. Create a parent schema, e.g. `class AllMovies(BaseModel): movies: List[Movies]`, and bind it: `llm.with_structured_output(AllMovies)`. Then read the results from `response.movies`.

</details>

**Q3. What does `Field(description=...)` do, and what is the difference between `response.model_dump()` and `response.content`?**

<details>
<summary>Show answer</summary>

`Field(description=...)` is passed to the LLM as part of the schema, so it knows **what each field means** and fills it correctly. It guides the model; it doesn't change the type check.

`response.model_dump()` converts a **Pydantic object into a Python `dict`**. `response.content` only exists on a plain `AIMessage` (a string), so calling it on a structured result raises `AttributeError`.

</details>

---

> ⭐ **One-line takeaway:** *Define the shape with Pydantic, bind it with `with_structured_output()`, and the LLM gives you data your code can trust.*