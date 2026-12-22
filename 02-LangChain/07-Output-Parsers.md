# 🧩 07 · Output Parsers

> Turn the model's raw reply into **strings, lists, JSON or validated Python objects** that your code can use safely.

**Navigation:** ⬅️ [06-Prompt-Templates](06-Prompt-Templates.md) · Next ➡️ [08-LCEL](08-LCEL.md)

---

## 📑 Contents

1. [The problem](#1-the-problem)
2. [Two approaches](#2-two-approaches)
3. [`StrOutputParser`](#3-stroutputparser)
4. [`CommaSeparatedListOutputParser`](#4-commaseparatedlistoutputparser)
5. [`JsonOutputParser`](#5-jsonoutputparser)
6. [`PydanticOutputParser`](#6-pydanticoutputparser)
7. [`with_structured_output()` (recommended)](#7-with_structured_output-recommended)
8. [Which one to use?](#8-which-one-to-use)
9. [Parsers in a chain](#9-parsers-in-a-chain)
10. [Common mistakes](#10-common-mistakes)
11. [Quick summary](#11-quick-summary)

---

## 1. The problem

A model returns an `AIMessage` whose text is a **string**. Code needs **structure**.

```python
response = llm.invoke("Give me the name and age of a fictional person.")
print(type(response.text))        # <class 'str'>
```

```mermaid
flowchart LR
    A["AIMessage<br/>'Name: Aarav, Age: 25'<br/>(free text)"] -->|"fragile string parsing"| B["❌ breaks when wording changes"]
    A --> P["Output parser"] --> C["✅ list / dict / object"]
```

| Without parsing | With parsing |
|-----------------|--------------|
| Different layout every run | Predictable type |
| Manual `split()` code | Built-in, tested logic |
| Wrong types (`"25"` vs `25`) | Validated types |

---

## 2. Two approaches

| Approach | How it works | Best for |
|----------|--------------|----------|
| **Parsers** (`| parser`) | Ask for a format in the prompt, then **parse the text** after | Simple strings, lists, JSON |
| **Structured output** (`with_structured_output`) | The model is **told the schema** (via native tool/JSON features) and returns an object | Reliable typed data ✅ |

```mermaid
flowchart TD
    Q{"What do you need?"}
    Q -->|"Just text"| S["StrOutputParser"]
    Q -->|"A simple list"| L["CommaSeparatedListOutputParser"]
    Q -->|"JSON dict"| J["JsonOutputParser"]
    Q -->|"Validated object"| P["with_structured_output(Pydantic)<br/>(or PydanticOutputParser)"]
```

---

## 3. `StrOutputParser`

Converts the `AIMessage` into a **plain string**.

```python
from langchain_core.output_parsers import StrOutputParser

parser = StrOutputParser()

text = parser.invoke(llm.invoke("Say hello in one sentence."))
print(type(text), text)
```

**Output**

```
<class 'str'> Hello! It's nice to meet you.
```

Most useful in a chain:

```python
chain = prompt | llm | StrOutputParser()
answer = chain.invoke({"topic": "embeddings"})      # answer is a str
```

> 💡 It also makes `chain.stream(...)` yield **plain string pieces** instead of message chunks.

---

## 4. `CommaSeparatedListOutputParser`

Turns "a, b, c" into a **Python list**.

```python
from langchain_core.output_parsers import CommaSeparatedListOutputParser
from langchain_core.prompts import PromptTemplate

parser = CommaSeparatedListOutputParser()

prompt = PromptTemplate.from_template(
    "List 5 {topic}.\n{format_instructions}",
    partial_variables={"format_instructions": parser.get_format_instructions()},
)

chain = prompt | llm | parser
result = chain.invoke({"topic": "Python web frameworks"})

print(result)
print(type(result))
```

**Example output**

```
['Django', 'Flask', 'FastAPI', 'Pyramid', 'Tornado']
<class 'list'>
```

### What are `format_instructions`?

`parser.get_format_instructions()` returns a sentence telling the model **how to format its answer** (here: "comma separated list"). You insert it into the prompt so the parser can read the reply.

```mermaid
flowchart LR
    P["Parser"] -->|"get_format_instructions()"| I["'Your response should be a list of comma separated values...'"]
    I --> T["Prompt template"] --> M["Model"] --> R["'a, b, c'"] --> P2["Parser"] --> L["['a','b','c']"]
```

---

## 5. `JsonOutputParser`

Parses the model's reply as **JSON into a Python dict**.

```python
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate

parser = JsonOutputParser()

prompt = PromptTemplate.from_template(
    "Give details about {city} as JSON with keys: name, country, population_estimate.\n"
    "{format_instructions}",
    partial_variables={"format_instructions": parser.get_format_instructions()},
)

chain = prompt | llm | parser
data = chain.invoke({"city": "Pune"})

print(data)
print(type(data))
```

**Example output** (values vary)

```
{'name': 'Pune', 'country': 'India', 'population_estimate': '7 million'}
<class 'dict'>
```

| ✅ Pros | ❌ Cons |
|--------|---------|
| Quick JSON → dict | **No schema validation**: types and keys aren't guaranteed |
| Works with any model | The model might return invalid JSON |

---

## 6. `PydanticOutputParser`

Parses the reply into a **validated Pydantic object**, and checks types and required fields.

```python
from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate

class Person(BaseModel):
    name: str = Field(description="Full name")
    age: int = Field(description="Age in years")
    city: str = Field(description="City of residence")

parser = PydanticOutputParser(pydantic_object=Person)

prompt = PromptTemplate.from_template(
    "Extract the person's details from this text:\n{text}\n\n{format_instructions}",
    partial_variables={"format_instructions": parser.get_format_instructions()},
)

chain = prompt | llm | parser
person = chain.invoke({"text": "Kedar is 22 years old and lives in Pune."})

print(person)
print(person.name, person.age)
```

**Example output**

```
name='Kedar' age=22 city='Pune'
Kedar 22
```

If the reply doesn't match the schema (e.g. `age: "twenty"`), the parser raises an **`OutputParserException`**.

---

## 7. `with_structured_output()` (recommended)

Instead of asking nicely and parsing afterwards, **bind the schema to the model**. The provider is asked to return data matching it.

```python
from pydantic import BaseModel, Field

class Person(BaseModel):
    name: str = Field(description="Full name")
    age: int = Field(description="Age in years")
    city: str = Field(description="City of residence")

structured_llm = llm.with_structured_output(Person)

person = structured_llm.invoke("Kedar is 22 years old and lives in Pune.")

print(type(person))          # <class '__main__.Person'>
print(person.name)           # Kedar
print(person.model_dump())   # {'name': 'Kedar', 'age': 22, 'city': 'Pune'}
```

```mermaid
flowchart LR
    S["Pydantic schema<br/>Person"] --> W["llm.with_structured_output(Person)"]
    T["Text"] --> W --> O["Person(name='Kedar', age=22, city='Pune')"]
    O -->|"model_dump()"| D["dict"]
```

### Nested / list output

```python
from typing import List

class Movie(BaseModel):
    title: str = Field(description="Movie title")
    year: int = Field(description="Release year")

class MovieList(BaseModel):
    movies: List[Movie] = Field(description="A list of movies")

result = llm.with_structured_output(MovieList).invoke("Give me 3 sci-fi movies.")
for m in result.movies:
    print(m.title, m.year)
```

> 🔑 Always bind the **parent** schema (`MovieList`) to get a list.

---

## 8. Which one to use?

| Need | Use |
|------|-----|
| Just the text | `StrOutputParser` |
| A simple list | `CommaSeparatedListOutputParser` |
| A flexible JSON dict (no strict schema) | `JsonOutputParser` |
| **Typed, validated data** | **`with_structured_output(Schema)`** ✅ |
| Typed data but the model has no structured-output support | `PydanticOutputParser` + format instructions |

| | Parsers (`\| parser`) | `with_structured_output` |
|---|----------------------|--------------------------|
| Schema reaches the model via | Text instructions in the prompt | The provider's native mechanism |
| Reliability | Depends on model following instructions | Higher |
| Setup | Add `format_instructions` to the prompt | One method call |
| Output | Whatever the parser returns | Pydantic object (or dict) |

---

## 9. Parsers in a chain

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful tutor."),
    ("human", "Explain {topic} in 2 sentences."),
])

chain = prompt | llm | StrOutputParser()
print(chain.invoke({"topic": "tokens"}))
```

```mermaid
flowchart LR
    IN["{topic: 'tokens'}"] --> P["Prompt"] --> M["Model"] --> O["Parser"] --> R["str"]
```

---

## 10. Common mistakes

| ❌ Mistake | ✅ Fix |
|-----------|--------|
| Forgetting `format_instructions` in the prompt | Add them so the model knows the format |
| Calling `.content` on a Pydantic result | Use `person.name`, or `person.model_dump()` |
| Binding the child schema but expecting a list | Bind the **parent** schema with a `List[...]` field |
| Missing `Field(description=...)` | Add descriptions so the model fills fields correctly |
| Using `JsonOutputParser` and trusting the types | Validate with Pydantic, or use `with_structured_output` |
| Ignoring parse errors | Catch `OutputParserException` and retry, or switch to structured output |
| Treating `str` output as JSON | Parse it, or request structured output |

---

## 11. Quick summary

| Concept | One-liner |
|---------|-----------|
| **Output parser** | Converts model text into a usable Python type |
| **`StrOutputParser`** | `AIMessage` → `str` |
| **`CommaSeparatedListOutputParser`** | `"a, b, c"` → list |
| **`JsonOutputParser`** | JSON text → dict |
| **`PydanticOutputParser`** | JSON text → validated object |
| **`with_structured_output`** | Schema bound to the model → typed object (preferred) |
| **`format_instructions`** | Prompt text that tells the model the output format |

> ⭐ **Rule of thumb:** *If you need structure, define a Pydantic schema and use `with_structured_output`.*