# 📝 06 · Prompt Templates

> Reusable prompts with **variables**: `PromptTemplate`, `ChatPromptTemplate`, `MessagesPlaceholder`, partial variables and few-shot examples.

**Navigation:** ⬅️ [05-Models](05-Models.md) · Next ➡️ [07-Output-Parsers](07-Output-Parsers.md)

---

## 📑 Contents

1. [Why prompt templates?](#1-why-prompt-templates)
2. [`PromptTemplate`](#2-prompttemplate)
3. [`ChatPromptTemplate`](#3-chatprompttemplate)
4. [`format` vs `invoke`](#4-format-vs-invoke)
5. [`MessagesPlaceholder` (chat history)](#5-messagesplaceholder-chat-history)
6. [Partial variables](#6-partial-variables)
7. [Few-shot prompting](#7-few-shot-prompting)
8. [Templates + models](#8-templates--models)
9. [Prompt-writing tips](#9-prompt-writing-tips)
10. [Common mistakes](#10-common-mistakes)
11. [Quick summary](#11-quick-summary)

---

## 1. Why prompt templates?

A prompt that changes with user input shouldn't be built with messy string concatenation. A **template** keeps the fixed structure separate from the changing **variables**.

```mermaid
flowchart LR
    V["Variables<br/>{topic: 'RAG', level: 'beginner'}"] --> T["📝 Template<br/>'Explain {topic} to a {level}'"] --> P["Final prompt<br/>'Explain RAG to a beginner'"] --> M["Model"]
```

| Benefit | Why |
|---------|-----|
| **Reusable** | One template, many inputs |
| **Validated** | Missing variables raise an error before you pay for an API call |
| **Composable** | Plugs into chains with `\|` |
| **Readable** | Prompt logic is in one place |

---

## 2. `PromptTemplate`

For a **single string** prompt.

```python
from langchain_core.prompts import PromptTemplate

template = PromptTemplate.from_template(
    "Explain {topic} to a {level} in simple words."
)

print(template.format(topic="RAG", level="beginner"))
print(template.input_variables)
```

**Output**

```
Explain RAG to a beginner in simple words.
['level', 'topic']
```

Missing a variable raises an error:

```python
template.format(topic="RAG")        # KeyError: missing 'level'
```

> ✅ That error is useful: you catch the bug **before** calling the model.

---

## 3. `ChatPromptTemplate`

Chat models need **messages with roles**. `ChatPromptTemplate` puts variables inside any message.

```python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a {role}. Answer in {language}."),
    ("human",  "{question}"),
])

messages = prompt.invoke({
    "role": "Python teacher",
    "language": "simple English",
    "question": "What is a decorator?",
})

print(messages.to_messages())
```

**Output**

```
[SystemMessage(content='You are a Python teacher. Answer in simple English.'),
 HumanMessage(content='What is a decorator?')]
```

| Tuple role | Meaning |
|------------|---------|
| `"system"` | Instructions and behaviour |
| `"human"` | The user message |
| `"ai"` | An earlier model reply (used in examples/history) |

```mermaid
flowchart LR
    V["role, language, question"] --> P["ChatPromptTemplate"]
    P --> S["SystemMessage"]
    P --> H["HumanMessage"]
    S & H --> M["Chat model"]
```

---

## 4. `format` vs `invoke`

| Method | Returns | Use when |
|--------|---------|----------|
| `template.format(**vars)` | A **string** | Debugging or printing the final text |
| `template.invoke({...})` | A **PromptValue** (messages or string) | Passing into a model or chain |
| `template.format_messages(**vars)` | A **list of messages** | You need the message objects |

```python
prompt.format(role="tutor", language="English", question="Hi")       # string
prompt.invoke({"role": "tutor", "language": "English", "question": "Hi"})   # PromptValue
```

> 🔎 **Debug tip:** always print the formatted prompt once to see exactly what the model receives.

---

## 5. `MessagesPlaceholder` (chat history)

Use it to insert a **whole list of messages**, for example the conversation so far.

```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    MessagesPlaceholder("history"),             # a list of messages goes here
    ("human", "{question}"),
])

filled = prompt.invoke({
    "history": [
        HumanMessage(content="My name is Kedar."),
        AIMessage(content="Nice to meet you, Kedar!"),
    ],
    "question": "What is my name?",
})
```

```mermaid
flowchart TD
    S["System message (fixed)"] --> F["Final prompt"]
    H["MessagesPlaceholder('history')<br/>(dynamic list)"] --> F
    Q["Human: {question}"] --> F
    F --> M["Chat model"]
```

---

## 6. Partial variables

Fix some variables **early** and supply the rest later.

```python
from datetime import date
from langchain_core.prompts import PromptTemplate

template = PromptTemplate.from_template(
    "Today is {today}. Answer the question: {question}"
)

partial = template.partial(today=date.today().isoformat())

print(partial.format(question="What day is it?"))
```

**Output** (the date depends on when you run it)

```
Today is 2026-12-22. Answer the question: What day is it?
```

| Use for | Example |
|---------|---------|
| Values known at startup | App name, today's date |
| Values that don't change per request | Language, tone |

---

## 7. Few-shot prompting

**Few-shot** = give the model a few **examples** so it copies the pattern and format.

```python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system", "Classify the sentiment as Positive or Negative."),
    ("human", "I love this phone!"),
    ("ai",    "Positive"),
    ("human", "The battery is terrible."),
    ("ai",    "Negative"),
    ("human", "{text}"),
])

messages = prompt.invoke({"text": "The camera is amazing."})
```

```mermaid
flowchart LR
    I["Instruction"] --> P["Prompt"]
    E1["Example 1"] --> P
    E2["Example 2"] --> P
    Q["New input"] --> P
    P --> M["Model follows the pattern"]
```

> For **many** examples, LangChain offers `FewShotChatMessagePromptTemplate` and **example selectors** that choose the most relevant examples per input (use similarity search).

| | Zero-shot | Few-shot |
|---|-----------|----------|
| Examples in prompt | None | A few |
| Output format control | Weaker | **Stronger** |
| Token cost | Lower | Higher |

---

## 8. Templates + models

```python
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()
llm = init_chat_model("openai:MODEL_NAME")

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a {role}."),
    ("human",  "Explain {topic} in 2 sentences."),
])

# Manual: fill the template, then call the model
messages = prompt.invoke({"role": "teacher", "topic": "embeddings"})
response = llm.invoke(messages)
print(response.text)

# Better: connect them with a pipe (see 08-LCEL)
chain = prompt | llm
print(chain.invoke({"role": "teacher", "topic": "embeddings"}).text)
```

---

## 9. Prompt-writing tips

| Tip | Example |
|-----|---------|
| **Give a role** | "You are a senior Python tutor." |
| **Be specific** | "Answer in 3 bullet points" beats "Be brief" |
| **State the format** | "Return JSON with keys `name` and `age`" |
| **Provide context** | Include the relevant text or data |
| **Give examples** (few-shot) | Show the input → output pattern |
| **Say what to do when unsure** | "If you don't know, say 'I don't know'." |
| **Keep user text separate** | Put user input in the human message, rules in the system message |

---

## 10. Common mistakes

| ❌ Mistake | ✅ Fix |
|-----------|--------|
| Missing variable → `KeyError` | Pass every key in `template.input_variables` |
| JSON braces inside a template `{ }` | Escape them: `{{` and `}}` |
| Pasting user text into the **system** prompt | Keep it in the human message (prompt injection risk) |
| Typing history by hand | Use `MessagesPlaceholder` |
| Never printing the final prompt | `.format()` / `.invoke()` and inspect it |
| Making everything dynamic | Keep stable instructions fixed |

### Escaping braces

```python
t = PromptTemplate.from_template(
    'Return JSON like {{"name": "...", "age": 0}} for: {person}'
)
print(t.format(person="Kedar, 22"))
```

**Output**

```
Return JSON like {"name": "...", "age": 0} for: Kedar, 22
```

---

## 11. Quick summary

| Concept | One-liner |
|---------|-----------|
| **`PromptTemplate`** | A string template with `{variables}` |
| **`ChatPromptTemplate`** | A message template with roles |
| **`MessagesPlaceholder`** | A slot for a list of messages (history) |
| **`partial()`** | Pre-fill some variables |
| **Few-shot** | Include examples to control format and style |
| **`.format()` vs `.invoke()`** | String for debugging vs prompt value for chains |
| **Escape braces** | `{{ }}` for literal braces |

> ⭐ **Rule of thumb:** *Keep the structure fixed in the template and the data in the variables.*