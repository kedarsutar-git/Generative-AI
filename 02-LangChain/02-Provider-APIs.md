# 🏢 02 · Provider APIs

> How the major LLM providers expose their models, what their request and response shapes look like, and **why LangChain's unified interface is useful**.

**Navigation:** ⬅️ [01-API-Fundamentals](01-API-Fundamentals.md) · Next ➡️ [03-API-Security-and-Cost](03-API-Security-and-Cost.md)

---

## 📑 Contents

1. [The provider landscape](#1-the-provider-landscape)
2. [What every chat API has in common](#2-what-every-chat-api-has-in-common)
3. [OpenAI](#3-openai)
4. [Anthropic](#4-anthropic)
5. [Google Gemini](#5-google-gemini)
6. [Groq and OpenAI-compatible APIs](#6-groq-and-openai-compatible-apis)
7. [Local models (Ollama)](#7-local-models-ollama)
8. [Differences at a glance](#8-differences-at-a-glance)
9. [Common parameters](#9-common-parameters)
10. [Choosing a provider](#10-choosing-a-provider)
11. [Why LangChain?](#11-why-langchain)
12. [Quick summary](#12-quick-summary)

> 📝 **Model names change often.** The code below uses `MODEL_NAME` as a placeholder. Check each provider's current model list in its docs. SDK details can also change between versions.

---

## 1. The provider landscape

| Provider | Typical models | Notes |
|----------|----------------|-------|
| **OpenAI** | GPT family | Popular, the API style many others copy |
| **Anthropic** | Claude family | Strong at long context and coding |
| **Google** | Gemini family | Multimodal, generous free tier |
| **Groq** | Open models (Llama, GPT-OSS, etc.) | Very fast inference |
| **Ollama / local** | Open models on your machine | Free, private, needs hardware |

```mermaid
flowchart LR
    APP["Your app"] --> O["OpenAI API"]
    APP --> A["Anthropic API"]
    APP --> G["Gemini API"]
    APP --> Q["Groq API"]
    APP --> L["Local (Ollama)"]
```

---

## 2. What every chat API has in common

```mermaid
flowchart LR
    I["Input:<br/>model + messages + settings"] --> M["Provider's model"] --> O["Output:<br/>assistant message + token usage"]
```

| Element | Meaning |
|---------|---------|
| **Model name** | Which model to run |
| **Messages** | A list of `{role, content}`: system / user / assistant |
| **Settings** | temperature, max tokens, etc. |
| **Response** | The reply text + **token usage** (what you're billed for) |
| **API key** | Authenticates and bills you |

---

## 3. OpenAI

```bash
pip install openai
```

```python
from openai import OpenAI

client = OpenAI()                                  # reads OPENAI_API_KEY

response = client.chat.completions.create(
    model="MODEL_NAME",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user",   "content": "Explain APIs in one sentence."},
    ],
    temperature=0.7,
)

print(response.choices[0].message.content)
print(response.usage.total_tokens)
```

- System prompt goes **inside** `messages` as the `system` role.
- The reply is at `response.choices[0].message.content`.

---

## 4. Anthropic

```bash
pip install anthropic
```

```python
import anthropic

client = anthropic.Anthropic()                     # reads ANTHROPIC_API_KEY

response = client.messages.create(
    model="MODEL_NAME",
    max_tokens=500,                                # required
    system="You are a helpful assistant.",         # separate field
    messages=[
        {"role": "user", "content": "Explain APIs in one sentence."},
    ],
)

print(response.content[0].text)
print(response.usage.input_tokens, response.usage.output_tokens)
```

- `max_tokens` is **required**.
- The system prompt is a **separate `system` argument**, not a message.
- The reply is a list of **content blocks**: `response.content[0].text`.

---

## 5. Google Gemini

```bash
pip install google-genai
```

```python
from google import genai

client = genai.Client()                            # reads GEMINI_API_KEY / GOOGLE_API_KEY

response = client.models.generate_content(
    model="MODEL_NAME",
    contents="Explain APIs in one sentence.",
)

print(response.text)
```

- Uses `contents` instead of `messages` and its own message structure for multi-turn chats.
- The reply is available directly as `response.text`.

---

## 6. Groq and OpenAI-compatible APIs

Many providers copy the **OpenAI request format**, so the same code works with only a changed **base URL** and key.

```bash
pip install groq
```

```python
from groq import Groq

client = Groq()                                    # reads GROQ_API_KEY

response = client.chat.completions.create(
    model="MODEL_NAME",
    messages=[{"role": "user", "content": "Explain APIs in one sentence."}],
)
print(response.choices[0].message.content)
```

Using the OpenAI SDK against another compatible provider:

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://PROVIDER_BASE_URL/v1",       # from the provider's docs
    api_key="PROVIDER_KEY",
)
```

---

## 7. Local models (Ollama)

Run open models **on your own machine**: free, private, no API key.

```bash
ollama pull MODEL_NAME
ollama run MODEL_NAME
```

Ollama also exposes a local HTTP API (by default at `http://localhost:11434`), and many tools call it like any other provider.

| ✅ Pros | ❌ Cons |
|--------|---------|
| Free per request | Needs a decent CPU/GPU and RAM |
| Data stays on your machine | Usually weaker than top hosted models |
| Works offline | You manage setup and updates |

---

## 8. Differences at a glance

| | OpenAI | Anthropic | Gemini | Groq |
|---|--------|-----------|--------|------|
| SDK call | `chat.completions.create` | `messages.create` | `models.generate_content` | `chat.completions.create` |
| Input field | `messages` | `messages` | `contents` | `messages` |
| System prompt | `system` **message** | `system` **argument** | Config / instruction field | `system` **message** |
| `max_tokens` | Optional | **Required** | Optional | Optional |
| Reply location | `choices[0].message.content` | `content[0].text` | `.text` | `choices[0].message.content` |
| Usage | `usage.total_tokens` | `usage.input_tokens` / `output_tokens` | `usage_metadata` | `usage.total_tokens` |
| Key variable | `OPENAI_API_KEY` | `ANTHROPIC_API_KEY` | `GEMINI_API_KEY` / `GOOGLE_API_KEY` | `GROQ_API_KEY` |

> ⚠️ Same idea, **four different code shapes**. Switching providers means rewriting your calls, which is the pain LangChain removes.

---

## 9. Common parameters

| Parameter | Meaning | Typical use |
|-----------|---------|-------------|
| `model` | Which model to run | Pick by quality, speed, cost |
| `temperature` | Randomness. `0` = focused, higher = more creative | `0` for extraction, `0.7+` for writing |
| `max_tokens` | Cap on the **reply length** | Control cost and verbosity |
| `top_p` | Nucleus sampling (alternative randomness control) | Usually leave default |
| `stop` | Strings that end generation | Rarely needed |
| `stream` | Send the reply in pieces | Chat UIs |
| `timeout` | Max wait time | Always set in apps |

```mermaid
flowchart LR
    T0["temperature = 0"] --> A["Predictable, repeatable"]
    T1["temperature = 1+"] --> B["Varied, creative"]
```

---

## 10. Choosing a provider

| Need | Good fit |
|------|----------|
| Best general quality, large ecosystem | OpenAI / Anthropic |
| Free tier for learning | Gemini, Groq |
| Fastest responses | Groq |
| Privacy / offline | Ollama (local) |
| Avoid lock-in | Use **LangChain** so switching takes one line |

---

## 11. Why LangChain?

With raw SDKs, each provider needs different code. LangChain gives **one interface**:

```python
from langchain.chat_models import init_chat_model

llm = init_chat_model("openai:MODEL_NAME")          # or "anthropic:MODEL_NAME", "groq:MODEL_NAME"
print(llm.invoke("Explain APIs in one sentence.").text)
```

```mermaid
flowchart LR
    CODE["Your code<br/>llm.invoke(...)"] --> LC["LangChain<br/>standard interface"]
    LC --> O["OpenAI"]
    LC --> A["Anthropic"]
    LC --> G["Gemini"]
    LC --> Q["Groq"]
    LC --> L["Ollama"]
```

> Next: `04-Introduction` and `05-Models` show this in detail.

---

## 12. Quick summary

| Concept | One-liner |
|---------|-----------|
| **Provider API** | HTTP service that runs a model for you |
| **Shared shape** | Model + messages + settings → reply + token usage |
| **Differences** | System prompt placement, required fields, reply location |
| **OpenAI-compatible** | Many providers accept the OpenAI format (change the base URL) |
| **Local** | Ollama runs open models on your machine |
| **LangChain** | One interface over all providers |

> ⭐ **Rule of thumb:** *Learn what a raw call looks like, then let LangChain hide the differences.*