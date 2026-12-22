# 🌐 01 · API Fundamentals

> Every LLM provider is reached through an **API**. Understanding HTTP requests, JSON and status codes makes everything in LangChain (and debugging) much easier.

**Navigation:** ⬅️ [00-Python-Prerequisites](00-Python-Prerequisites.md) · Next ➡️ [02-Provider-APIs](02-Provider-APIs.md)

---

## 📑 Contents

1. [What is an API?](#1-what-is-an-api)
2. [Client–server model](#2-clientserver-model)
3. [HTTP request anatomy](#3-http-request-anatomy)
4. [HTTP methods](#4-http-methods)
5. [Status codes](#5-status-codes)
6. [JSON](#6-json)
7. [Authentication](#7-authentication)
8. [Making requests in Python](#8-making-requests-in-python)
9. [Rate limits, timeouts & retries](#9-rate-limits-timeouts--retries)
10. [Streaming responses (preview)](#10-streaming-responses-preview)
11. [Quick summary](#11-quick-summary)

---

## 1. What is an API?

An **API (Application Programming Interface)** is a defined way for one program to ask another program to do something.

> 🍽️ **Analogy:** a restaurant. You (client) order from the **menu** (API), the **waiter** carries the request, and the **kitchen** (server) prepares the result.

```mermaid
flowchart LR
    C["Your code<br/>(client)"] -->|"request"| A["API"] --> S["Provider's server<br/>(runs the LLM)"]
    S -->|"response"| A --> C
```

For LLMs: you send **messages**, the provider runs the **model** and returns the **reply**.

---

## 2. Client–server model

```mermaid
sequenceDiagram
    participant C as Client (Python)
    participant S as Server (LLM provider)
    C->>S: HTTP request (URL + headers + JSON body)
    Note over S: validate key, run model
    S-->>C: HTTP response (status + JSON body)
```

- **Client** = your script, app or notebook
- **Server** = the provider (OpenAI, Anthropic, Google, Groq...)
- Communication uses **HTTP(S)**, always over **HTTPS** (encrypted)

---

## 3. HTTP request anatomy

```
POST https://api.example.com/v1/chat          ← method + URL (endpoint)
Authorization: Bearer YOUR_API_KEY            ← headers
Content-Type: application/json

{                                              ← body (JSON)
  "model": "some-model",
  "messages": [{"role": "user", "content": "Hello"}]
}
```

| Part | What it is |
|------|------------|
| **URL / endpoint** | Where to send the request |
| **Method** | The action (GET, POST...) |
| **Headers** | Metadata: auth key, content type |
| **Body** | The data you send (JSON) |
| **Query params** | `?key=value` pairs in the URL |

---

## 4. HTTP methods

| Method | Meaning | Example |
|--------|---------|---------|
| `GET` | Read data | Fetch a list of models |
| `POST` | Send data / create | **Send a chat prompt** ← most LLM calls |
| `PUT` / `PATCH` | Update | Update a resource |
| `DELETE` | Remove | Delete a file |

> 💡 LLM generation is almost always **`POST`**, because you send a body (messages) to the server.

---

## 5. Status codes

The server answers with a **3-digit code**.

| Code | Meaning | In LLM APIs |
|------|---------|-------------|
| `200` | OK | Success ✅ |
| `400` | Bad Request | Invalid parameters or malformed JSON |
| `401` | Unauthorized | **Missing or wrong API key** |
| `403` | Forbidden | Key lacks permission |
| `404` | Not Found | Wrong URL or **wrong model name** |
| `429` | Too Many Requests | **Rate limit** hit, so slow down |
| `500` / `503` | Server error | Provider problem, so retry later |

```mermaid
flowchart TD
    R["Response"] --> A{"Status"}
    A -->|2xx| OK["✅ Success"]
    A -->|4xx| CE["❌ Your mistake<br/>(key, params, rate limit)"]
    A -->|5xx| SE["💥 Provider problem<br/>(retry later)"]
```

---

## 6. JSON

**JSON** is the data format of APIs: keys and values, like Python dicts.

```json
{
  "model": "some-model",
  "messages": [
    {"role": "user", "content": "Hello"}
  ],
  "temperature": 0.7
}
```

| JSON | Python |
|------|--------|
| `{}` object | `dict` |
| `[]` array | `list` |
| `"text"` | `str` |
| `true` / `false` | `True` / `False` |
| `null` | `None` |

---

## 7. Authentication

APIs need to know **who you are** (and whom to bill). The usual method is an **API key** sent in a header:

```
Authorization: Bearer sk-...
```

(Some providers use a different header name, e.g. `x-api-key`.)

```mermaid
flowchart LR
    K["API key"] --> H["Header"] --> S["Server checks key"] --> O{"Valid?"}
    O -->|Yes| OK["200 + response"]
    O -->|No| E["401 Unauthorized"]
```

> 🔒 Treat API keys like passwords. See `03-API-Security-and-Cost`.

---

## 8. Making requests in Python

### Using `requests` (generic example)

```python
import os
import requests
from dotenv import load_dotenv

load_dotenv()

url = "https://api.example.com/v1/chat"           # placeholder URL
headers = {
    "Authorization": f"Bearer {os.getenv('API_KEY')}",
    "Content-Type": "application/json",
}
payload = {
    "model": "MODEL_NAME",                         # placeholder
    "messages": [{"role": "user", "content": "Hello!"}],
}

response = requests.post(url, headers=headers, json=payload, timeout=30)

print(response.status_code)        # e.g. 200
print(response.json())             # parsed JSON → dict
```

### Checking for errors

```python
if response.status_code == 200:
    data = response.json()
elif response.status_code == 401:
    print("Check your API key")
elif response.status_code == 429:
    print("Rate limited, wait and retry")
else:
    response.raise_for_status()    # raises an exception for 4xx / 5xx
```

> 🔗 Provider **SDKs** and LangChain wrap all of this for you: they build the request, add the key, parse JSON and raise clear errors.

---

## 9. Rate limits, timeouts & retries

| Concept | Meaning | What to do |
|---------|---------|------------|
| **Rate limit** | Max requests / tokens per minute | Catch `429`, wait, retry |
| **Timeout** | Max time to wait for a response | Always set one (e.g. `timeout=30`) |
| **Retry with backoff** | Try again after waiting 1s, 2s, 4s... | For `429` and `5xx` only |
| **Idempotency** | Safe to repeat? | LLM reads are safe to retry; actions (like "book a ticket") may not be |

```python
import time

for attempt in range(3):
    response = requests.post(url, headers=headers, json=payload, timeout=30)
    if response.status_code != 429:
        break
    time.sleep(2 ** attempt)          # wait 1s, 2s, 4s
```

> 🔗 LangChain models have `max_retries` and `timeout` settings that do this for you (`05-Models`).

---

## 10. Streaming responses (preview)

Instead of waiting for the full reply, the server can **send it in pieces** as it's generated (token by token).

```mermaid
flowchart LR
    A["Normal<br/>wait ... full reply"] 
    B["Streaming<br/>Hel → lo → , → how → are → you"]
```

Covered in detail in `09-Streaming`.

---

## 11. Quick summary

| Concept | One-liner |
|---------|-----------|
| **API** | A defined way for programs to talk to each other |
| **Request** | Method + URL + headers + JSON body |
| **Response** | Status code + JSON body |
| **`POST`** | The method used to send prompts to LLMs |
| **401 / 429 / 404** | Bad key / rate limit / wrong URL or model |
| **API key** | Secret in the header that identifies you |
| **Timeout & retry** | Protect against slow or failing calls |

> ⭐ **Rule of thumb:** *An LLM call is just an HTTP `POST` with your messages as JSON and your API key in a header. Everything else is convenience.*