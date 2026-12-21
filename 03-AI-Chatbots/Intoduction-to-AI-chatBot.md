# 💬 AI Chatbot: Basic Notes

> A quick-reference guide to what an AI chatbot is, how it works, and its main parts.

---

## 1. What is an AI chatbot?

An **AI chatbot** is a program that **talks with people in natural language** (text or voice) and replies helpfully. Modern chatbots are powered by **Large Language Models (LLMs)**.

```mermaid
flowchart LR
    U["👤 User message"] --> B["🤖 Chatbot<br/>(LLM)"] --> R["💬 Reply"]
```

**Examples:** customer support bots, study tutors, shopping assistants, company help desks, ChatGPT / Claude / Gemini.

---

## 2. Types of chatbots

| Type | How it works | Limitation |
|------|--------------|------------|
| **Rule-based** | Fixed `if/else` rules and menus | Fails on unexpected questions |
| **Retrieval-based** | Picks the best answer from a fixed set | Can't answer new questions |
| **Generative (LLM)** | An LLM writes a new reply each time | Can make mistakes (hallucinate) |
| **Agentic** | LLM + tools (search, database, APIs) | More complex to build |

---

## 3. How an LLM chatbot works

```mermaid
flowchart LR
    A["User message"] --> B["Prompt<br/>(system rules + history + message)"]
    B --> C["LLM"]
    C --> D["Reply"]
    D -->|"saved"| E[("Memory<br/>chat history")]
    E --> B
```

1. The user **sends a message**.
2. The app builds a **prompt**: instructions + earlier messages + the new message.
3. The **LLM** generates a reply.
4. The reply is **saved** so the next turn has context.

---

## 4. Main components

| Component | What it does |
|-----------|--------------|
| **LLM** | Understands the user and writes the reply |
| **System prompt** | Fixed instructions: role, tone, rules |
| **Memory** | Stores the conversation (LLMs forget between calls) |
| **Knowledge (RAG)** | Lets the bot answer from your own documents |
| **Tools** | Let the bot take actions (check weather, query a database) |
| **Interface** | The chat window, app or website the user types in |

> 🧠 **Key idea:** an LLM is **stateless**. The chatbot "remembers" only because the app **sends the past messages again** every time.

---

## 5. Simple chatbot in Python (LangChain)

```python
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()
llm = init_chat_model("openai:gpt-4o-mini")

history = [{"role": "system", "content": "You are a friendly assistant."}]

while True:
    query = input("User: ")
    if query.lower() == "exit":
        break

    history.append({"role": "user", "content": query})
    reply = llm.invoke(history)                          # send the whole history
    history.append({"role": "ai", "content": reply.text})

    print("AI:", reply.text)
```

**Example session** (wording varies)

```
User: Hi, my name is Kedar
AI: Hi Kedar! How can I help you today?
User: What is my name?
AI: Your name is Kedar.
```

---

## 6. Limitations

| ⚠️ Issue | Meaning |
|---------|---------|
| **Hallucination** | Gives confident but wrong answers |
| **No built-in memory** | Forgets unless you store the history |
| **Knowledge cutoff** | Doesn't know recent events without search or RAG |
| **Token limits** | Very long chats get slow and costly |
| **Safety & privacy** | Can be tricked (prompt injection) or receive sensitive data |

---

## 7. Chatbot vs AI Agent

| | **Chatbot** | **AI Agent** |
|---|-------------|--------------|
| Goal | Talk and answer | Complete tasks |
| Parts | Prompt + LLM (+ memory) | Prompt + LLM + **tools** |
| Example | FAQ bot | Bot that checks an order and issues a refund |

---

## 8. Quick summary

- An **AI chatbot** holds natural-language conversations, usually powered by an **LLM**.
- Types: **rule-based, retrieval-based, generative, agentic**.
- Core parts: **LLM, system prompt, memory**, plus optional **RAG** and **tools**.
- LLMs are **stateless**: memory means **saving and re-sending** the conversation.
- Main risks: **hallucination**, **forgetting**, **privacy**, **cost**.

> ⭐ **Remember:** *Prompt + LLM + Memory = a chatbot. Add Tools = an agent.*