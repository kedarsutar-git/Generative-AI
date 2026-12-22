<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0f2027,50:203a43,100:2c5364&height=220&section=header&text=Generative%20AI%20Roadmap&fontSize=52&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=Python%20%7C%20LangChain%20%7C%20LangGraph%20%7C%20RAG%20%7C%20Agents%20%7C%20MCP%20%7C%20AWS%20Bedrock&descAlignY=58&descSize=16" alt="Generative AI Roadmap banner" width="100%"/>

# 🤖 Complete Generative AI Engineering Roadmap

**From LLM fundamentals to production-grade agentic systems**

<p>
  <img src="https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/LangChain-LCEL-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white" alt="LangChain"/>
  <img src="https://img.shields.io/badge/LangGraph-Agents-FF6F00?style=for-the-badge" alt="LangGraph"/>
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI"/>
  <img src="https://img.shields.io/badge/MCP-Protocol-7C3AED?style=for-the-badge" alt="MCP"/>
  <img src="https://img.shields.io/badge/AWS-Bedrock-FF9900?style=for-the-badge&logo=amazonaws&logoColor=white" alt="AWS Bedrock"/>
</p>

<p>
  <img src="https://img.shields.io/badge/Modules-8-blue?style=flat-square" alt="Modules"/>
  <img src="https://img.shields.io/badge/Level-Beginner%20→%20Advanced-success?style=flat-square" alt="Level"/>
  <img src="https://img.shields.io/badge/Status-In%20Progress-yellow?style=flat-square" alt="Status"/>
  <img src="https://img.shields.io/badge/Docs-Official%20First-informational?style=flat-square" alt="Docs"/>
</p>

[🚀 Roadmap](#-2-complete-learning-roadmap) •
[📝 Notes System](#-4-note-taking-system) •
[📂 Folder Structure](#-5-notes-folder-structure) •
[✅ Tracker](#-6-learning-tracker) •
[📊 Diagrams](#-7-architecture-diagrams) •
[🛠️ Projects](#️-8-project-based-learning) •
[🎯 Interview Prep](#-9-interview-preparation)

</div>

---

## 📑 Table of Contents

1. [Introduction](#-1-introduction)
2. [Complete Learning Roadmap](#-2-complete-learning-roadmap)
   - [Module 1: GenAI and LLM Fundamentals](#-module-1-generative-ai-and-llm-fundamentals)
   - [Module 2: Environment Setup and LangChain](#-module-2-environment-setup-and-langchain-fundamentals)
   - [Module 3: Building AI Chatbots](#-module-3-building-ai-chatbots)
   - [Module 4: AI Agents and Tool Calling](#-module-4-ai-agents-and-tool-calling)
   - [Module 5: Retrieval Augmented Generation](#-module-5-retrieval-augmented-generation-rag)
   - [Module 6: Pydantic and LangGraph](#-module-6-pydantic-and-langgraph)
   - [Module 7: FastAPI, Backend and Deployment](#-module-7-fastapi-backend-development-and-deployment)
   - [Module 8: MCP and AWS Bedrock](#-module-8-model-context-protocol-mcp-and-aws-bedrock)
3. [Official Documentation Links](#-3-official-documentation-links)
4. [Note-Taking System](#-4-note-taking-system)
5. [Notes Folder Structure](#-5-notes-folder-structure)
6. [Learning Tracker](#-6-learning-tracker)
7. [Architecture Diagrams](#-7-architecture-diagrams)
8. [Project-Based Learning](#️-8-project-based-learning)
9. [Interview Preparation](#-9-interview-preparation)
10. [Deprecated APIs and Modern Alternatives](#-10-deprecated-apis-and-modern-alternatives)

---

## 🌟 1. Introduction

### What is Generative AI?

Generative AI is a family of models that **create new content** (text, code, images, audio) by learning patterns from large datasets. This roadmap focuses on **text-based generative AI**: Large Language Models (LLMs) and the systems built around them (chatbots, RAG, agents, and tool-using workflows).

### 🎓 What will I learn?

| Area | You will be able to |
|---|---|
| 🧠 LLM theory | Explain transformers, attention, tokenization, context windows |
| 🔗 LangChain | Build prompt → model → parser pipelines with LCEL |
| 💬 Chatbots | Ship chatbots with memory on OpenAI, Gemini, Groq, Ollama, Hugging Face |
| 🕹️ Agents | Build tool-calling agents with guardrails and human approval |
| 📚 RAG | Design, evaluate and optimize retrieval pipelines |
| 🕸️ LangGraph | Model stateful, multi-agent workflows with persistence |
| ⚙️ Backend | Serve AI apps with FastAPI, PostgreSQL, Redis, Docker |
| ☁️ Cloud | Use MCP and AWS Bedrock for production deployments |

### 🛠️ Skills you will gain

- Prompt engineering and structured outputs
- Agent design, tool calling and error handling
- Retrieval, chunking, embeddings, reranking and evaluation
- Backend engineering for AI (auth, async, DB, caching, testing)
- Observability, security and cost management
- Cloud deployment and CI/CD fundamentals

### 🏗️ Projects you will build

Q&A Chatbot · Offline Ollama Chatbot · Calculator / Search / SQL / GitHub / Email / Jira Agents · PDF, Website and Multi-PDF RAG · Advanced RAG · LangGraph Chatbot · Human Approval Workflow · Multi-Agent Blog Generator · Production Chatbot REST API · Custom MCP Server · AWS Bedrock Chatbot · Serverless AI API

### ✅ Prerequisites

- Python basics (functions, classes, decorators, type hints, `async`/`await`)
- Git and GitHub fundamentals
- Basic HTTP/JSON knowledge
- Basic ML vocabulary (helpful, not mandatory; Module 1 fills gaps)

### 💻 Recommended development environment

| Tool | Purpose |
|---|---|
| Python 3.11+ | Runtime |
| `venv` or `uv` | Virtual environments |
| VS Code or PyCharm | Editor |
| Git + GitHub | Version control |
| Docker Desktop | Containers (Module 7+) |
| Postman / `curl` | API testing |
| Jupyter | Experiments |

### 🧰 Tools and technologies

`Python` · `PyTorch` · `Hugging Face` · `OpenAI` · `Gemini` · `Anthropic` · `Groq` · `Ollama` · `LangChain` · `LangGraph` · `Streamlit` · `Pydantic` · `FastAPI` · `PostgreSQL` · `SQLAlchemy` · `Alembic` · `Redis` · `ChromaDB` · `Pinecone` · `FAISS` · `Docker` · `MCP` · `AWS (IAM, Bedrock, Lambda, EC2)`

> [!NOTE]
> **Documentation policy:** Links below are the official documentation entry points. Deep links to individual pages change often (especially LangChain, which restructured its docs). Each topic points to its technology's official docs; **open the site and search for the topic**, then paste the exact page URL into your notes file once verified. No third-party tutorial links are used.

---

## 🗺️ 2. Complete Learning Roadmap

**Legend:** 🟢 Essential · 🟡 Important · 🔴 Optional advanced

<div align="center">

```mermaid
flowchart LR
    M1[1 · LLM Fundamentals] --> M2[2 · LangChain]
    M2 --> M3[3 · Chatbots]
    M3 --> M4[4 · Agents]
    M3 --> M5[5 · RAG]
    M4 --> M6[6 · LangGraph]
    M5 --> M6
    M6 --> M7[7 · FastAPI]
    M7 --> M8[8 · MCP + AWS]
```

</div>

---

### 🧠 MODULE 1: GENERATIVE AI AND LLM FUNDAMENTALS

📁 Notes: [`01-LLM-Fundamentals/`](./01-LLM-Fundamentals/README.md) · 📘 Docs: [Hugging Face Transformers](https://huggingface.co/docs/transformers) · [PyTorch](https://pytorch.org/docs/stable/index.html) · [NumPy](https://numpy.org/doc/)

| # | Topic | Level | Notes file |
|---|---|---|---|
| 1 | Introduction to Generative AI | 🟢 | [01-Generative-AI.md](./01-LLM-Fundamentals/01-Generative-AI.md) |
| 2 | AI vs ML vs DL vs Generative AI | 🟢 | [01-Generative-AI.md](./01-LLM-Fundamentals/01-Generative-AI.md) |
| 3 | What are LLMs? | 🟢 | [02-LLM-Architecture.md](./01-LLM-Fundamentals/02-LLM-Architecture.md) |
| 4 | How LLMs work | 🟢 | [02-LLM-Architecture.md](./01-LLM-Fundamentals/02-LLM-Architecture.md) |
| 5 | Transformer architecture | 🟢 | [03-Transformer.md](./01-LLM-Fundamentals/03-Transformer.md) |
| 6 | Encoder, Decoder, Encoder-Decoder | 🟡 | [03-Transformer.md](./01-LLM-Fundamentals/03-Transformer.md) |
| 7 | Attention and Self-Attention | 🟢 | [04-Attention-Mechanism.md](./01-LLM-Fundamentals/04-Attention-Mechanism.md) |
| 8 | GPT, Claude, Gemini, Llama and other families | 🟡 | [07-LLM-Families.md](./01-LLM-Fundamentals/07-LLM-Families.md) |
| 9 | Training, pre-training, fine-tuning, inference | 🟢 | [08-Training-and-Inference.md](./01-LLM-Fundamentals/08-Training-and-Inference.md) |
| 10 | Tokenization | 🟢 | [05-Tokenization.md](./01-LLM-Fundamentals/05-Tokenization.md) |
| 11 | Build a custom tokenizer (BPE) | 🟡 | [05-Tokenization.md](./01-LLM-Fundamentals/05-Tokenization.md) |
| 12 | Tokens, limits, context windows, API costs | 🟢 | [06-Context-Window.md](./01-LLM-Fundamentals/06-Context-Window.md) |
| 13 | LLM capabilities and limitations | 🟢 | [09-Capabilities-and-Limitations.md](./01-LLM-Fundamentals/09-Capabilities-and-Limitations.md) |
| 14 | Hallucinations and model evaluation | 🟢 | [10-Hallucination-and-Evaluation.md](./01-LLM-Fundamentals/10-Hallucination-and-Evaluation.md) |

<details>
<summary><b>➕ Added prerequisites</b></summary>

- Linear algebra refresher: vectors, dot product, matrix multiplication
- Probability basics: softmax, sampling, temperature, top-k / top-p
- Embeddings preview (needed again in Module 5)
- Decoding strategies: greedy, beam search, sampling

</details>

**Per-topic checklist:** 🎯 learning objectives · 🔍 subtopics · 🧪 exercises · 📘 official docs · 📝 notes · ❓ interview questions

---

### 🔗 MODULE 2: ENVIRONMENT SETUP AND LANGCHAIN FUNDAMENTALS

📁 Notes: [`02-LangChain/`](./02-LangChain/README.md) · 📘 Docs: [Python](https://docs.python.org/3/) · [LangChain](https://docs.langchain.com/) · [OpenAI](https://platform.openai.com/docs/) · [Gemini](https://ai.google.dev/gemini-api/docs) · [Groq](https://console.groq.com/docs/) · [Anthropic](https://docs.anthropic.com/) · [Hugging Face](https://huggingface.co/docs)

| # | Topic | Level | Notes file |
|---|---|---|---|
| 1 | Python prerequisites | 🟢 | [00-Python-Prerequisites.md](./02-LangChain/00-Python-Prerequisites.md) |
| 2 | Virtual environments | 🟢 | [00-Python-Prerequisites.md](./02-LangChain/00-Python-Prerequisites.md) |
| 3 | API fundamentals | 🟢 | [01-API-Fundamentals.md](./02-LangChain/01-API-Fundamentals.md) |
| 4 | API keys and environment variables | 🟢 | [01-API-Fundamentals.md](./02-LangChain/01-API-Fundamentals.md) |
| 5 | OpenAI API | 🟢 | [02-Provider-APIs.md](./02-LangChain/02-Provider-APIs.md) |
| 6 | Google Gemini API | 🟢 | [02-Provider-APIs.md](./02-LangChain/02-Provider-APIs.md) |
| 7 | Groq API | 🟡 | [02-Provider-APIs.md](./02-LangChain/02-Provider-APIs.md) |
| 8 | Anthropic Claude API | 🟢 | [02-Provider-APIs.md](./02-LangChain/02-Provider-APIs.md) |
| 9 | Hugging Face Hub | 🟡 | [02-Provider-APIs.md](./02-LangChain/02-Provider-APIs.md) |
| 10 | API security and cost management | 🟢 | [03-API-Security-and-Cost.md](./02-LangChain/03-API-Security-and-Cost.md) |
| 11 | Introduction to LangChain | 🟢 | [04-Introduction.md](./02-LangChain/04-Introduction.md) |
| 12 | Installation and architecture | 🟢 | [04-Introduction.md](./02-LangChain/04-Introduction.md) |
| 13 | Models and chat models | 🟢 | [05-Models.md](./02-LangChain/05-Models.md) |
| 14 | Prompt templates | 🟢 | [06-Prompt-Templates.md](./02-LangChain/06-Prompt-Templates.md) |
| 15 | Dynamic prompts | 🟢 | [06-Prompt-Templates.md](./02-LangChain/06-Prompt-Templates.md) |
| 16 | Output parsers | 🟢 | [07-Output-Parsers.md](./02-LangChain/07-Output-Parsers.md) |
| 17 | LCEL | 🟢 | [08-LCEL.md](./02-LangChain/08-LCEL.md) |
| 18 | Chains and Runnable interfaces | 🟢 | [08-LCEL.md](./02-LangChain/08-LCEL.md) |
| 19 | Streaming responses | 🟢 | [09-Streaming.md](./02-LangChain/09-Streaming.md) |
| 20 | Async operations | 🟡 | [10-Async.md](./02-LangChain/10-Async.md) |

<details>
<summary><b>➕ Added prerequisites</b></summary>

- `.env` files and `python-dotenv`; never commit secrets (`.gitignore`)
- JSON, HTTP status codes, retries and rate limits
- Structured output / `with_structured_output`
- `asyncio` basics

</details>

---

### 💬 MODULE 3: BUILDING AI CHATBOTS

📁 Notes: [`03-AI-Chatbots/`](./03-AI-Chatbots/README.md) · 📘 Docs: [Streamlit](https://docs.streamlit.io/) · [Ollama](https://docs.ollama.com/) · [Groq](https://console.groq.com/docs/) · [Gemini](https://ai.google.dev/gemini-api/docs) · [Hugging Face](https://huggingface.co/docs) · [LangChain](https://docs.langchain.com/)

| # | Topic | Level |
|---|---|---|
| 1 | Chatbot architecture | 🟢 |
| 2 | Build your first LLM chatbot | 🟢 |
| 3 | LangChain + OpenAI integration | 🟢 |
| 4 | Streamlit interface | 🟢 |
| 5 | Conversation history | 🟢 |
| 6 | Message history and session management | 🟢 |
| 7 | Short-term vs long-term memory | 🟡 |
| 8 | Local LLMs with Ollama | 🟢 |
| 9 | Groq integration | 🟡 |
| 10 | Gemini integration | 🟡 |
| 11 | Hugging Face models | 🟡 |
| 12 | Streaming chatbot responses | 🟢 |
| 13 | Chatbot deployment | 🟡 |

**Projects:** [OpenAI Q&A](./Projects/01-QnA-Chatbot/README.md) · [Offline Ollama](./Projects/01a-Ollama-Chatbot/README.md) · [Groq](./Projects/01b-Groq-Chatbot/README.md) · [Gemini](./Projects/01c-Gemini-Chatbot/README.md) · [Hugging Face](./Projects/01d-HF-Chatbot/README.md)

Each project README covers: problem statement · architecture · tech stack · folder structure · implementation steps · testing checklist · future improvements.

---

### 🕹️ MODULE 4: AI AGENTS AND TOOL CALLING

📁 Notes: [`04-AI-Agents/`](./04-AI-Agents/README.md) · 📘 Docs: [LangChain](https://docs.langchain.com/) · [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview) · [OpenAI](https://platform.openai.com/docs/) · [Anthropic](https://docs.anthropic.com/)

| # | Topic | Level |
|---|---|---|
| 1 | What are AI Agents? | 🟢 |
| 2 | Agent vs traditional chatbot | 🟢 |
| 3 | Agent architecture | 🟢 |
| 4 | ReAct framework | 🟢 |
| 5 | Reasoning and acting | 🟢 |
| 6 | Function calling | 🟢 |
| 7 | Tool calling | 🟢 |
| 8 | Creating custom tools | 🟢 |
| 9 | Built-in tools | 🟡 |
| 10 | Tool selection and execution | 🟢 |
| 11 | Agent execution loops | 🟢 |
| 12 | Error handling | 🟢 |
| 13 | Agent security (prompt injection, least privilege) | 🟢 |
| 14 | Human approval and control | 🟢 |

**Projects:** 🧮 Calculator Agent · 🔎 Google Search Agent · 🗄️ PostgreSQL SQL Agent · 🐙 GitHub Automation Agent · 📧 Gmail/Email Assistant · 🎫 Jira Automation Agent

> [!WARNING]
> Agents that write to databases, email or issue trackers need **read-only credentials by default, allow-lists, and human approval for destructive actions.** Document these in each project's security section.

---

### 📚 MODULE 5: RETRIEVAL AUGMENTED GENERATION (RAG)

📁 Notes: [`05-RAG/`](./05-RAG/README.md) · 📘 Docs: [ChromaDB](https://docs.trychroma.com/) · [Pinecone](https://docs.pinecone.io/) · [FAISS](https://faiss.ai/) · [LangChain](https://docs.langchain.com/) · [Hugging Face](https://huggingface.co/docs)

| Phase | Topics | Level |
|---|---|---|
| **Concepts** | What is RAG · Why needed · Architecture · RAG vs fine-tuning | 🟢 |
| **Embeddings** | Embeddings · Vector representations · Similarity search · Cosine similarity · Embedding models | 🟢 |
| **Vector stores** | Vector databases · Pinecone · ChromaDB · FAISS · Vector storage · Indexing | 🟢 |
| **Ingestion** | Document loaders · PDF/DOCX/CSV/web loaders · Text splitting · Chunk size and overlap | 🟢 |
| **Retrieval** | Retrieval strategies · Metadata filtering · Reranking · Hybrid search · Query transformation | 🟡 |
| **Scale and quality** | Multi-document RAG · Evaluation · Optimization · Security and limitations | 🟡 |

**Projects:** PDF Q&A Chatbot · Website RAG Chatbot · Multi-PDF Chatbot · Advanced RAG Application

```mermaid
flowchart LR
    subgraph Ingestion
        A[Documents] --> B[Loader]
        B --> C[Text Splitter]
        C --> D[Embedding Model]
        D --> E[(Vector DB)]
    end
    subgraph Query
        Q[User Question] --> QE[Embed Query]
        QE --> R[Retriever]
        E --> R
        R --> RR[Reranker]
        RR --> P[Prompt + Context]
        P --> L[LLM]
        L --> ANS[Answer with Sources]
    end
```

---

### 🕸️ MODULE 6: PYDANTIC AND LANGGRAPH

📁 Notes: [`06-LangGraph/`](./06-LangGraph/README.md) · 📘 Docs: [Pydantic](https://docs.pydantic.dev/latest/) · [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview)

| Phase | Topics | Level |
|---|---|---|
| **Pydantic** | Fundamentals · Validation · Type safety · Models | 🟢 |
| **Core graph** | Intro · Graphs vs chains · StateGraph · Nodes and edges · State management | 🟢 |
| **Control flow** | Conditional edges · Routing · ToolNode · Multiple tools · Parallel execution | 🟢 |
| **Persistence** | Checkpointing · Persistence · Short-term memory · Long-term memory | 🟢 |
| **Human control** | Human-in-the-loop · Interrupts and resume | 🟢 |
| **Applications** | RAG with LangGraph · Multi-agent systems · Agent coordination | 🟡 |
| **Reliability** | Error handling and retries · Production workflows | 🟡 |

**Projects:** LangGraph Chatbot · LangGraph RAG App · Human Approval Workflow · Multi-Agent AI Blog Generator

---

### ⚙️ MODULE 7: FASTAPI, BACKEND DEVELOPMENT AND DEPLOYMENT

📁 Notes: [`07-FastAPI-Deployment/`](./07-FastAPI-Deployment/README.md) · 📘 Docs: [FastAPI](https://fastapi.tiangolo.com/) · [PostgreSQL](https://www.postgresql.org/docs/) · [SQLAlchemy](https://docs.sqlalchemy.org/) · [Alembic](https://alembic.sqlalchemy.org/en/latest/) · [Redis](https://redis.io/docs/latest/) · [Docker](https://docs.docker.com/)

| Phase | Topics | Level |
|---|---|---|
| **Web basics** | HTTP · REST APIs · FastAPI fundamentals · Path/query params · Request/response models · Pydantic integration | 🟢 |
| **Core features** | Dependency injection · Middleware · Async/await · Background tasks | 🟢 |
| **Security** | Authentication and authorization · JWT · OAuth 2.0 fundamentals | 🟢 |
| **Data** | Database integration · PostgreSQL · SQLAlchemy · Alembic · Redis | 🟢 |
| **Quality** | API testing · Logging and error handling | 🟢 |
| **AI integration** | FastAPI + LangChain · AI chatbot REST API | 🟢 |
| **Ops** | Docker · Deployment · Monitoring and tracing · CI/CD | 🟡 |

> [!IMPORTANT]
> **LangSmith** (tracing and evaluation) and **LangServe** need a status check before you document them. LangServe has been de-emphasized in favor of LangGraph-based deployment, so confirm its current status in the [LangChain docs](https://docs.langchain.com/) before using it in a new project.

**Capstone:** Production-style AI Chatbot REST API with FastAPI + PostgreSQL + Redis + LangChain + LangGraph.

---

### ☁️ MODULE 8: MODEL CONTEXT PROTOCOL (MCP) AND AWS BEDROCK

📁 Notes: [`08-MCP-AWS-Bedrock/`](./08-MCP-AWS-Bedrock/README.md) · 📘 Docs: [MCP](https://modelcontextprotocol.io/docs/) · [AWS](https://docs.aws.amazon.com/) · [Bedrock](https://docs.aws.amazon.com/bedrock/) · [Lambda](https://docs.aws.amazon.com/lambda/) · [EC2](https://docs.aws.amazon.com/ec2/)

| Phase | Topics | Level |
|---|---|---|
| **MCP** | What and why · Architecture · Client and server · Tools · Resources · Prompts · Transports · Custom server · Agent integration · Security | 🟢 |
| **AWS basics** | AWS fundamentals · IAM | 🟢 |
| **Bedrock** | Introduction · Foundation models · Model invocation · Bedrock with LangChain · Bedrock chatbot | 🟢 |
| **Production** | RAG with Bedrock · AWS vector search options · Lambda · EC2 · Load balancing · SSL/HTTPS · Monitoring · Production deployment · CI/CD | 🟡 |

**Projects:** Custom MCP Server · MCP-powered AI Agent · AWS Bedrock Chatbot · Production RAG on AWS · Serverless AI API

---

## 📘 3. Official Documentation Links

Full index: [`Resources/Official-Documentation.md`](./Resources/Official-Documentation.md)

| Technology | Official Documentation |
|---|---|
| Python | [docs.python.org/3](https://docs.python.org/3/) |
| NumPy | [numpy.org/doc](https://numpy.org/doc/) |
| PyTorch | [pytorch.org/docs](https://pytorch.org/docs/stable/index.html) |
| Hugging Face | [huggingface.co/docs](https://huggingface.co/docs) |
| Transformers | [huggingface.co/docs/transformers](https://huggingface.co/docs/transformers) |
| OpenAI API | [platform.openai.com/docs](https://platform.openai.com/docs/) |
| Gemini API | [ai.google.dev/gemini-api/docs](https://ai.google.dev/gemini-api/docs) |
| Anthropic | [docs.anthropic.com](https://docs.anthropic.com/) |
| Groq | [console.groq.com/docs](https://console.groq.com/docs/) |
| Ollama | [docs.ollama.com](https://docs.ollama.com/) |
| LangChain | [docs.langchain.com](https://docs.langchain.com/) |
| LangGraph | [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview) |
| Streamlit | [docs.streamlit.io](https://docs.streamlit.io/) |
| Pydantic | [docs.pydantic.dev](https://docs.pydantic.dev/latest/) |
| FastAPI | [fastapi.tiangolo.com](https://fastapi.tiangolo.com/) |
| PostgreSQL | [postgresql.org/docs](https://www.postgresql.org/docs/) |
| SQLAlchemy | [docs.sqlalchemy.org](https://docs.sqlalchemy.org/) |
| Alembic | [alembic.sqlalchemy.org](https://alembic.sqlalchemy.org/en/latest/) |
| Redis | [redis.io/docs](https://redis.io/docs/latest/) |
| ChromaDB | [docs.trychroma.com](https://docs.trychroma.com/) |
| Pinecone | [docs.pinecone.io](https://docs.pinecone.io/) |
| FAISS | [faiss.ai](https://faiss.ai/) |
| Docker | [docs.docker.com](https://docs.docker.com/) |
| MCP | [modelcontextprotocol.io/docs](https://modelcontextprotocol.io/docs/) |
| AWS | [docs.aws.amazon.com](https://docs.aws.amazon.com/) |
| AWS Bedrock | [Bedrock docs](https://docs.aws.amazon.com/bedrock/) |
| AWS Lambda | [Lambda docs](https://docs.aws.amazon.com/lambda/) |
| AWS EC2 | [EC2 docs](https://docs.aws.amazon.com/ec2/) |

---

## 📝 4. Note-Taking System

Every topic gets its own file from [`Resources/Note-Template.md`](./Resources/Note-Template.md). The master README stays an **index**; detailed notes live in the topic files.

<details>
<summary><b>📄 Click to view the 14-section topic note template</b></summary>

```markdown
# Topic Name

## 1. Definition
## 2. Why Do We Need It?
## 3. How Does It Work?
## 4. Architecture / Workflow        (Mermaid diagram if useful)
## 5. Important Terminology
## 6. Code Example                   (simple, runnable Python)
## 7. Line-by-Line Explanation
## 8. Real-World Applications
## 9. Advantages and Limitations
## 10. Common Mistakes
## 11. Interview Questions           (Beginner / Intermediate / Advanced)
## 12. Revision Summary
## 13. Official Documentation        (verified links only)
## 14. Practice                      (at least 2 exercises)
```

</details>

---

## 📂 5. Notes Folder Structure

```text
Generative-AI-Roadmap/
│
├── README.md
│
├── 01-LLM-Fundamentals/
│   ├── README.md
│   ├── 01-Generative-AI.md
│   ├── 02-LLM-Architecture.md
│   ├── 03-Transformer.md
│   ├── 04-Attention-Mechanism.md
│   ├── 05-Tokenization.md
│   ├── 06-Context-Window.md
│   ├── 07-LLM-Families.md
│   ├── 08-Training-and-Inference.md
│   ├── 09-Capabilities-and-Limitations.md
│   └── 10-Hallucination-and-Evaluation.md
│
├── 02-LangChain/
│   ├── README.md
│   ├── 00-Python-Prerequisites.md
│   ├── 01-API-Fundamentals.md
│   ├── 02-Provider-APIs.md
│   ├── 03-API-Security-and-Cost.md
│   ├── 04-Introduction.md
│   ├── 05-Models.md
│   ├── 06-Prompt-Templates.md
│   ├── 07-Output-Parsers.md
│   ├── 08-LCEL.md
│   ├── 09-Streaming.md
│   ├── 10-Async.md
│   ├── 11-LangChain.md
│   ├── 12-Adding-Memory-to-llm.md
│   └── 13-Structured-output.md
├── 03-AI-Chatbots/
├── 04-AI-Agents/
├── 05-RAG/
├── 06-LangGraph/
├── 07-FastAPI-Deployment/
├── 08-MCP-AWS-Bedrock/
│
├── Projects/
│   ├── README.md
│   ├── 01-QnA-Chatbot/
│   ├── 02-Google-Search-Agent/
│   ├── 03-PDF-RAG/
│   ├── 04-SQL-Agent/
│   ├── 05-LangGraph-Agent/
│   └── 06-MCP-Server/
│
├── Interview-Preparation/
│   ├── LLM-Interview-Questions.md
│   ├── LangChain-Interview-Questions.md
│   ├── RAG-Interview-Questions.md
│   ├── Agent-Interview-Questions.md
│   └── System-Design-Questions.md
│
└── Resources/
    ├── Official-Documentation.md
    ├── Note-Template.md
    └── Useful-Resources.md
```

> [!TIP]
> Module folders `03`–`08` follow the same pattern: one `README.md` index plus one numbered `.md` file per topic in the module tables above.

---

## ✅ 6. Learning Tracker

### 📊 Overall progress

| Module | Status | Docs read | Notes | Project |
|---|:---:|:---:|:---:|:---:|
| 1 · LLM Fundamentals | ⬜ Not started | ⬜ | ⬜ | ⬜ |
| 2 · LangChain | ⬜ Not started | ⬜ | ⬜ | ⬜ |
| 3 · Chatbots | ⬜ Not started | ⬜ | ⬜ | ⬜ |
| 4 · Agents | ⬜ Not started | ⬜ | ⬜ | ⬜ |
| 5 · RAG | ⬜ Not started | ⬜ | ⬜ | ⬜ |
| 6 · LangGraph | ⬜ Not started | ⬜ | ⬜ | ⬜ |
| 7 · FastAPI | ⬜ Not started | ⬜ | ⬜ | ⬜ |
| 8 · MCP + AWS | ⬜ Not started | ⬜ | ⬜ | ⬜ |

Status key: ⬜ Not started · 🟨 In progress · ✅ Done

### 📋 Per-module checklist (copy for each module)

- [ ] Read the official documentation
- [ ] Understand the theoretical concepts
- [ ] Create detailed notes
- [ ] Write code examples
- [ ] Complete practical exercises
- [ ] Build the module project
- [ ] Revise the concepts
- [ ] Complete interview questions

### 🔁 Topics to revise

| Topic | Last revised | Confidence (1–5) |
|---|---|:---:|
| _add as you go_ | | |

### 📖 Documentation reading progress

- [ ] Python · [ ] PyTorch · [ ] Transformers · [ ] OpenAI · [ ] Gemini · [ ] Anthropic · [ ] Groq · [ ] Ollama
- [ ] LangChain · [ ] LangGraph · [ ] Streamlit · [ ] Pydantic · [ ] FastAPI · [ ] PostgreSQL · [ ] SQLAlchemy · [ ] Alembic
- [ ] Redis · [ ] ChromaDB · [ ] Pinecone · [ ] FAISS · [ ] Docker · [ ] MCP · [ ] AWS IAM · [ ] Bedrock · [ ] Lambda · [ ] EC2

---

## 📊 7. Architecture Diagrams

### 1 · Transformer architecture

```mermaid
flowchart TB
    I[Input Tokens] --> E[Token Embedding + Positional Encoding]
    E --> A
    subgraph Block["Transformer Block × N"]
        direction TB
        A[Multi-Head Self-Attention] --> N1[Add and Norm]
        N1 --> F[Feed-Forward Network]
        F --> N2[Add and Norm]
    end
    N2 --> O[Linear + Softmax]
    O --> P[Next-Token Probabilities]
```

### 2 · LLM inference workflow

```mermaid
flowchart LR
    A[Prompt] --> B[Tokenizer]
    B --> C[Token IDs]
    C --> D[Model Forward Pass]
    D --> E[Logits]
    E --> F[Sampling: temperature / top-p]
    F --> G[Next Token]
    G -->|append and repeat| D
    G --> H[Detokenize]
    H --> I[Response]
```

### 3 · LangChain application

```mermaid
flowchart LR
    U[User Input] --> PT[Prompt Template]
    PT --> M[Chat Model]
    M --> OP[Output Parser]
    OP --> R[Result]
    M -.-> T[Tools]
    M -.-> MEM[Message History]
```

### 4 · AI agent execution cycle

```mermaid
flowchart TD
    G[Goal] --> T[Thought: reason about next step]
    T --> A{Need a tool?}
    A -- Yes --> C[Action: call tool]
    C --> O[Observation: tool result]
    O --> T
    A -- No --> F[Final Answer]
```

### 5 · Tool-calling workflow

```mermaid
sequenceDiagram
    participant U as User
    participant App as Application
    participant LLM as LLM
    participant Tool as Tool / API
    U->>App: Question
    App->>LLM: Messages + tool schemas
    LLM-->>App: tool_call(name, arguments)
    App->>Tool: Execute with validated arguments
    Tool-->>App: Result
    App->>LLM: Tool result message
    LLM-->>App: Final answer
    App-->>U: Response
```

### 6 · RAG architecture

See the pipeline in [Module 5](#-module-5-retrieval-augmented-generation-rag).

### 7 · Vector database retrieval

```mermaid
flowchart LR
    Q[Query text] --> EM[Embedding model]
    EM --> QV[Query vector]
    QV --> ANN[Approximate nearest neighbor search]
    IDX[(Vector index)] --> ANN
    ANN --> TOP[Top-k chunks + metadata]
    TOP --> FLT[Metadata filter / rerank]
    FLT --> CTX[Context for LLM]
```

### 8 · LangGraph workflow

```mermaid
flowchart TD
    S([START]) --> R[Router node]
    R -->|needs tools| T[ToolNode]
    R -->|direct answer| L[LLM node]
    T --> L
    L --> H{Needs approval?}
    H -- Yes --> I[Interrupt: wait for human]
    I --> L
    H -- No --> E([END])
```

### 9 · FastAPI AI application

```mermaid
flowchart LR
    C[Client] --> LB[Reverse proxy / HTTPS]
    LB --> API[FastAPI]
    API --> AUTH[JWT auth]
    API --> LG[LangChain / LangGraph]
    LG --> LLM[LLM provider]
    API --> PG[(PostgreSQL)]
    API --> RD[(Redis cache)]
    LG --> VDB[(Vector DB)]
```

### 10 · MCP client-server

```mermaid
flowchart LR
    subgraph Host["Host app (agent / IDE)"]
        CL1[MCP Client 1]
        CL2[MCP Client 2]
    end
    CL1 <-->|stdio or HTTP| S1[MCP Server: files]
    CL2 <-->|stdio or HTTP| S2[MCP Server: database]
    S1 --- R1[Tools · Resources · Prompts]
    S2 --- R2[Tools · Resources · Prompts]
```

### 11 · AWS Bedrock deployment

```mermaid
flowchart LR
    U[Users] --> CF[HTTPS / API Gateway]
    CF --> LM[AWS Lambda or EC2]
    LM -->|IAM role| BR[Amazon Bedrock: foundation models]
    LM --> VS[(Vector store)]
    LM --> CW[CloudWatch logs and metrics]
```

> Diagrams are conceptual. Check each one renders on GitHub when you commit.

---

## 🛠️ 8. Project-Based Learning

| # | Project | Difficulty | Core concepts | Module |
|:-:|---|:---:|---|:-:|
| 1 | OpenAI Q&A Chatbot | 🟢 Beginner | Prompts, LCEL, Streamlit | 2–3 |
| 2 | Offline Ollama Chatbot | 🟢 Beginner | Local LLMs | 3 |
| 3 | Groq / Gemini / HF Chatbots | 🟢 Beginner | Provider integration | 3 |
| 4 | Calculator Agent | 🟢 Beginner | Custom tools | 4 |
| 5 | Google Search Agent | 🟡 Intermediate | Tool calling, ReAct | 4 |
| 6 | PDF Q&A Chatbot | 🟡 Intermediate | Loaders, chunking, embeddings | 5 |
| 7 | Website / Multi-PDF RAG | 🟡 Intermediate | Multi-source retrieval | 5 |
| 8 | PostgreSQL SQL Agent | 🟡 Intermediate | Safe SQL, read-only access | 4 |
| 9 | GitHub / Email / Jira Agents | 🟠 Upper-intermediate | OAuth, API security, approvals | 4 |
| 10 | LangGraph Chatbot | 🟡 Intermediate | StateGraph, checkpointing | 6 |
| 11 | Human Approval Workflow | 🟠 Upper-intermediate | Interrupts and resume | 6 |
| 12 | Advanced RAG App | 🔴 Advanced | Hybrid search, reranking, evaluation | 5 |
| 13 | Multi-Agent Blog Generator | 🔴 Advanced | Agent coordination | 6 |
| 14 | Production Chatbot REST API | 🔴 Advanced | FastAPI, Postgres, Redis, Docker | 7 |
| 15 | Custom MCP Server + MCP Agent | 🔴 Advanced | MCP tools/resources | 8 |
| 16 | Bedrock Chatbot, Production RAG, Serverless AI API | 🔴 Advanced | AWS, IAM, Lambda | 8 |

### 📦 Per-project README checklist

Every project folder gets a `README.md` with:

- [ ] Difficulty and learning objectives
- [ ] Required concepts and tech stack
- [ ] Architecture diagram (Mermaid)
- [ ] Folder structure
- [ ] Step-by-step implementation plan
- [ ] Testing strategy
- [ ] Deployment strategy
- [ ] Setup instructions and `.env.example`
- [ ] Honest status (planned / in progress / done); **no fabricated results**

### Project status

| Project | Status |
|---|:---:|
| All projects above | ⬜ Not started |

---

## 🎯 9. Interview Preparation

Question banks live in [`Interview-Preparation/`](./Interview-Preparation/). Each area should include **conceptual, coding, debugging and architecture** questions.

| Area | File |
|---|---|
| Python for AI Engineering | [Python-AI-Interview.md](./Interview-Preparation/Python-AI-Interview.md) |
| LLM fundamentals and Transformers | [LLM-Interview-Questions.md](./Interview-Preparation/LLM-Interview-Questions.md) |
| LangChain and Prompt Engineering | [LangChain-Interview-Questions.md](./Interview-Preparation/LangChain-Interview-Questions.md) |
| AI Agents and Tool Calling | [Agent-Interview-Questions.md](./Interview-Preparation/Agent-Interview-Questions.md) |
| RAG and Vector Databases | [RAG-Interview-Questions.md](./Interview-Preparation/RAG-Interview-Questions.md) |
| LangGraph | [LangGraph-Interview-Questions.md](./Interview-Preparation/LangGraph-Interview-Questions.md) |
| FastAPI and Backend | [Backend-Interview-Questions.md](./Interview-Preparation/Backend-Interview-Questions.md) |
| MCP and AWS Bedrock | [MCP-AWS-Interview-Questions.md](./Interview-Preparation/MCP-AWS-Interview-Questions.md) |
| AI System Design | [System-Design-Questions.md](./Interview-Preparation/System-Design-Questions.md) |

---

## ♻️ 10. Deprecated APIs and Modern Alternatives

> [!CAUTION]
> LangChain changes quickly. Treat this table as a starting point and confirm against the [current docs](https://docs.langchain.com/) before writing notes.

| Older pattern | Modern direction |
|---|---|
| `LLMChain`, `SequentialChain` | LCEL (`prompt \| model \| parser`) |
| `ConversationChain`, `ConversationBufferMemory` | Message history with `RunnableWithMessageHistory`, or LangGraph checkpointers |
| `initialize_agent`, `AgentExecutor` | LangGraph-based agents |
| `langchain.llms.*` / `chat_models` imports from core package | Provider packages (`langchain-openai`, `langchain-google-genai`, etc.) |
| LangServe for new deployments | Verify current status; prefer FastAPI + LangGraph |

---

<div align="center">

**⭐ Learn in public · Take notes · Build projects · Revise often ⭐**

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:2c5364,100:0f2027&height=100&section=footer" alt="footer" width="100%"/>

</div>
