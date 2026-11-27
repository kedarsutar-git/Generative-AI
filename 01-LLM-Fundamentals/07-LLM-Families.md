# 🧬 LLM Families

> Notes on the major families of Large Language Models: how they are classified, who builds them, how they differ, and how to choose between them.

> ⚠️ **Note:** The LLM landscape changes very fast. Family names and architectures here are stable concepts, but specific versions and benchmarks go out of date quickly. Always check each provider's docs for the latest models.

---

## 📑 Table of Contents

1. [What is an LLM Family?](#1-what-is-an-llm-family)
2. [Classification by Architecture](#2-classification-by-architecture)
3. [Classification by Access (Open vs Closed)](#3-classification-by-access-open-vs-closed)
4. [Overview Map of Major Families](#4-overview-map-of-major-families)
5. [Closed / Proprietary Families](#5-closed--proprietary-families)
6. [Open-Weight Families](#6-open-weight-families)
7. [Classic Foundation Families (BERT, T5, etc.)](#7-classic-foundation-families-bert-t5-etc)
8. [Model Sizes and Variants Inside a Family](#8-model-sizes-and-variants-inside-a-family)
9. [Specialized Families](#9-specialized-families)
10. [Evolution Timeline](#10-evolution-timeline)
11. [How to Choose a Model](#11-how-to-choose-a-model)
12. [Using Different Families in Code](#12-using-different-families-in-code)
13. [Cheat Sheet](#13-cheat-sheet)
14. [Quick Revision Q&A](#14-quick-revision-qa)

---

## 1. What is an LLM Family?

An **LLM family** is a group of models that share the **same creator, core architecture, training approach, and naming line**, released in multiple **versions** and **sizes**.

```
Family  →  Version  →  Size / Variant
GPT     →  GPT-4    →  mini / turbo / full
Llama   →  Llama 3  →  8B / 70B / 405B
Claude  →  Claude 3 →  Haiku / Sonnet / Opus
```

```mermaid
flowchart TD
    A["🏢 Organization"] --> B["🧬 Model Family"]
    B --> C["📦 Generation / Version"]
    C --> D["📏 Size Tier<br/>(small / medium / large)"]
    D --> E["🎯 Variant<br/>(base / instruct / chat / code / vision)"]
```

---

## 2. Classification by Architecture

All modern LLMs are built on the **Transformer**, but they use it in three different ways.

```mermaid
flowchart TD
    T["🔷 Transformer Architecture"] --> E["Encoder-only"]
    T --> D["Decoder-only"]
    T --> ED["Encoder-Decoder"]

    E --> E1["Understands text<br/>BERT, RoBERTa, DistilBERT"]
    D --> D1["Generates text<br/>GPT, Llama, Claude, Gemini, Mistral"]
    ED --> ED1["Text → Text tasks<br/>T5, BART, FLAN-T5"]
```

| Type | Reads text | Generates text | Best for | Examples |
|---|---|---|---|---|
| **Encoder-only** | ✅ (bidirectional) | ❌ | Classification, NER, embeddings, search | BERT, RoBERTa, DistilBERT |
| **Decoder-only** | ✅ (left to right) | ✅ | Chat, writing, coding, reasoning | GPT, Llama, Mistral, Claude, Gemini |
| **Encoder-Decoder** | ✅ | ✅ | Translation, summarization | T5, BART, FLAN-T5 |

### Visual: how each one works

```
ENCODER-ONLY (BERT)
 "The [MASK] sat on the mat"
   ←──────── sees both sides ────────→
 Output: understanding / label / embedding

DECODER-ONLY (GPT-style)
 "The cat sat on the ..."
   ──────► predicts next token only ──────►
 Output: "mat"

ENCODER-DECODER (T5)
 Input text ──► [ENCODER] ──context──► [DECODER] ──► Output text
 "translate English to French: Hello"           "Bonjour"
```

> 💡 Today, almost all popular chat LLMs are **decoder-only**.

---

## 3. Classification by Access (Open vs Closed)

```mermaid
flowchart LR
    A["LLM Families"] --> B["🔒 Closed / Proprietary<br/>(API access only)"]
    A --> C["🔓 Open-Weight<br/>(download weights)"]
    B --> B1["GPT (OpenAI)"]
    B --> B2["Claude (Anthropic)"]
    B --> B3["Gemini (Google)"]
    C --> C1["Llama (Meta)"]
    C --> C2["Mistral"]
    C --> C3["Qwen (Alibaba)"]
    C --> C4["DeepSeek"]
    C --> C5["Gemma (Google)"]
```

| | Closed / Proprietary | Open-Weight |
|---|---|---|
| **Access** | API / app only | Download and run yourself |
| **Customization** | Limited (prompting, some fine-tuning) | Full fine-tuning possible |
| **Privacy** | Data goes to provider | Can run fully local / on-prem |
| **Cost model** | Pay per token | Pay for your own hardware |
| **Setup effort** | Very easy | Needs GPUs / infra |
| **Top capability** | Usually frontier-level | Close, and improving fast |

> 📝 "Open-weight" is not always the same as fully "open-source". Weights may be public while training data and code are not, and licenses can have restrictions.

---

## 4. Overview Map of Major Families

```mermaid
mindmap
  root((LLM Families))
    OpenAI
      GPT
      o-series reasoning models
    Anthropic
      Claude
    Google
      Gemini
      Gemma
      T5 / PaLM history
    Meta
      Llama
    Mistral AI
      Mistral
      Mixtral
    Alibaba
      Qwen
    DeepSeek
      DeepSeek-V / R
    Microsoft
      Phi
    xAI
      Grok
    Cohere
      Command
    Classic
      BERT
      T5
      BART
```

---

## 5. Closed / Proprietary Families

### 🟢 GPT (OpenAI)
- Decoder-only; started the modern chat LLM wave.
- Strong general-purpose, multimodal, tool use, large ecosystem.
- Also has a separate line of **reasoning-focused** models that "think" longer before answering.
- Access: API and ChatGPT.

### 🟠 Claude (Anthropic)
- Decoder-only, trained with a strong focus on safety and helpfulness (Constitutional AI approach).
- Known for long context, coding, writing, and agentic / tool-use workflows.
- Offered in multiple tiers, typically small/fast to large/most capable.
- Access: API, Claude apps, and cloud platforms.

### 🔵 Gemini (Google / DeepMind)
- Natively **multimodal** (text, images, audio, video).
- Very large context windows, deep integration with Google products.
- Access: API, Google AI Studio, Vertex AI, Gemini app.

### ⚫ Grok (xAI)
- Integrated with the X platform, real-time info focus.

### 🟣 Command (Cohere)
- Enterprise-focused: RAG, search, and embeddings.

```
Closed families: strongest out of the box, easiest to use,
but you depend on the provider's API, pricing, and policies.
```

---

## 6. Open-Weight Families

### 🦙 Llama (Meta)
- Most influential open-weight family; huge community and fine-tune ecosystem.
- Multiple sizes (small for laptops up to very large for servers).
- Base and instruct variants.

### 🌬️ Mistral / Mixtral (Mistral AI)
- Efficient models with strong performance per size.
- **Mixtral** uses **Mixture of Experts (MoE)**.

### 🐉 Qwen (Alibaba)
- Wide range of sizes, strong multilingual and coding variants.
- Includes vision-language and code-specific models.

### 🔍 DeepSeek
- Known for efficient training/inference and strong reasoning and coding models.
- Uses MoE-style architectures.

### 💎 Gemma (Google)
- Lightweight open models derived from Gemini research.
- Good for on-device and small-GPU use.

### 🔬 Phi (Microsoft)
- **Small Language Models (SLMs)** trained on high-quality data; strong for their size.

```mermaid
flowchart LR
    subgraph Small["📱 Small (1B–10B)<br/>laptop / phone"]
      A1["Phi"]
      A2["Gemma"]
      A3["Llama small"]
      A4["Qwen small"]
    end
    subgraph Mid["🖥️ Medium (10B–70B)<br/>single/multi GPU"]
      B1["Mistral / Mixtral"]
      B2["Llama mid"]
      B3["Qwen mid"]
    end
    subgraph Large["☁️ Large (100B+)<br/>GPU cluster"]
      C1["Llama large"]
      C2["DeepSeek"]
    end
```

---

## 7. Classic Foundation Families (BERT, T5, etc.)

These are older but still important to learn and still widely used for specific tasks.

| Family | Type | Creator | Typical use |
|---|---|---|---|
| **BERT** | Encoder-only | Google | Text classification, QA, sentence embeddings |
| **RoBERTa** | Encoder-only | Meta | Improved BERT training |
| **DistilBERT** | Encoder-only | Hugging Face | Small, fast BERT |
| **T5 / FLAN-T5** | Encoder-Decoder | Google | Text-to-text tasks, summarization |
| **BART** | Encoder-Decoder | Meta | Summarization, text generation |
| **GPT-2** | Decoder-only | OpenAI | Early generative model, good for learning |

> 🎓 Great for study: **GPT-2** and **nanoGPT** are small enough to read, run, and understand fully.

---

## 8. Model Sizes and Variants Inside a Family

```mermaid
flowchart TD
    F["🧬 One Family"] --> S["Sizes"]
    F --> V["Variants"]
    S --> S1["Small: fast, cheap"]
    S --> S2["Medium: balanced"]
    S --> S3["Large: most capable, slowest"]
    V --> V1["Base<br/>(raw next-token predictor)"]
    V --> V2["Instruct / Chat<br/>(follows instructions)"]
    V --> V3["Code<br/>(programming focus)"]
    V --> V4["Vision / Multimodal"]
    V --> V5["Reasoning"]
    V --> V6["Quantized<br/>(compressed to run on less memory)"]
```

### Size vs trade-offs

```
Capability   ▲                          ●  Large
             │                  ●  Medium
             │          ●  Small
             └──────────────────────────────►
                    Cost / Latency / Hardware needed
```

### Base vs Instruct

| | Base model | Instruct / Chat model |
|---|---|---|
| Training | Pre-trained on raw text | Further tuned (SFT + RLHF / preference tuning) |
| Behavior | Continues text | Follows instructions, answers questions |
| Use | Research, fine-tuning start point | Apps, chatbots, assistants |

---

## 9. Specialized Families

| Category | Examples | Purpose |
|---|---|---|
| **Code models** | Code-focused variants of Llama, Qwen, DeepSeek, Mistral | Code generation, completion, review |
| **Multimodal models** | Gemini, GPT with vision, Claude with vision, Qwen-VL | Text + image (+ audio/video) understanding |
| **Embedding models** | BERT-style sentence encoders, provider embedding APIs | Search, RAG, similarity |
| **Reasoning models** | Dedicated "thinking" model lines | Math, logic, multi-step problems |
| **Domain models** | Medical, legal, finance fine-tunes (e.g. BioGPT for biomedical text) | Specialist knowledge |
| **Small / on-device** | Phi, Gemma, small Llama/Qwen | Edge, mobile, offline |

---

## 10. Evolution Timeline

```mermaid
timeline
    title Rise of LLM Families (simplified)
    2017 : Transformer paper "Attention Is All You Need"
    2018 : BERT (encoder-only) and GPT-1
    2019 : GPT-2, T5, RoBERTa
    2020 : GPT-3 shows few-shot learning at scale
    2022 : ChatGPT popularizes chat LLMs
    2023 : Llama open weights, Claude, Mistral, Gemini announced
    2024 : Multimodal, long context, MoE, strong small models
    2025 : Reasoning models and agentic workflows go mainstream
```

---

## 11. How to Choose a Model

```mermaid
flowchart TD
    A["Start: What do you need?"] --> B{"Need data to stay<br/>private / on-prem?"}
    B -- Yes --> C["🔓 Open-weight<br/>Llama / Qwen / Mistral / Gemma"]
    B -- No --> D{"Need best quality<br/>with least setup?"}
    D -- Yes --> E["🔒 Closed API<br/>GPT / Claude / Gemini"]
    D -- No --> F{"Tight budget or<br/>low latency?"}
    F -- Yes --> G["Small model<br/>Phi / Gemma / small tiers"]
    F -- No --> H["Medium or large model<br/>based on task difficulty"]
    C --> I{"Limited hardware?"}
    I -- Yes --> J["Small or quantized model"]
    I -- No --> K["Larger open model"]
```

### Selection checklist

- **Task type:** chat, coding, summarization, classification, RAG, agents?
- **Quality needed:** prototype vs production-critical
- **Context length:** how much text per request (see token limit notes)
- **Cost:** per-token API price vs GPU cost
- **Latency:** real-time vs batch
- **Privacy / compliance:** can data leave your environment?
- **Modalities:** text only, or images/audio too?
- **License:** commercial use allowed?

---

## 12. Using Different Families in Code

### Closed API example (generic pattern)

```python
from anthropic import Anthropic

client = Anthropic()
response = client.messages.create(
    model="your-model-name",
    max_tokens=300,
    messages=[{"role": "user", "content": "Explain LLM families in 3 lines."}],
)
print(response.content[0].text)
```

### Open-weight example with Hugging Face Transformers

```python
from transformers import AutoTokenizer, AutoModelForCausalLM

model_id = "your-org/your-open-model"   # e.g. a Llama / Qwen / Gemma / Phi repo
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id)

inputs = tokenizer("Explain LLM families briefly.", return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=100)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

### Swapping families with LangChain

```python
from langchain.chat_models import init_chat_model

# Same interface, different families: only the model name/provider changes
llm = init_chat_model("your-model-name", model_provider="your-provider")
print(llm.invoke("Hello!").content)
```

> 💡 Good design: keep the model name in config so you can swap families without rewriting your app.

---

## 13. Cheat Sheet

```
┌───────────────────────────────────────────────────────────────┐
│ ARCHITECTURE                                                  │
│   Encoder-only   → understand (BERT)                          │
│   Decoder-only   → generate   (GPT, Llama, Claude, Gemini)    │
│   Encoder-Decoder→ text→text  (T5, BART)                      │
│                                                               │
│ ACCESS                                                        │
│   Closed: GPT, Claude, Gemini, Grok, Command                  │
│   Open  : Llama, Mistral, Qwen, DeepSeek, Gemma, Phi          │
│                                                               │
│ SIZE:    Small (fast/cheap) → Large (capable/costly)          │
│ VARIANT: Base → Instruct → Code / Vision / Reasoning          │
│                                                               │
│ Pick by: task + quality + cost + latency + privacy + license  │
└───────────────────────────────────────────────────────────────┘
```

---

## 14. Quick Revision Q&A

**Q1. What is an LLM family?**
A group of related models from one creator sharing architecture and naming, released in multiple versions and sizes.

**Q2. What are the three Transformer architecture types?**
Encoder-only (BERT), decoder-only (GPT, Llama, Claude), and encoder-decoder (T5, BART).

**Q3. Which architecture do most chat LLMs use?**
Decoder-only.

**Q4. Difference between open-weight and closed models?**
Open-weight models can be downloaded and run or fine-tuned yourself; closed models are accessed only through the provider's API or app.

**Q5. What is Mixture of Experts (MoE)?**
An architecture where only some "expert" sub-networks activate per token, giving large capacity with lower compute per token (used by Mixtral and DeepSeek-style models).

**Q6. Base vs instruct model?**
Base models just continue text; instruct models are further tuned to follow instructions and chat.

**Q7. When would you pick a small model?**
When you need low cost, low latency, or on-device / offline use.

**Q8. Is BERT still useful?**
Yes, for classification, search, and embeddings where you don't need text generation.

---

## 📚 References

- Provider documentation: OpenAI, Anthropic, Google AI, Meta Llama, Mistral, Qwen, DeepSeek
- Hugging Face Model Hub and docs
- *Attention Is All You Need* (Vaswani et al., 2017)
- Mermaid diagrams render automatically on GitHub

---

⭐ *Tip: Learn the architecture types first. New model names change every few months, but the families and ideas stay the same.*