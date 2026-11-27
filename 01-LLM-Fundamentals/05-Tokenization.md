# Tokenization, Encoding, and Decoding

## What is tokenization?

**Tokenization** is the process of splitting text into smaller units called **tokens** so that a language model can process it. An LLM cannot directly read raw text; it works with numerical token IDs.

For example, the text:

```text
Learning LLMs is fun!
```

may be split into tokens similar to:

```text
["Learning", " L", "LM", "s", " is", " fun", "!"]
```

The exact split depends on the tokenizer. Different models can split the same sentence differently.

## What is a token?

A **token** is a small piece of text processed by an LLM. A token can be:

- A whole word, such as `hello`
- Part of a word, such as `token` and `ization`
- A punctuation mark, such as `!` or `,`
- A number or symbol
- A space combined with a word, such as ` hello`

Tokens are not always the same as words. Long or uncommon words may be divided into several tokens, while common short words may use only one token.

As a rough English-language estimate, one token is about 3 to 4 characters, or approximately three-fourths of a word. This varies significantly for code, numbers, and languages other than English.

## Tokenization workflow diagram

```mermaid
flowchart LR
    A[Raw text: Learning LLMs is fun] --> B[Tokenizer]
    B --> C[Tokens: Learning, L, LM, s, is, fun]
    C --> D[Encoder]
    D --> E[Token IDs: numerical values]
    E --> F[LLM processes IDs as embeddings]
    F --> G[Generated token IDs]
    G --> H[Decoder]
    H --> I[Readable generated text]
```

## Encoding

**Encoding** converts text into the numerical representation that an LLM can use.

The encoding process has two important steps:

1. **Tokenize:** Split the text into tokens.
2. **Map to token IDs:** Look up each token in the tokenizer's vocabulary and replace it with its unique integer ID.

```text
Text:       "AI is useful"
Tokens:     ["AI", " is", " useful"]
Token IDs:  [1234, 318, 8756]
```

The IDs above are only examples. Each tokenizer has its own vocabulary and ID mapping.

After encoding, the model converts token IDs into **embeddings**. An embedding is a vector of numbers that represents a token in a form the neural network can learn from.

```text
Token ID -> embedding lookup -> numerical vector -> Transformer layers
```

## Decoding

**Decoding** converts token IDs back into readable text.

When an LLM generates a response, it predicts one token ID at a time. The tokenizer then uses its vocabulary to map those IDs back to tokens and joins them into text.

```text
Generated token IDs:  [1234, 318, 8756]
Tokens:               ["AI", " is", " useful"]
Decoded text:         "AI is useful"
```

### Encoding and decoding diagram

```mermaid
flowchart TB
    A[Text input] --> B[Split text into tokens]
    B --> C[Look up tokens in vocabulary]
    C --> D[Token IDs]
    D --> E[Embedding layer]
    E --> F[LLM / Transformer]
    F --> G[Predicted token IDs]
    G --> H[Look up IDs in vocabulary]
    H --> I[Join tokens into text]
    I --> J[Text output]
```

## Common tokenization methods

| Method | How it splits text | Advantage | Limitation |
| --- | --- | --- | --- |
| **Word-based** | One token per word | Easy to understand | Cannot handle unknown words well; vocabulary becomes very large |
| **Character-based** | One token per character | Can represent any word | Produces very long sequences |
| **Subword-based** | Frequent word pieces | Balances vocabulary size and flexibility | Token splits can be less intuitive |

Most modern LLMs use **subword tokenization**. It can represent common words efficiently while also handling rare words by splitting them into smaller pieces.

Common subword algorithms include:

- **Byte Pair Encoding (BPE):** Repeatedly merges frequently occurring symbol pairs.
- **WordPiece:** Builds subwords that improve the likelihood of the training data.
- **SentencePiece:** Learns tokens directly from raw text and can work without language-specific word splitting.

## Vocabulary

A tokenizer has a **vocabulary**, which is a fixed list of recognized tokens and their corresponding token IDs.

```text
Vocabulary example
"AI"     -> 1234
" is"    -> 318
" useful"-> 8756
```

The vocabulary also includes special tokens. These may mark the beginning or end of text, separate messages, represent padding, or signal unknown content. The exact special tokens differ by model.

## Why tokens matter

- **Context window:** LLM input and output limits are measured in tokens.
- **Cost:** Many AI APIs charge by input and output token count.
- **Speed:** Processing more tokens usually takes longer.
- **Output length:** A model's generated response length is often controlled with a maximum-token setting.
- **Prompt design:** Clear, concise prompts use fewer tokens and leave more room for useful context and output.

## Important note

Use the tokenizer designed for a specific model whenever you need an accurate token count. Token counts from a different tokenizer may not match because vocabulary and splitting rules vary.

## Key takeaways

- Tokenization splits text into model-readable pieces called tokens.
- Encoding converts tokens into numerical token IDs.
- The embedding layer converts token IDs into vectors for the neural network.
- Decoding converts generated token IDs back into text.
- Modern LLMs commonly use subword tokenization methods such as BPE, WordPiece, or SentencePiece.



# 🧮 Token Limitation & Max Tokens in LLMs

> Notes on how tokens, context windows, and `max_tokens` work, why limits exist, and how to work within them.

---

## 📑 Table of Contents

1. [What is a Token?](#1-what-is-a-token)
2. [How Text Becomes Tokens](#2-how-text-becomes-tokens)
3. [Context Window (Token Limit)](#3-context-window-token-limit)
4. [`max_tokens` Parameter](#4-max_tokens-parameter)
5. [Context Window vs `max_tokens`](#5-context-window-vs-max_tokens)
6. [What Happens When the Limit is Hit?](#6-what-happens-when-the-limit-is-hit)
7. [Why Do Token Limits Exist?](#7-why-do-token-limits-exist)
8. [Counting Tokens in Code](#8-counting-tokens-in-code)
9. [Strategies to Handle Token Limits](#9-strategies-to-handle-token-limits)
10. [Token Limits and Cost](#10-token-limits-and-cost)
11. [Common Mistakes](#11-common-mistakes)
12. [Cheat Sheet](#12-cheat-sheet)
13. [Quick Revision Q&A](#13-quick-revision-qa)

---

## 1. What is a Token?

A **token** is the basic unit of text an LLM reads and writes. It is **not** exactly a word. It can be a whole word, part of a word, a punctuation mark, or even a space.

| Text | Approx. tokens |
|---|---|
| `Hello` | 1 |
| `unbelievable` | 2–3 (`un` + `believ` + `able`) |
| `ChatGPT is great!` | ~5 |
| 1 English word | ~1.3 tokens (average) |
| 1 token | ~4 characters / ~¾ of a word |
| 100 tokens | ~75 words |

> ⚠️ Exact counts depend on the **tokenizer** of each model. Code, non-English text, and emojis usually use **more** tokens per character.

---

## 2. How Text Becomes Tokens

```mermaid
flowchart LR
    A["📝 Raw Text<br/>'I love AI'"] --> B["✂️ Tokenizer<br/>(BPE / SentencePiece)"]
    B --> C["🔤 Tokens<br/>['I', ' love', ' AI']"]
    C --> D["🔢 Token IDs<br/>[40, 3021, 15592]"]
    D --> E["🧠 LLM"]
    E --> F["🔢 Output Token IDs"]
    F --> G["🔤 Decode"]
    G --> H["📝 Response Text"]
```

**Key idea:** the model never sees raw text, only **numbers (token IDs)**. Everything it can "remember" in one request is measured in tokens.

---

## 3. Context Window (Token Limit)

The **context window** is the maximum number of tokens a model can handle **in one request**. It covers **everything**:

- System prompt
- Conversation history
- Your current prompt / uploaded documents
- Tool definitions & tool results
- The model's own generated output

```
┌──────────────────────────────────────────────────────────────┐
│                    CONTEXT WINDOW (e.g. 128K)                │
├──────────────┬──────────────┬──────────────┬─────────────────┤
│ System       │ Chat History │ User Prompt  │  Model Output   │
│ Prompt       │ (past turns) │ + Documents  │  (generated)    │
├──────────────┴──────────────┴──────────────┴─────────────────┤
│  ◄────────── INPUT TOKENS ──────────►│◄─ OUTPUT TOKENS ─►     │
│                                                              │
│  INPUT TOKENS + OUTPUT TOKENS  ≤  CONTEXT WINDOW             │
└──────────────────────────────────────────────────────────────┘
```

**Rule:**

```
input_tokens + output_tokens ≤ context_window
```

If your input already uses most of the window, there is little room left for the answer.

---

## 4. `max_tokens` Parameter

`max_tokens` is a setting **you** choose in the API call. It caps the **maximum number of tokens the model may generate in its reply** (output only).

```python
response = client.messages.create(
    model="your-model-name",
    max_tokens=500,          # 👈 model may write at most 500 tokens
    messages=[{"role": "user", "content": "Explain tokens simply."}],
)
```

- It does **not** force the model to use all 500 tokens. It is only an upper limit.
- The model can stop earlier if it finishes naturally.
- If the answer needs more than `max_tokens`, it gets **cut off mid-sentence**.

```mermaid
flowchart TD
    A["Model starts generating reply"] --> B{"Finished naturally<br/>before max_tokens?"}
    B -- Yes --> C["✅ Complete answer<br/>stop reason: end_turn / stop"]
    B -- No --> D{"Reached max_tokens?"}
    D -- Yes --> E["✂️ Reply cut off<br/>stop reason: max_tokens / length"]
    D -- No --> A
```

---

## 5. Context Window vs `max_tokens`

| | Context Window | `max_tokens` |
|---|---|---|
| **Set by** | Model (fixed limit) | You (per request) |
| **Covers** | Input + Output together | Output only |
| **Can you change it?** | No (choose a different model) | Yes |
| **Purpose** | Hard memory limit of the model | Control reply length and cost |

### Visual comparison

```
Context Window (fixed by model)
┌────────────────────────────────────────────────────┐
│  Input (prompt + history)          │  Output space │
│  e.g. 6,000 tokens                 │  remaining    │
└────────────────────────────────────┴───────────────┘
                                      │◄─ max_tokens ─►│
                                      (your cap on this part)
```

**Example:** context window = 8,000, input = 6,000 → at most **2,000** tokens remain for output. Even if you set `max_tokens=4000`, the request will fail or be truncated.

---

## 6. What Happens When the Limit is Hit?

```mermaid
flowchart TD
    A["Send request"] --> B{"input tokens ><br/>context window?"}
    B -- Yes --> C["❌ Error: prompt too long<br/>(request rejected)"]
    B -- No --> D{"input + max_tokens ><br/>context window?"}
    D -- Yes --> E["⚠️ Error or output capped<br/>(depends on provider)"]
    D -- No --> F["Model generates reply"]
    F --> G{"Reply fits in<br/>max_tokens?"}
    G -- Yes --> H["✅ Full answer"]
    G -- No --> I["✂️ Truncated answer"]
```

In long **chat applications**, the older messages are often dropped or summarized so the conversation keeps fitting inside the window. That is why a model can seem to "forget" early parts of a very long chat.

---

## 7. Why Do Token Limits Exist?

1. **Memory (VRAM):** the attention mechanism stores a KV-cache that grows with every token.
2. **Compute cost:** standard self-attention scales roughly **O(n²)** with sequence length.
3. **Training length:** models are trained on sequences up to a certain length and get worse beyond it.
4. **Latency and cost:** more tokens means slower responses and higher price.

```
Tokens (n)      Attention cost ~ n²
   1,000        1,000,000
   10,000       100,000,000      (10x tokens → 100x cost)
   100,000      10,000,000,000
```

---

## 8. Counting Tokens in Code

### Using `tiktoken` (OpenAI-style tokenizers)

```python
import tiktoken

enc = tiktoken.get_encoding("cl100k_base")

text = "Token limits control how much an LLM can read and write."
tokens = enc.encode(text)

print(tokens)          # list of token IDs
print(len(tokens))     # number of tokens
print(enc.decode(tokens))
```

### Using an API's usage field

Most APIs return usage info in every response:

```python
response = client.messages.create(
    model="your-model-name",
    max_tokens=300,
    messages=[{"role": "user", "content": "Hi!"}],
)

print(response.usage.input_tokens)
print(response.usage.output_tokens)
print(response.stop_reason)   # "end_turn" or "max_tokens"
```

### Checking for truncation

```python
if response.stop_reason == "max_tokens":
    print("⚠️ Reply was cut off. Increase max_tokens or ask for a shorter answer.")
```

> 💡 Always use the tokenizer that matches your model. Counts from a different tokenizer are only estimates.

---

## 9. Strategies to Handle Token Limits

```mermaid
mindmap
  root((Token Limit<br/>Strategies))
    Reduce input
      Shorter prompts
      Remove duplicate text
      Prompt compression
    Chunking
      Split documents
      Process piece by piece
      Map-Reduce
    Memory
      Sliding window
      Summarize old chats
      Keep only key facts
    Retrieval
      RAG
      Vector DB
      Send only relevant chunks
    Efficiency
      Prompt caching
      Smaller output format
      Set sensible max_tokens
```

### 9.1 Chunking (split a long document)

```mermaid
flowchart LR
    D["📄 Long Document<br/>(500K tokens)"] --> S["✂️ Splitter"]
    S --> C1["Chunk 1"]
    S --> C2["Chunk 2"]
    S --> C3["Chunk 3"]
    C1 --> L1["LLM"]
    C2 --> L2["LLM"]
    C3 --> L3["LLM"]
    L1 --> M["🧩 Combine summaries"]
    L2 --> M
    L3 --> M
    M --> F["✅ Final Answer"]
```

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,      # size of each chunk
    chunk_overlap=100,    # overlap keeps context between chunks
)
chunks = splitter.split_text(long_text)
```

### 9.2 Sliding window memory (chat history)

```
Full history:   [M1][M2][M3][M4][M5][M6][M7][M8]
                 ✂️  ✂️                    ← oldest dropped
Sent to model:           [M3][M4][M5][M6][M7][M8]
```

```python
MAX_MESSAGES = 6
history = history[-MAX_MESSAGES:]   # keep only latest messages
```

### 9.3 Summarize old conversation

```mermaid
flowchart LR
    A["Old messages<br/>(many tokens)"] --> B["Summarizer LLM"]
    B --> C["Short summary<br/>(few tokens)"]
    C --> D["Summary + Recent messages"]
    D --> E["LLM call"]
```

### 9.4 RAG: send only what is relevant

```mermaid
flowchart LR
    Q["❓ User Question"] --> E["Embed question"]
    E --> V[("Vector Database")]
    V --> R["Top-k relevant chunks"]
    R --> P["Prompt = Question + Chunks"]
    P --> L["🧠 LLM"]
    L --> A["✅ Answer"]
```

Instead of pasting a whole book, retrieve just the few chunks that matter. This is the most common production fix.

### 9.5 Other tips

- Ask for **concise output** ("answer in 3 bullet points").
- Use **structured output** (JSON) with only needed fields.
- Use **prompt caching** for repeated long system prompts.
- Pick a model with a **larger context window** only if you really need it, since cost grows with usage.

---

## 10. Token Limits and Cost

Most APIs bill **per token**, with input and output priced separately.

```
Total cost = (input_tokens × input_price) + (output_tokens × output_price)
```

```mermaid
flowchart LR
    A["Long prompt"] --> B["More input tokens"] --> D["💰 Higher cost"]
    C["High max_tokens + long reply"] --> E["More output tokens"] --> D
```

Output tokens are usually **more expensive** than input tokens, so controlling reply length saves money.

---

## 11. Common Mistakes

| ❌ Mistake | ✅ Fix |
|---|---|
| Thinking `max_tokens` = context window | `max_tokens` only limits the **output** |
| Setting `max_tokens` too low | Check `stop_reason`; raise it if truncated |
| Setting `max_tokens` huge for short answers | Set a realistic cap to save cost/latency |
| Counting words instead of tokens | Use the model's tokenizer |
| Sending the entire chat every time | Use sliding window / summarization |
| Pasting huge documents directly | Use chunking or RAG |
| Forgetting system prompt + tool definitions count too | Include them in your budget |

---

## 12. Cheat Sheet

```
┌───────────────────────────────────────────────────────────┐
│ TOKEN  = small piece of text (~4 chars, ~¾ word)          │
│ CONTEXT WINDOW = max tokens per request (input + output)  │
│ max_tokens = max tokens the model may GENERATE            │
│                                                           │
│ input + output ≤ context window                           │
│                                                           │
│ Cut off reply?  → stop_reason = "max_tokens"/"length"     │
│ Prompt too big? → chunk, summarize, RAG, or sliding window│
│ Reduce cost?    → shorter prompts + sensible max_tokens   │
└───────────────────────────────────────────────────────────┘
```

---

## 13. Quick Revision Q&A

**Q1. Is a token the same as a word?**
No. A token can be a word, part of a word, or punctuation. About 1 word ≈ 1.3 tokens in English.

**Q2. What is the context window?**
The maximum total tokens (input + output) a model can process in a single request.

**Q3. What does `max_tokens` control?**
Only the maximum length of the model's **generated reply**.

**Q4. Can `max_tokens` exceed the context window?**
No. Input tokens + `max_tokens` must fit inside the context window.

**Q5. Why does my answer stop mid-sentence?**
It likely hit `max_tokens`. Check the stop reason and increase the limit.

**Q6. Why does the model forget early parts of a long chat?**
Older messages fall outside the context window (or were trimmed by the app).

**Q7. How do I work with documents larger than the context window?**
Chunk them, summarize in stages (map-reduce), or use RAG.

**Q8. Why are limits needed?**
Attention is memory and compute heavy (~O(n²)), and models are trained on bounded sequence lengths.

---

## 📚 References

- Your model provider's docs on **context windows** and **max tokens**
- `tiktoken` library for token counting
- LangChain text splitters documentation
- Mermaid diagrams render automatically on GitHub

---

⭐ *Tip: When in doubt, count your tokens first, then design your prompt.*