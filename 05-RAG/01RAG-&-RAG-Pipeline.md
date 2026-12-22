# 📚 What is RAG? RAG Pipeline Explained, RAG vs LLMs

---

## 1. TL;DR

- **RAG (Retrieval-Augmented Generation)** lets an LLM answer from an **external knowledge base** instead of only its pre-trained memory, so answers are **factual, up-to-date and domain-specific**.
- Companies build RAG apps because vanilla LLMs don't know **private data**, training or **fine-tuning** is costly and complex, and **context windows** and **per-token costs** make "paste everything into the prompt" impractical.
- The pipeline has two phases: **one-time indexing** (load → split → embed → store) and **per-query** (search → retrieve → generate).

---

## 2. What is RAG? (Core Definition & Mental Model)

**Definition (from the lecture):** RAG is a technique where the LLM uses an **external knowledge base** to give **factual, up-to-date and domain-specific** answers.

| Word | Meaning |
|------|---------|
| **Retrieval** | Find the relevant pieces of information in your own data |
| **Augmented** | Add those pieces to the prompt |
| **Generation** | The LLM writes the answer using them |

### 📖 The "open-book exam" analogy

| | Closed-book exam | **Open-book exam** |
|---|------------------|--------------------|
| Student relies on | Memory only | Memory **+ the book** |
| LLM equivalent | **Parametric knowledge** (what it learned during pre-training) | **RAG**: look up the relevant pages, then answer |
| Fails when | The topic wasn't studied | The book doesn't contain the answer |

```mermaid
flowchart LR
    subgraph A["Vanilla LLM = closed book"]
        Q1["Question"] --> L1["LLM<br/>(memory only)"] --> R1["Answer from training data"]
    end
    subgraph B["RAG = open book"]
        Q2["Question"] --> K["Look up your documents"] --> L2["LLM<br/>(memory + retrieved pages)"] --> R2["Grounded answer"]
    end
```

---

## 3. Why Vanilla LLMs Fall Short

### 3.1 Private / domain-specific data

Example: a **TechSimPlus chatbot** that must answer questions about **courses, fees, workshops, trainers and policies**.

- That information is **private** and company-specific, so a general LLM never saw it in training.
- Without it, the model can only guess or say it doesn't know.

### 3.2 Training and fine-tuning are not practical

| Option | Problem |
|--------|---------|
| **Train a model from scratch** | Out of reach for most companies |
| **Fine-tune an existing model** | **Costly and complex**: needs memory, compute and money |

### 3.3 Context window limits

You *could* paste your documents into the prompt, but the **context window** is limited.

> **Example from the lecture:** a **1,000-page PDF**. Only about **200 pages** fit in the context, so the rest is **truncated**. If the answer is on **page 600**, the model **never sees it** and answers wrongly or not at all.

```mermaid
flowchart LR
    P["1,000-page PDF"] --> C["Context window<br/>fits about 200 pages"]
    C --> M["LLM"]
    P -. "pages beyond the limit are dropped<br/>(page 600 is missing)" .-> X["❌ answer not found"]
```

### 3.4 API token cost

- LLM APIs charge **per token**, quoted **per 1 million tokens**, with **separate prices for input and output tokens**.
- The lecture points to **Groq's pricing** as the reference.
- **Example rate used in the lecture:** **$0.15 per 1M input tokens** and **$0.60 per 1M output tokens**.

```
cost = (input_tokens × $0.15 / 1M) + (output_tokens × $0.60 / 1M)
```

- Sending a **large document in every request** means a large number of **input tokens every time**, so cost grows with every question.
- RAG sends only the **relevant chunks**, so far fewer input tokens per request.

> ⚠️ The exact model and rate table on Groq's pricing page weren't in the material I had. Only the $0.15 / $0.60 example above is taken from the lecture.

---

## 4. Comparison Table: Standard LLM vs Fine-Tuning vs RAG

| | **Standard LLM** | **Fine-Tuning** | **RAG** |
|---|------------------|-----------------|---------|
| **Knowledge source** | Pre-trained (parametric) knowledge only | Pre-trained **plus** extra data baked into the model's weights | Pre-trained **plus** an **external knowledge base** at query time |
| **Data freshness** | Frozen at the training cut-off | Frozen at the last fine-tune; new data means re-tuning | **Update the knowledge base**; no retraining |
| **Cost / compute** | Just API token cost | **High**: memory, compute, money, complexity | Low to moderate: embedding, a vector DB, and only the retrieved chunks sent to the LLM |
| **Context-limit risk** | High if you paste big documents in | Lower, but it can't hold everything | **Low**: only the top relevant chunks go into the prompt |
| **Private data** | ❌ Doesn't know it | ✅ Learns it (at a cost) | ✅ Reads it from your documents |
| **Best use case** | General questions and chat | Changing the model's **style, behaviour or specialised skills** | **Q&A over your own documents**: company bots, policies, course info |

> The lecture's points: vanilla LLMs lack private data; fine-tuning is costly and complex; context windows are limited; RAG avoids these. The other cell wording is the standard way these three approaches are compared.

---

## 5. The RAG Pipeline (Two-Phase Architecture)

```mermaid
flowchart TD
    subgraph P1["📥 PHASE 1: One-Time Ingestion / Indexing"]
        A["Documents / Data<br/>(PDF, text, web)"] --> B["Document Loading"]
        B --> C["Splitting into Chunks<br/>(1,000-page PDF → 1,000 single-page chunks)"]
        C --> D["Vector Embeddings<br/>(numerical representation)"]
        D --> E[("Vector DB")]
    end

    subgraph P2["💬 PHASE 2: Runtime Query & Generation (per user query)"]
        F["User Question"] --> G["Similarity Search<br/>(Cosine Similarity)"]
        E --> G
        G --> H["Retrieved chunks<br/>stored as similar_data / context"]
        H --> I["Context + User Question → LLM"]
        F --> I
        I --> J["✅ Grounded Final Answer"]
    end
```

### Phase 1: One-time ingestion (done once per document set)

| Step | What happens | Why it matters |
|------|--------------|----------------|
| **1. Document / data loading** | Read the PDF, text or other source into your program | Gets your private data into the pipeline |
| **2. Splitting into chunks** | Cut the document into smaller pieces. Example: a **1,000-page PDF → 1,000 single-page chunks** | A whole document won't fit in the context window; small chunks can be retrieved individually |
| **3. Vector embeddings** | Convert each chunk into a **vector** (a list of numbers) that represents its meaning | Computers can compare numbers; similar meanings get similar vectors |
| **4. Store in a vector DB** | Save the vectors (with their chunks) in a **vector database** | Fast similarity search later, without re-processing documents |

> ✅ Phase 1 runs **once**. You only repeat it when your documents change.

### Phase 2: Runtime (every user question)

| Step | What happens | Why it matters |
|------|--------------|----------------|
| **1. User question** | The user asks something | Starting point |
| **2. Similarity search** | Search the vector DB using **cosine similarity** to find the most similar chunks | Finds only the relevant parts, not the whole document |
| **3. Store retrieved chunks** | Keep them in a variable such as **`similar_data`** (the context) | The evidence the LLM will use |
| **4. Pass context + question to the LLM** | Build one prompt containing both | The LLM is "taking the open-book exam" |
| **5. Grounded final answer** | The LLM answers from the retrieved context | Answers are based on **your data**, not guesses |

### Worked example (page 600 scenario)

```
Question: "<something answered only on page 600>"
→ search the vector DB → page-600 chunk is the closest match
→ LLM receives that chunk + the question
→ ✅ correct answer, with no need to fit all 1,000 pages in the context
```

---

## 6. Key Benefits of RAG

- 💰 **Lower cost:** no training or fine-tuning, and fewer input tokens per request because only relevant chunks are sent.
- 🔒 **Custom / private data access:** the LLM can answer from your own documents (courses, fees, policies).
- 🎯 **Better accuracy:** answers are **grounded** in retrieved text, not just in the model's memory.
- 📏 **No context-window overflow:** a 1,000-page PDF is fine, because only the relevant pieces go into the prompt.
- 🔄 **Easy updates:** change the documents and re-index. The model itself stays the same.

---

## 7. Beyond the Video: Crucial Technical Clarifications

> ### ⚠️ Added for technical accuracy
> **Everything in this section goes beyond what the instructor said in the lecture.** It is here so the mental model is complete and correct.

### 7.1 Missing step in the diagram: embed the question too

> **The user's question must also be converted into a vector embedding**, using **the exact same embedding model** used for the documents, **before** similarity search can run.

The vector DB stores numbers, so a text question can't be compared with it directly.

```mermaid
flowchart LR
    Q["User question<br/>(text)"] --> E["Embedding model<br/>(SAME as Phase 1)"] --> V["Query vector"]
    V --> S["Similarity search"]
    DB[("Vector DB")] --> S
    S --> T["Top-k chunks"]
```

Using a **different** embedding model for the question would put it in a different "number space," so the similarity scores would be meaningless.

### 7.2 Terminology: RAG does not train the LLM

> **RAG does not "train" the LLM.** The model's **weights stay frozen**. Retrieved context is **injected into the prompt at inference time**, so the model "learns" nothing permanently. Remove the context and it has forgotten it.

| | Fine-tuning | RAG |
|---|-------------|-----|
| Changes model weights? | ✅ Yes | ❌ No |
| When knowledge is added | Before use (training) | At **inference** (in the prompt) |

### 7.3 Practical note: retrieve top-k chunks

> Real-world pipelines usually retrieve the **top-k most relevant chunks** (for example the top 3 to 5), **not** a single full PDF page. Chunk size and `k` are tuning choices, since chunks that are too big waste tokens and chunks that are too small lose context.

### 7.4 Cosine similarity in one line

> **Cosine similarity** measures how closely two vectors **point in the same direction**. A higher score means the texts are more similar in **meaning**.

### 7.5 RAG reduces hallucination but doesn't eliminate it

> If retrieval returns the wrong chunks, or the answer isn't in the documents, the LLM can still answer badly. A good prompt tells it to say **"I don't know"** when the context lacks the answer.

---

## 8. Series Roadmap (Next Videos Previewed)

```mermaid
flowchart LR
    A["Document Loading"] --> B["Splitting / Chunking methods"] --> C["Vector Embeddings & Vector DBs"] --> D["End-to-End RAG System"]
```

| # | Upcoming topic | Maps to pipeline step |
|---|----------------|-----------------------|
| 1 | **Document Loading** | Phase 1, step 1 |
| 2 | **Splitting / Chunking methods** | Phase 1, step 2 |
| 3 | **Vector Embeddings & Vector DBs** | Phase 1, steps 3 and 4 |
| 4 | **End-to-End RAG System** | Phase 1 and Phase 2 together |

---

### 📝 One-paragraph flashcard summary

**RAG (Retrieval-Augmented Generation)** gives an LLM an "open book": instead of relying only on pre-trained knowledge, it retrieves relevant chunks from an **external knowledge base** and uses them to answer, which makes responses factual, current and domain-specific. It beats vanilla LLMs for private data (like the TechSimPlus course, fee and policy info) because training is out of reach, **fine-tuning** is costly and complex, **context windows** truncate big documents (e.g. a 1,000-page PDF), and **API token costs** add up (the lecture's example: **$0.15 input / $0.60 output per 1M tokens**). The pipeline has two phases: **Phase 1 (one-time)** loads documents, splits them into chunks, creates **vector embeddings** and stores them in a **vector DB**; **Phase 2 (per query)** runs a **cosine-similarity search**, passes the retrieved context plus the question to the LLM, and returns a grounded answer. Remember: the question is embedded with the same model too, retrieval typically returns the **top-k** chunks, and RAG never changes the model's weights.