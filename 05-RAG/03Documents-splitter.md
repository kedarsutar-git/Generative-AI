# Text Splitting for RAG Systems

## TL;DR

- **Text splitting (chunking)** cuts loaded documents into small pieces so each piece fits the embedding and LLM limits, and so retrieval can return **only the relevant parts**.
- **`RecursiveCharacterTextSplitter`** splits along **natural boundaries** (paragraphs, then lines, then words, then characters) instead of blind cuts, so chunks stay readable.
- **`chunk_size`** = maximum characters per chunk. **`chunk_overlap`** = characters repeated at the start of the next chunk, a "bridge" that preserves context across boundaries.
- Use **`split_text()`** for a plain `str` (returns `list[str]`, no metadata) and **`split_documents()`** for loader output (returns `list[Document]`, metadata kept).

---

## Master End-to-End Workflow

```mermaid
flowchart TD
    subgraph SETUP["1. Setup"]
        S1["requirements.txt<br/>langchain-text-splitters"] --> S2["pip install -r requirements.txt"]
        S2 --> S3["from dotenv import load_dotenv<br/>load_dotenv()"]
    end

    subgraph SRC["2. Data sources"]
        D1["Raw Python str<br/>speech.txt snippet"]
        D2["../data/speech.txt"]
        D3["../data/medical_report.pdf<br/>9 pages"]
    end

    subgraph ING["3. Ingestion"]
        I1["TextLoader"]
        I2["PyPDFLoader"]
        I3[".load()"]
        I4["list[Document]"]
        I1 --> I3
        I2 --> I3
        I3 --> I4
    end

    subgraph CFG["4. Splitter config"]
        C1["RecursiveCharacterTextSplitter<br/>chunk_size, chunk_overlap"]
    end

    subgraph EXE["5. Execution branch"]
        E1["splitter.split_text()"] --> E2["list[str]<br/>no metadata"]
        E3["splitter.split_documents()"] --> E4["list[Document]<br/>metadata preserved"]
    end

    subgraph EVAL["6. Evaluation and tuning"]
        V1["Check len(chunks)"] --> V2["Adjust chunk_size and chunk_overlap<br/>based on use case and LLM context window"]
    end

    subgraph NEXT["7. Next pipeline step"]
        N1["Lecture 22: Vector Embeddings and Vector DB"]
    end

    S3 --> D1
    S3 --> D2
    S3 --> D3
    D2 --> I1
    D3 --> I2
    C1 --> E1
    C1 --> E3
    D1 -->|"str"| E1
    I4 -->|"Documents"| E3
    E2 --> V1
    E4 --> V1
    V2 -.->|"re-tune"| C1
    V2 --> N1
```

> *Takeaway:* every path ends in a list of chunks that you **count, tune, and then forward to embeddings**. The only fork is **plain string vs Document**.

---

## 1. Position in the RAG Pipeline

**Phase 1: Document Loaders** (previous lecture) turn files and websites into `Document` objects: Text, PDF, CSV, Web, Wikipedia.
**Phase 2: Text Splitting (this lecture)** breaks long Documents into chunks **before** they are embedded and stored for retrieval.

```mermaid
flowchart LR
    A["Data Sources"] --> B["Phase 1: Document Loaders<br/>Text, PDF, CSV, Web, Wikipedia"]
    B --> C["Phase 2: Text Splitting<br/>THIS LECTURE"]
    C --> D["Phase 3: Vector Embeddings"]
    D --> E[("Vector DB")]
    E --> F["Retriever + LLM"]

    style C fill:#ffe08a,stroke:#d97706,stroke-width:4px,color:#000
```

> *Takeaway:* splitting sits **between loading and embedding**, so the quality of your chunks decides the quality of everything downstream.

**Why split at all?**

| Reason | Explanation |
|--------|-------------|
| **Context limits** | A whole 1,000-page document won't fit an LLM's input |
| **Precise retrieval** | Small chunks let the retriever return only the relevant part |
| **Lower cost** | Fewer tokens sent per question |
| **Embedding quality** | One focused idea per chunk gives a cleaner vector than a whole book |

---

## 2. Natural Text Hierarchy & Recursive Splitting

Text is naturally organised in **levels**: a document has **paragraphs**, paragraphs have **sentences or lines**, sentences have **words**, words have **characters**.

- **Blind hard cuts** (every N characters) slice through words and sentences: `"...the future of our na"` | `"tion, our youth..."`.
- **Recursive splitting** tries the **largest natural boundary first**. It only drops to a smaller unit when a piece is still too big, so chunks keep their meaning and flow.

```mermaid
flowchart TD
    A["Full Document"] -->|"try first"| B["Paragraphs<br/>split on blank lines"]
    B -->|"if still too big"| C["Sentences / Lines<br/>split on newlines"]
    C -->|"if still too big"| D["Words<br/>split on spaces"]
    D -->|"last resort"| E["Characters<br/>split anywhere"]
```

> *Takeaway:* the splitter **starts at the biggest boundary and only zooms in when a piece won't fit**.

---

## 3. `RecursiveCharacterTextSplitter` Fundamentals

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=50,       # max characters per chunk
    chunk_overlap=20,    # characters repeated into the next chunk (can be 0)
)
```

| Parameter | Meaning |
|-----------|---------|
| **`chunk_size`** | **Maximum number of characters** in one chunk |
| **`chunk_overlap`** | Tail characters of one chunk that are **repeated at the start of the next** to maintain context continuity. Can be **`0`** if you don't want overlap |

### Part A: Sliding-window overlap (`chunk_size=50`, `chunk_overlap=20`)

Snippet from `speech.txt`:

> "Today I want to speak from the heart about three pillars that define the future of our nation, our youth, education systems, and farmers."

```text
TEXT   : Today I want to speak from the heart about three pillars that define the future of our nation, our youth, education systems, and farmers.

Chunk 1: Today I want to speak from the heart about three
Chunk 2:                                heart about three pillars that define the future
                                        ^^^^^^^^^^^^^^^^^  overlap with Chunk 1 (17 chars)
Chunk 3:                                                               define the future of our nation, our youth,
                                                                       ^^^^^^^^^^^^^^^^^  overlap with Chunk 2 (17 chars)
Chunk 4:                                                                                        nation, our youth, education systems, and
                                                                                                ^^^^^^^^^^^^^^^^^^  overlap with Chunk 3 (18 chars)
Chunk 5:                                                                                                                     systems, and farmers.
                                                                                                                             ^^^^^^^^^^^^  overlap with Chunk 4 (12 chars)
```

Repeated overlap phrases (the "bridge" between neighbouring chunks):

| Between | Repeated text | Length |
|---------|---------------|--------|
| Chunk 1 to 2 | `heart about three` | 17 chars |
| Chunk 2 to 3 | `define the future` | 17 chars |
| Chunk 3 to 4 | `nation, our youth,` | 18 chars |
| Chunk 4 to 5 | `systems, and` | 12 chars |

> ⚠️ **Chunk count note:** the lecture reports **4 chunks** for its `speech.txt` snippet. Running this exact one-sentence snippet with `chunk_size=50, chunk_overlap=20` gives **5 chunks** (shown above). The lecture file's text probably differs slightly from the sentence here. **Use your notebook's own output** as the source of truth. The overlap behaviour is the same either way.

> *Takeaway:* the end of each chunk reappears at the start of the next, so **no phrase is stranded at a boundary**.

### Part B: Overlap contrast

Same text with `chunk_overlap=0` splits as:

```text
Chunk 1: "Today I want to speak from the heart about three"
Chunk 2: "pillars that define the future of our nation, our"
Chunk 3: "youth, education systems, and farmers."
```

Notice `"our"` ends Chunk 2 while `"youth,"` starts Chunk 3: the phrase **"our youth"** is cut in half.

```mermaid
flowchart LR
    subgraph ZERO["chunk_overlap = 0"]
        Z1["Chunk 2 ends: '...nation, our'"] --- Z2["Chunk 3 starts: 'youth, education...'"]
        Z1 -.-> ZX["Context broken at boundary"]
    end
    subgraph TWENTY["chunk_overlap = 20"]
        T1["Chunk 3 ends: '...nation, our youth,'"] --- T2["Chunk 4 starts: 'nation, our youth, education...'"]
        T1 -.-> TX["Shared bridge preserves meaning across chunks"]
    end
```

> *Takeaway:* with **0 overlap** an idea can be **split across two chunks**; with overlap, **at least one chunk contains the full phrase**.

---

## 4. Demo 1: Plain Text Splitting (`split_text`)

```python
from dotenv import load_dotenv
load_dotenv()

from langchain_text_splitters import RecursiveCharacterTextSplitter

text = (
    "Today I want to speak from the heart about three pillars that define "
    "the future of our nation, our youth, education systems, and farmers."
)

splitter = RecursiveCharacterTextSplitter(chunk_size=50, chunk_overlap=20)
chunks = splitter.split_text(text)

print(type(chunks), len(chunks))
for i, chunk in enumerate(chunks, start=1):
    print(i, repr(chunk))
```

**Output** (this exact snippet, run locally)

```text
<class 'list'> 5
1 'Today I want to speak from the heart about three'
2 'heart about three pillars that define the future'
3 'define the future of our nation, our youth,'
4 'nation, our youth, education systems, and'
5 'systems, and farmers.'
```

> The lecture's notebook shows **4 chunks** (see the chunk count note in section 3).

- Config: `chunk_size=50`, `chunk_overlap=20`; returns **`list[str]`**.
- **Why overlap helps queries:** a search for **"speak from the heart"** matches the chunk containing it (Chunk 1). Because Chunk 2 starts with the overlapping words `heart about three`, a phrase that straddles a boundary still appears whole in at least one chunk.

```mermaid
flowchart LR
    A["Single Python str"] --> B["splitter.split_text(text)"]
    B --> C["list[str]"]
    C --> D["Chunk 1: str"]
    C --> E["Chunk 2: str"]
    C --> F["Chunk 3: str"]
    C --> G["Chunk N: str"]
    C -.- H["No metadata attached"]
```

> *Takeaway:* `split_text()` gives you **bare strings**, with **no source or page information**.

---

## 5. Demo 2: Document Splitting (`split_documents`)

```python
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

# Track A: text file
speech_docs = TextLoader("../data/speech.txt").load()
speech_chunks = splitter.split_documents(speech_docs)

# Track B: PDF (9 pages)
pdf_docs = PyPDFLoader("../data/medical_report.pdf").load()
pdf_chunks = splitter.split_documents(pdf_docs)

print(len(speech_docs), "->", len(speech_chunks))   # lecture: 1 -> 2
print(len(pdf_docs), "->", len(pdf_chunks))         # lecture: 9 -> 26
print(pdf_chunks[0].metadata)                       # source / page kept
```

- `split_documents()` returns a **list of LangChain `Document` objects**; **`metadata` stays attached** next to each chunk's `page_content`.
- A big page becomes several chunks, and each chunk **inherits its parent page's metadata**, so you can later cite the source file and page.

```mermaid
flowchart TD
    subgraph TA["Track A: text file"]
        A1["../data/speech.txt"] --> A2["TextLoader.load()"]
        A2 --> A3["1 Document"]
        A4["2 Document chunks<br/>page_content + metadata"]
    end

    subgraph TB["Track B: PDF"]
        B1["../data/medical_report.pdf<br/>9 pages"] --> B2["PyPDFLoader.load()"]
        B2 --> B3["9 Documents<br/>one per page"]
        B4["26 Document chunks<br/>page_content + metadata with source and page"]
    end

    SP["RecursiveCharacterTextSplitter<br/>chunk_size=1000, chunk_overlap=200<br/>split_documents()"]

    A3 --> SP
    B3 --> SP
    SP --> A4
    SP --> B4
```

> *Takeaway:* both file types end up as **Document chunks that remember where they came from**.

### `split_text()` vs `split_documents()`

| | `split_text()` | `split_documents()` |
|---|----------------|---------------------|
| **Input type** | A single `str` | A `list[Document]` (loader output) |
| **Return type** | `list[str]` | `list[Document]` |
| **Metadata preserved** | ❌ No | ✅ Yes (copied to every chunk) |
| **When to use** | Quick tests, text from your own code, no need for sources | **RAG pipelines** that use loaders and want citations or filtering |

```mermaid
flowchart TD
    Q{"What do you have?"}
    Q -->|"A plain string"| A["split_text()"]
    Q -->|"Documents from a loader"| B["split_documents()"]
    A --> A1["list of str"]
    B --> B1["list of Document with metadata"]
```

> *Takeaway:* **loader output means `split_documents()`**, and a raw string means `split_text()`.

---

## 6. Parameter Tuning & Chunk Size Experiments

```python
splitter_1000 = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
splitter_500  = RecursiveCharacterTextSplitter(chunk_size=500,  chunk_overlap=100)

chunks_1000 = splitter_1000.split_documents(pdf_docs)
chunks_500  = splitter_500.split_documents(pdf_docs)

print("pages:", len(pdf_docs))              # 9
print("1000/200:", len(chunks_1000))        # lecture: 26
print("500/100 :", len(chunks_500))         # lecture: 48
```

### Experiment results

| Source | Pages / Docs | `chunk_size=1000`, `overlap=200` | `chunk_size=500`, `overlap=100` |
|--------|--------------|----------------------------------|----------------------------------|
| `speech.txt` | 1 document | **2 chunks** | Not reported in the lecture |
| `medical_report.pdf` | 9 pages | **26 chunks** | **48 chunks** |

Halving `chunk_size` (and overlap) **nearly doubled** the chunk count (26 to 48).

```text
Proportional comparison (1 block = 1 unit)

9 pages              █████████                                          9
26 chunks (1000/200) ██████████████████████████                         26
48 chunks (500/100)  ████████████████████████████████████████████████  48
```

```mermaid
flowchart LR
    S["Smaller chunks<br/>more chunks, sharper retrieval,<br/>risk of lost broad context"] <--> L["Larger chunks<br/>fewer chunks, richer context,<br/>risk of noisy matches and context window bloat"]
```

> *Takeaway:* there is **no universal best size**. Pick based on your **goal** (precise lookups vs broad summaries) and the **LLM's input limit**.

| If your app needs... | Lean toward |
|----------------------|-------------|
| Pinpoint facts (FAQ-style answers) | **Smaller** chunks |
| Explanations that need surrounding context | **Larger** chunks |
| To fit many retrieved chunks into a small context window | Smaller chunks, lower `k` |

---

## 7. How Query Retrieval Uses Overlapping Chunks (Preview)

When a user asks **"speak from the heart"**, the app does **not** send the whole file to the LLM. It finds the **1 or 2 most relevant chunks** and sends only those, which is why overlap matters: the phrase and its surrounding words stay together.

```mermaid
sequenceDiagram
    participant U as User
    participant R as Retriever
    participant C as Chunks
    participant L as LLM

    U->>R: Query - speak from the heart
    R->>C: Look for the best matching chunks
    C-->>R: Chunk 1 matches (Chunk 2 shares the overlap words)
    R->>L: Send ONLY the matched chunks plus the question
    L-->>U: Grounded answer from those chunks
    Note over R,C: Real vector similarity search comes in Lecture 22
```

> *Takeaway:* the LLM sees **a few relevant chunks, not the whole document**. How the retriever "finds" them (embeddings + vector DB) is Lecture 22.

---

## 8. Bonus Context: Internal Recursive Separator Decision Flow

> ### 🧩 Bonus Context (beyond the lecture)
> These details weren't covered in the video but are important in practice.

1. **Default separator priority list:** `["\n\n", "\n", " ", ""]` (paragraph break, line break, space, then single characters).
2. **`chunk_size` counts characters, not LLM tokens.** By default it uses `len(text)`. When budgeting an LLM's context window (measured in tokens), remember roughly 4 characters is about 1 token in English, so check real token counts for exact limits.
3. **`chunk_overlap` must be smaller than `chunk_size`.** Otherwise LangChain raises:
   `ValueError: Got a larger chunk overlap (60) than chunk size (50), should be smaller.`

```mermaid
flowchart TD
    A["Receive text piece"] --> B["Try separator: paragraph break"]
    B --> C{"len(piece) <= chunk_size ?"}
    C -->|"Yes"| K["Keep as chunk"]
    C -->|"No"| D["Fall back: newline"]
    D --> E{"len(piece) <= chunk_size ?"}
    E -->|"Yes"| K
    E -->|"No"| F["Fall back: space"]
    F --> G{"len(piece) <= chunk_size ?"}
    G -->|"Yes"| K
    G -->|"No"| H["Fall back: empty string<br/>split by characters"]
    H --> K
    K --> M["Merge small pieces<br/>adding chunk_overlap"]
    M --> O["Output final chunks"]
```

> *Takeaway:* the splitter **keeps whatever fits, and only splits further (newline, then space, then character) what doesn't**, then merges pieces back up to `chunk_size` with the overlap.

---

## Quick Revision Cheat Sheet

| Concept | One-liner |
|---------|-----------|
| **Why split** | Fit limits, retrieve only relevant parts, cut cost |
| **`RecursiveCharacterTextSplitter`** | Splits on paragraphs, then lines, then words, then characters |
| **Import** | `from langchain_text_splitters import RecursiveCharacterTextSplitter` |
| **Install** | `langchain-text-splitters` in `requirements.txt` |
| **`chunk_size`** | Max characters per chunk |
| **`chunk_overlap`** | Characters repeated into the next chunk (can be 0, must be smaller than `chunk_size`) |
| **`split_text(str)`** | `list[str]`, no metadata |
| **`split_documents(docs)`** | `list[Document]`, metadata kept |
| **Lecture numbers** | `speech.txt` 1000/200 gives 2 chunks. `medical_report.pdf` (9 pages) gives 26 chunks at 1000/200 and 48 at 500/100 |
| **Tuning** | Smaller chunks give sharper retrieval, larger chunks give richer context |
| **Next step** | Lecture 22: embeddings and vector DB |