# 📚 Data Loading in RAG Pipeline | LangChain Document Loaders

> **Source:** Lecture #20 — *Data Loading in RAG Pipeline | Build RAG Application using LangChain* (TechSimPlus Learnings)

---

## 1. Lecture Overview & Where This Fits in RAG

**Document Loading** is **Step 1 of Phase 1 (One-Time Ingestion / Indexing)** in a RAG pipeline. Before you can split text into chunks, generate embeddings, or store vectors in a Vector DB, you must bring external data into your Python program.

```mermaid
flowchart LR
    A["📂 Diverse Sources<br/>(.txt, .pdf, .csv, Web, Wiki)"] --> B["📥 Document Loaders<br/>(Step 1 — THIS LECTURE)"]
    B --> C["✂️ Text Splitting"]
    C --> D["🔢 Embeddings"]
    D --> E[("🗄️ Vector DB")]
    style B fill:#e0f2fe,stroke:#0284c7,stroke-width:2px
```

### What Problem Do Document Loaders Solve?
Real-world data lives in messy, incompatible formats (PDFs, CSVs, web pages, APIs, databases). Writing custom parsers for each format is tedious and error-prone.
- **Unified Interface:** LangChain Document Loaders abstract away format-specific parsing and give you a **consistent API** (`.load()` / `.lazy_load()`).
- **Standardized Output:** Regardless of the source, every loader outputs the exact same data structure: a Python `list` of LangChain `Document` objects.

### Brief Setup Workflow
Before writing loader code, set up a clean project environment:

1. **Create `requirements.txt`** with core and source-specific packages:
   ```text
   langchain-community
   python-dotenv
   pypdf
   beautifulsoup4
   wikipedia
   ```
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Load `.env` as a good habit:** Even though basic local loaders don't require an LLM API key, loading environment variables at the top of your script keeps your RAG project ready for upcoming steps (embeddings, LLMs, API-backed loaders):
   ```python
   from dotenv import load_dotenv
   load_dotenv()
   ```

---

## 2. Core Architecture & Common API (Must-Know)

Every LangChain Document Loader follows the same two-step lifecycle:

### 2.1 Object Creation vs. Actual Loading
| Step | Code | What Happens Internally |
| :--- | :--- | :--- |
| **1. Initialization** | `loader = Loader(...)` | Only creates the loader object and configures the path/URL/query. **No data is read yet.** |
| **2. Execution** | `docs = loader.load()` | Connects to the source, reads/parses the data, and returns a `list[Document]`. |

### 2.2 `.load()` vs. `.lazy_load()`
| Feature | `.load()` | `.lazy_load()` |
| :--- | :--- | :--- |
| **Return Type** | `list[Document]` (eager loading) | Python **Generator** (`Iterator[Document]`) |
| **Memory Usage** | Loads **all** documents into RAM at once | Yields **one document at a time** on demand |
| **Best Use Case** | Small to medium files (quick scripts, prototyping) | **Large datasets** (e.g., 1,000–2,000+ page PDFs, massive CSVs) to prevent out-of-memory crashes |

```python
# Eager loading (all in memory at once)
docs = loader.load()

# Lazy loading (memory-efficient for 1,000–2,000+ pages)
for doc in loader.lazy_load():
    print(doc.metadata)
```

### 2.3 Why Every Loader Returns a `list[Document]`
Regardless of whether you load a 5-line `.txt` file or a 30,000-row `.csv`, `.load()` **always** returns a `list` of `Document` objects so downstream components (splitters, vector stores) can process them uniformly.

- `len(docs)` tells you how many **granularity units** were extracted:
  - `.txt` file → `1` Document (entire file)
  - 9-page `.pdf` → `9` Documents (1 per page)
  - 30,000-row `.csv` → `30,000` Documents (1 per row)

### 2.4 Anatomy of a `Document` Object
Every `Document` object has **two core attributes**:

```mermaid
flowchart LR
    D["Document Object"] --> P["page_content (str)<br/>The actual extracted text"]
    D --> M["metadata (dict)<br/>Contextual info about the source"]
```

- **`doc.page_content`** (`str`): The raw text content that will later be split and embedded.
- **`doc.metadata`** (`dict`): A dictionary of key-value pairs describing where the text came from (essential for citations and filtering in RAG).
  - **Common metadata keys:** `source` (file path or URL), `page` (0-indexed page number in PDFs), `row` (row index in CSVs), `title`, `description`, `language` (web/Wikipedia).

---

## 3. Document Loaders Covered (Deep Dive)

### 3.1 `TextLoader`
- **Purpose & Best Use Case:** Loading plain text files (`.txt`, `.md`, logs, transcripts).
- **Extra Package Required:** None (built into `langchain-community`).
- **Code Pattern:**
  ```python
  from langchain_community.document_loaders import TextLoader

  loader = TextLoader("sample.txt", encoding="utf-8")
  docs = loader.load()

  print(f"Total docs: {len(docs)}")
  print(docs[0].page_content[:200])
  print(docs[0].metadata)
  ```
- **Lecture Example Output:**
  - `len(docs)` = **`1`** (the entire `.txt` file is loaded as a single `Document`).
  - `metadata` = `{'source': 'sample.txt'}`.
- **Key Parameters & Pitfalls:**
  - Always pass `encoding="utf-8"` (especially on Windows) to avoid `UnicodeDecodeError` on special characters or non-English text.

---

### 3.2 `PyPDFLoader`
- **Purpose & Best Use Case:** Extracting text page-by-page from standard text-based PDF files (reports, resumes, e-books, policies).
- **Extra Package Required:** `pypdf` (`pip install pypdf`).
- **Code Pattern:**
  ```python
  from langchain_community.document_loaders import PyPDFLoader

  loader = PyPDFLoader("document.pdf")
  docs = loader.load()

  print(f"Total pages/docs: {len(docs)}")
  print(docs[0].page_content[:200])
  print(docs[0].metadata)
  ```
- **Lecture Example Output:**
  - A **9-page PDF** produces `len(docs)` = **`9`** (one `Document` per page).
  - `metadata` includes `source` and `page` (0-indexed, so Page 1 is `'page': 0`), plus PDF-level metadata like `total_pages` or `page_label` depending on `pypdf` version.
- **Key Parameters & Pitfalls:**
  - ⚠️ **Quick Clarification:** `PyPDFLoader` only extracts selectable text. It will return empty strings for **scanned/image-based PDFs** (those require OCR loaders like `UnstructuredPDFLoader` or `PyMuPDF` with OCR).

---

### 3.3 `CSVLoader`
- **Purpose & Best Use Case:** Loading structured tabular data (`.csv` files like product catalogs, FAQs, customer datasets) into RAG-ready text.
- **Extra Package Required:** None (uses Python's built-in `csv` module via `langchain-community`).
- **Code Pattern:**
  ```python
  from langchain_community.document_loaders import CSVLoader

  loader = CSVLoader(file_path="dataset.csv", encoding="utf-8")
  docs = loader.load()

  print(f"Total rows/docs: {len(docs)}")
  print(docs[0].page_content)
  print(docs[0].metadata)
  ```
- **Lecture Example Output:**
  - A **30,000-row CSV** produces `len(docs)` = **`30,000`** (one `Document` per row).
  - `page_content` formats each row as `column_name: value` pairs separated by newlines.
  - `metadata` = `{'source': 'dataset.csv', 'row': 0}`.
- **Key Parameters & Pitfalls:**
  - For large CSVs (30,000+ rows), prefer `.lazy_load()` to avoid high RAM spikes.
  - Optional `source_column` lets you set a specific column as the `source` metadata instead of the file path.

---

### 3.4 `WebBaseLoader`
- **Purpose & Best Use Case:** Scraping and loading text directly from static web pages (blogs, documentation, news articles).
- **Extra Package Required:** `beautifulsoup4` (`pip install beautifulsoup4`).
- **Code Pattern:**
  ```python
  from langchain_community.document_loaders import WebBaseLoader

  url = "https://example.com/article"
  loader = WebBaseLoader(web_path=url)  # Also accepts a list of URLs
  docs = loader.load()

  print(f"Total docs: {len(docs)}")
  print(docs[0].page_content[:200])
  print(docs[0].metadata)
  ```
- **Lecture Example Output:**
  - 1 URL produces `len(docs)` = **`1`**.
  - `metadata` automatically captures webpage fields such as `source` (URL), `title`, `description`, and `language`.
- **Key Parameters & Pitfalls:**
  - Can accept a single URL string or a list of URLs (`web_paths=[url1, url2]`).
  - ⚠️ **Quick Clarification:** Set the `USER_AGENT` environment variable if a site blocks default requests. Also, `WebBaseLoader` uses `BeautifulSoup` on static HTML—it will **not** render JavaScript-heavy SPAs (use Playwright/Selenium loaders for dynamic sites).

---

### 3.5 `WikipediaLoader`
- **Purpose & Best Use Case:** Fetching live Wikipedia articles by search query for general-knowledge or encyclopedic RAG prototypes.
- **Extra Package Required:** `wikipedia` (`pip install wikipedia`).
- **Code Pattern:**
  ```python
  from langchain_community.document_loaders import WikipediaLoader

  loader = WikipediaLoader(query="Generative AI", load_max_docs=2)
  docs = loader.load()

  print(f"Total articles: {len(docs)}")
  print(docs[0].metadata)
  print(docs[0].page_content[:200])
  ```
- **Lecture Example Output:**
  - With `load_max_docs=2`, `len(docs)` = **`2`** (the top 2 matching Wikipedia articles).
  - `metadata` includes `title`, `summary`, and `source` (the Wikipedia article URL).
- **Key Parameters & Pitfalls:**
  - **`load_max_docs` (CRITICAL):** By default, `WikipediaLoader` tries to fetch up to 100 matching articles. Leaving `load_max_docs` unset makes `.load()` **appear to hang / take a very long time** due to dozens of sequential network requests. Always cap it (e.g., `load_max_docs=2` or `3`).
  - `lang="en"` can be used to switch Wikipedia languages.

---

## 4. Quick Comparison Table

| Loader Name | Extra Package | Granularity (`1 Doc = ?`) | Key Parameter(s) |
| :--- | :--- | :--- | :--- |
| **`TextLoader`** | None | 1 entire `.txt` file | `file_path`, `encoding="utf-8"` |
| **`PyPDFLoader`** | `pypdf` | 1 PDF page | `file_path` |
| **`CSVLoader`** | None | 1 CSV row | `file_path`, `encoding`, `source_column` |
| **`WebBaseLoader`** | `beautifulsoup4` | 1 webpage (URL) | `web_path` / `web_paths` |
| **`WikipediaLoader`** | `wikipedia` | 1 Wikipedia article | `query`, `load_max_docs` |

---

## 5. Other LangChain Loaders Mentioned (Future Scope)

LangChain provides 100+ community integrations for real-world production pipelines. Additional loaders previewed for upcoming projects include:

- **Databases:** MongoDB (`MongodbLoader`), SQL databases
- **Code & Developer Tools:** GitHub repositories & issues (`GitHubIssuesLoader`, `GithubFileLoader`)
- **Cloud Storage & Productivity:** Google Drive (`GoogleDriveLoader`), Notion, Confluence
- **Media & Messaging:** YouTube transcripts (`YoutubeLoader`), WhatsApp chat exports (`WhatsAppChatLoader`)

---

## 6. Common Pitfalls & Interview / Revision Takeaways

- **Forgetting `load_max_docs` in `WikipediaLoader`:** Causes massive latency or apparent hanging because it fetches up to 100 articles by default.
- **Using `.load()` on huge datasets:** Loading a 2,000-page PDF or 100,000-row CSV with `.load()` can exhaust RAM. Use `.lazy_load()` to stream documents one by one.
- **Confusing Initialization with Execution:** `loader = PyPDFLoader(...)` does *not* read the file; data is only fetched when `.load()` or `.lazy_load()` is called.
- **Ignoring `metadata`:** In RAG interviews, always highlight that `metadata` (`source`, `page`, `row`) is what enables **source citations** and **metadata filtering** during retrieval.
- **Encoding errors on Windows:** Always specify `encoding="utf-8"` in `TextLoader` and `CSVLoader` to prevent `UnicodeDecodeError`.
- **Static vs. Dynamic Web Scraping:** `WebBaseLoader` relies on `BeautifulSoup` and only parses static HTML; JavaScript-rendered pages need browser-based loaders.
- **Standardization is the Core Value:** When asked *"Why use LangChain Document Loaders instead of Python's `open()` or `pandas`?"*, the answer is **unified interface + standardized `Document(page_content, metadata)` output** that plugs directly into splitters and vector stores.

---

## 7. Active Recall Check

Test yourself before checking the answers below:

1. What is the difference between calling `loader = PyPDFLoader("file.pdf")` and `docs = loader.load()`?
2. If you load a 15-page PDF with `PyPDFLoader` and a 500-row CSV with `CSVLoader`, what will `len(docs)` return for each?
3. When should you choose `.lazy_load()` over `.load()`, and what Python object type does `.lazy_load()` return?
4. What are the two mandatory attributes of a LangChain `Document` object, and why is the second one important in production RAG?
5. Why does `WikipediaLoader(query="Python").load()` often seem to hang, and how do you fix it?

<details>
<summary><strong>Click to reveal answers</strong></summary>

1. `PyPDFLoader("file.pdf")` only instantiates the loader object and stores the configuration/path; `loader.load()` actually opens, reads, and parses the PDF into `Document` objects.
2. `PyPDFLoader` returns **`15`** (1 `Document` per page); `CSVLoader` returns **`500`** (1 `Document` per row).
3. Use `.lazy_load()` for large datasets (e.g., 1,000+ page PDFs or huge CSVs) to avoid loading everything into RAM at once. It returns a Python **generator / iterator** that yields one `Document` at a time.
4. `page_content` (the raw text string) and `metadata` (a dictionary of source info like `source`, `page`, `row`). `metadata` is crucial for **citing sources** to users and **filtering** results in the vector database.
5. Without `load_max_docs`, `WikipediaLoader` attempts to fetch up to 100 matching articles sequentially over the network. Fix it by explicitly passing `load_max_docs=2` (or another small integer).

</details>

---

> 📝 **One-Paragraph Flashcard Summary:**
> Document Loading is Step 1 of Phase 1 (Ingestion) in a RAG pipeline, giving you a unified interface to turn diverse data sources into a standardized `list` of LangChain `Document` objects, each containing `page_content` (text) and `metadata` (source, page, row, title). Creating a loader (`loader = Loader(...)`) only configures the connection; `.load()` eagerly reads everything into memory, while `.lazy_load()` yields documents one by one via a generator for large 1,000+ page datasets. Granularity varies by loader: `TextLoader` creates 1 doc per file, `PyPDFLoader` (`pypdf`) creates 1 doc per page, `CSVLoader` creates 1 doc per row, `WebBaseLoader` (`beautifulsoup4`) creates 1 doc per URL, and `WikipediaLoader` (`wikipedia`) creates 1 doc per article (always set `load_max_docs` so it doesn't hang).