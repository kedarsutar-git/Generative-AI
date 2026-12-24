# 📥 Data Loading in a RAG Pipeline: LangChain Document Loaders

> **Legend:** items marked **🔹 Quick clarification** are implied by the code or standard LangChain behaviour rather than something stated explicitly in the lecture outline. File names such as `sample.pdf` are illustrative.

---

## 📑 Contents

1. [Lecture Overview & Where This Fits in RAG](#1-lecture-overview--where-this-fits-in-rag)
2. [Core Architecture & Common API (Must-Know)](#2-core-architecture--common-api-must-know)
3. [Document Loaders Covered (Deep Dive)](#3-document-loaders-covered-deep-dive)
4. [Quick Comparison Table](#4-quick-comparison-table)
5. [Other LangChain Loaders Mentioned (Future Scope)](#5-other-langchain-loaders-mentioned-future-scope)
6. [Common Pitfalls & Interview / Revision Takeaways](#6-common-pitfalls--interview--revision-takeaways)

---

## 1. Lecture Overview & Where This Fits in RAG

### Why document loaders are Step 1

A RAG app answers questions from **your own data**, and that data lives in many formats: text files, PDFs, spreadsheets, web pages, Wikipedia. The rest of the pipeline can't work until the data is **inside your Python program**.

```mermaid
flowchart LR
    subgraph P1["Phase 1: One-time indexing"]
        A["📄 TXT · PDF · CSV · Web · Wikipedia"] --> B["① Document Loader<br/>(this lecture)"]
        B --> C["② Splitter"] --> D["③ Embeddings"] --> E[("④ Vector DB")]
    end
    subgraph P2["Phase 2: Per query"]
        Q["Question"] --> R["Retrieve"] --> L["LLM"]
    end
    E --> R
```

### The problem loaders solve: one unified interface

| Without loaders | With LangChain loaders |
|-----------------|------------------------|
| A different library and parsing code for every source | **One interface** for every source |
| Each source returns a different shape (string, rows, HTML) | Every loader returns the **same shape**: a list of `Document` objects |
| Splitters and embeddings would need per-source logic | Splitters and embeddings accept `Document` objects, whatever the source |

```mermaid
flowchart LR
    T["TextLoader"] --> D["list[Document]"]
    P["PyPDFLoader"] --> D
    C["CSVLoader"] --> D
    W["WebBaseLoader"] --> D
    K["WikipediaLoader"] --> D
    D --> S["Splitter → Embeddings → Vector DB"]
```

### Setup workflow

**1. `requirements.txt`**

```
langchain
langchain-community
python-dotenv
pypdf
beautifulsoup4
wikipedia
```

⚠️ **🔹 Quick clarification:** the lecture lists the packages per loader as it goes (`pypdf`, `beautifulsoup4`, `wikipedia`). The exact contents of the lecture's `requirements.txt` may differ.

**2. Install**

```bash
pip install -r requirements.txt
```

**3. Load `.env` (good habit)**

```python
from dotenv import load_dotenv
load_dotenv()
```

> Loaders themselves don't need API keys, but the later RAG steps (embeddings, LLM) do. Loading `.env` at the top of every script means the keys are ready. Keep `.env` out of Git.

---

## 2. Core Architecture & Common API (Must-Know)

### 2.1 Creating a loader vs loading data

```python
from langchain_community.document_loaders import TextLoader

loader = TextLoader("sample.txt")     # 1. Create the loader object
docs = loader.load()                  # 2. Actually read the data
```

| Line | What happens |
|------|--------------|
| `loader = Loader(...)` | **Only creates the object and stores the source** (file path, URL, query). **No data is read yet.** |
| `loader.load()` | **Does the real work**: opens the file or URL, reads and parses it, and returns the documents |

```mermaid
flowchart LR
    A["Loader(source)"] -->|"object created<br/>(nothing loaded)"| B["loader"]
    B -->|".load()"| C["Reads the data → list[Document]"]
```

### 2.2 `.load()` vs `.lazy_load()`

```python
# Load everything into memory at once
docs = loader.load()                              # returns a list

# Load one Document at a time
for doc in loader.lazy_load():                    # returns an iterator/generator
    print(doc.metadata)
```

| | `.load()` | `.lazy_load()` |
|---|-----------|----------------|
| Returns | A **list** of all documents | A **generator** that yields documents **one by one** |
| Memory use | Everything in RAM at once | Only the current document |
| Convenient because | You can use `len(docs)` and indexing | You can process and discard as you go |
| Best for | Small to medium sources | **Large datasets** (1,000–2,000+ page PDFs, huge CSVs) |

```mermaid
flowchart TD
    subgraph L["load()"]
        L1["Doc 1, Doc 2 ... Doc 2000"] --> L2["all held in memory"]
    end
    subgraph Z["lazy_load()"]
        Z1["yield Doc 1"] --> Z2["process"] --> Z3["yield Doc 2"] --> Z4["process ..."]
    end
```

**🔹 Quick clarification:** `.load()` is effectively `list(self.lazy_load())`. `lazy_load()` only saves memory if you **process each document inside the loop** (for example, embed and store it) instead of collecting them all into a list.

### 2.3 Every loader returns a `list` of `Document` objects

```python
docs = loader.load()
print(type(docs))      # <class 'list'>
print(len(docs))       # how many Documents?
```

**What `len(docs)` means depends on the source:**

| Source | `len(docs)` equals |
|--------|--------------------|
| `.txt` file | **1** (the whole file is one document) |
| PDF | **Number of pages** (a 9-page PDF → **9**) |
| CSV | **Number of rows** (a 30,000-row CSV → **30,000**) |
| Web page | **1 per URL** |
| Wikipedia | **1 per article** fetched (up to `load_max_docs`) |

### 2.4 The `Document` object

```python
from langchain_core.documents import Document

doc = Document(
    page_content="LangChain is a framework for LLM apps.",
    metadata={"source": "notes.txt"},
)
```

| Attribute | Type | What it holds |
|-----------|------|---------------|
| **`page_content`** | `str` | The **actual text** that will be split, embedded and searched |
| **`metadata`** | `dict` | **Information about the text**: where it came from, page number, row, title, etc. |

```python
doc = docs[0]
print(doc.page_content[:200])     # the text
print(doc.metadata)               # the info about it
```

**Common metadata keys by loader**

| Loader | Typical metadata keys |
|--------|-----------------------|
| `TextLoader` | `source` (file path) |
| `PyPDFLoader` | `source`, **`page`** (0-based page index), plus PDF properties such as `producer`, `creator`, `total_pages` (varies by version) |
| `CSVLoader` | `source`, **`row`** (row number) |
| `WebBaseLoader` | `source` (URL), `title`, `description`, `language` |
| `WikipediaLoader` | `title`, `summary`, `source` (article URL) |

```mermaid
flowchart TD
    D["Document"] --> A["page_content<br/>'LangChain is a framework...'"]
    D --> B["metadata<br/>{'source': 'notes.pdf', 'page': 3}"]
```

> 💡 **Why metadata matters:** later it lets the app tell the user **which file and page** an answer came from (citations), and lets you **filter** searches.

⚠️ **🔹 Quick clarification:** the exact metadata keys depend on your installed package versions. Print `docs[0].metadata` to see what you actually get.

---

## 3. Document Loaders Covered (Deep Dive)

All five use the same import pattern:

```python
from langchain_community.document_loaders import (
    TextLoader, PyPDFLoader, CSVLoader, WebBaseLoader, WikipediaLoader
)
```

---

### 3.1 `TextLoader`

**Purpose & best use case:** read a plain **`.txt`** file. Good for notes, logs, transcripts and exported text.

**Extra package:** none (just `langchain-community`).

```python
from langchain_community.document_loaders import TextLoader

loader = TextLoader("sample.txt", encoding="utf-8")
docs = loader.load()

print(len(docs))                  # 1
print(docs[0].page_content[:200])
print(docs[0].metadata)           # {'source': 'sample.txt'}
```

**Output in the lecture's example:** a `.txt` file → **1 Document** (the entire file is the `page_content`).

**Parameters & pitfalls**

| Item | Note |
|------|------|
| `encoding="utf-8"` | Set it explicitly to avoid `UnicodeDecodeError` or garbled text, especially on Windows |
| Wrong path | `FileNotFoundError`. Check the working directory or use a correct relative/absolute path |
| One big Document | A long file is still **one** Document, so you'll need a **splitter** next |

---

### 3.2 `PyPDFLoader`

**Purpose & best use case:** read **PDF** files and keep **page-level** structure. Great for reports, books, research papers and brochures.

**Extra package:** **`pypdf`**

```bash
pip install pypdf
```

```python
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("sample.pdf")
docs = loader.load()

print(len(docs))                      # 9  (for the lecture's 9-page PDF)
print(docs[0].page_content[:200])
print(docs[0].metadata)               # {'source': 'sample.pdf', 'page': 0, ...}
```

**Output in the lecture's example:** a **9-page PDF → 9 Documents**, **one per page**.

**Parameters & pitfalls**

| Item | Note |
|------|------|
| **1 Document = 1 page** | `len(docs)` is the page count |
| `metadata["page"]` is **0-based** | Page 1 of the PDF has `page = 0` |
| Scanned PDFs | They are images, so there is **no extractable text**, and `page_content` comes back empty. You'd need OCR (not covered) |
| `ModuleNotFoundError: pypdf` | Run `pip install pypdf` |
| Large PDFs | For 1,000–2,000+ pages, use **`lazy_load()`** |

**🔹 Quick clarification:** this is the "1,000-page PDF → 1,000 single-page chunks" idea from the RAG intro lecture. Each page is already a Document, and you can split further later.

---

### 3.3 `CSVLoader`

**Purpose & best use case:** load **tabular data** (spreadsheets exported as CSV) such as product lists, FAQs or customer records.

**Extra package:** none (just `langchain-community`).

```python
from langchain_community.document_loaders import CSVLoader

loader = CSVLoader(file_path="data.csv", encoding="utf-8")
docs = loader.load()

print(len(docs))                      # 30000  (for the lecture's 30,000-row CSV)
print(docs[0].page_content)
print(docs[0].metadata)               # {'source': 'data.csv', 'row': 0}
```

**Output in the lecture's example:** a **30,000-row CSV → 30,000 Documents**, **one per row**.

**What `page_content` looks like (🔹 quick clarification)**

```
name: Aarav
city: Pune
age: 22
```

Each row becomes **`column: value`** lines, so the text keeps the column names.

**Parameters & pitfalls**

| Item | Note |
|------|------|
| **1 Document = 1 row** | The header row is used for column names, not as a Document |
| Huge file → huge list | 30,000 rows means 30,000 Documents in memory with `.load()`. Prefer **`lazy_load()`** for very large files |
| `encoding` | Set `utf-8` to avoid decoding errors |
| `csv_args={...}` | Customise parsing (for example a different delimiter) |
| `source_column="col"` | Use a column's value as the `source` metadata |

> ⚠️ **Cost note:** 30,000 Documents means 30,000 embeddings later. Embedding cost and time scale with the number of rows.

---

### 3.4 `WebBaseLoader`

**Purpose & best use case:** load the **text of a web page** from a URL. Good for blogs, documentation and articles.

**Extra package:** **`beautifulsoup4`** (imported as `bs4`)

```bash
pip install beautifulsoup4
```

```python
from langchain_community.document_loaders import WebBaseLoader

loader = WebBaseLoader("https://example.com/some-article")
docs = loader.load()

print(len(docs))                      # 1  (one Document per URL)
print(docs[0].page_content[:300])
print(docs[0].metadata)
```

**Output in the lecture's example:** a web page → **1 Document per URL**, with **metadata fields** about the page:

```python
{
    'source': 'https://example.com/some-article',
    'title': '...',
    'description': '...',
    'language': 'en'
}
```

**Parameters & pitfalls**

| Item | Note |
|------|------|
| **Multiple pages** | Pass a list of URLs: `WebBaseLoader(["url1", "url2"])` → 2 Documents |
| **BeautifulSoup does the parsing** | The loader downloads the HTML and BeautifulSoup extracts the text. Without `beautifulsoup4` you'll get an import error |
| **Noisy text** | Menus, footers and ads may be included in `page_content`. You can limit what is parsed with `bs_kwargs` |
| **JavaScript-rendered pages** | `WebBaseLoader` fetches raw HTML only, so content created by JavaScript won't appear |
| **Blocked or failing sites** | Some sites block scripts. Check the status and the site's terms of use |
| **Missing metadata** | `title`, `description` or `language` can be absent if the page doesn't define them |

**🔹 Quick clarification:** newer versions may print a warning asking you to set a `USER_AGENT` environment variable (you can add it to `.env`).

---

### 3.5 `WikipediaLoader`

**Purpose & best use case:** fetch **Wikipedia articles** by a **search query**. Good for quick general-knowledge datasets and demos.

**Extra package:** **`wikipedia`**

```bash
pip install wikipedia
```

```python
from langchain_community.document_loaders import WikipediaLoader

loader = WikipediaLoader(query="Artificial Intelligence", load_max_docs=2)
docs = loader.load()

print(len(docs))                      # 2
print(docs[0].metadata)               # {'title': ..., 'summary': ..., 'source': ...}
print(docs[0].page_content[:300])
```

**Output in the lecture's example:** it takes a **`query`** (what to search for) and **`load_max_docs`** (how many articles to load). With `load_max_docs=2` you get **up to 2 Documents**, one per article.

**Parameters & pitfalls**

| Parameter | Meaning |
|-----------|---------|
| **`query`** | The search term, such as a topic or title |
| **`load_max_docs`** | **Maximum number of articles** to fetch |
| `lang` | Wikipedia language edition (default English) |
| `doc_content_chars_max` | Limits the characters kept per article |

> ⚠️ **Why it hangs without `load_max_docs`:** the loader's **default is a large number of articles (25 by default)**. It downloads and processes **all of them**, so a broad query looks stuck or takes very long. Always set a small `load_max_docs` (for example 2 or 3) while learning.

| Gotcha | Note |
|--------|------|
| 1 Document = 1 **article** | Not one per page or paragraph |
| `ModuleNotFoundError: wikipedia` | `pip install wikipedia` |
| Ambiguous queries | A query like "Mercury" can match several pages |
| Needs internet | Works only online |

**🔹 Quick clarification:** the default of 25 articles comes from the loader's standard parameter values. Confirm it against your installed version.

---

## 4. Quick Comparison Table

| Loader | Extra package | Granularity (1 Doc = ?) | Key parameter |
|--------|---------------|-------------------------|---------------|
| **`TextLoader`** | None | **1 whole file** | `file_path`, `encoding` |
| **`PyPDFLoader`** | `pypdf` | **1 page** | `file_path` |
| **`CSVLoader`** | None | **1 row** | `file_path`, `encoding`, `csv_args` |
| **`WebBaseLoader`** | `beautifulsoup4` | **1 URL (web page)** | URL or list of URLs |
| **`WikipediaLoader`** | `wikipedia` | **1 Wikipedia article** | **`query`**, **`load_max_docs`** |

**Lecture examples at a glance**

| Source | `len(docs)` |
|--------|-------------|
| `.txt` file | 1 |
| 9-page PDF | 9 |
| 30,000-row CSV | 30,000 |
| 1 web page | 1 |
| Wikipedia, `load_max_docs=2` | 2 |

---

## 5. Other LangChain Loaders Mentioned (Future Scope)

LangChain has **many more built-in loaders**. The lecture previewed some for upcoming projects:

| Source | Use |
|--------|-----|
| **MongoDB** | Load records from a MongoDB database |
| **GitHub** | Load repository content such as files or issues |
| **Google Drive** | Load documents from Drive |
| **YouTube** | Load video transcripts or info |
| **WhatsApp** | Load exported chat messages |
| *…and many more* | Notion, Slack, S3, emails, etc. |

> ⚠️ **🔹 Quick clarification:** the exact class names and packages for these (for example `MongodbLoader`, `GitHubIssuesLoader`, `GoogleDriveLoader`, `YoutubeLoader`, `WhatsAppChatLoader`) weren't spelled out in the outline above. Check LangChain's loader integrations page before using them, since some live in separate packages.

**Beyond the lecture (Extra Tip):** `DirectoryLoader` loads every file in a folder, and `UnstructuredLoader` handles many file types (Word, PowerPoint, HTML) with one class.

---

