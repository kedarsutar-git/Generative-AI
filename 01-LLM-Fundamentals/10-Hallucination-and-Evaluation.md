# 🔍 Hallucination & Evaluation in LLMs

> Notes on why LLMs hallucinate, how to detect and reduce it, and how to **evaluate** LLM outputs and applications systematically.

---

## 📑 Table of Contents

### Part A: Hallucination
1. [What is Hallucination?](#1-what-is-hallucination)
2. [Types of Hallucination](#2-types-of-hallucination)
3. [Why Hallucinations Happen](#3-why-hallucinations-happen)
4. [Detecting Hallucinations](#4-detecting-hallucinations)
5. [Reducing Hallucinations](#5-reducing-hallucinations)

### Part B: Evaluation
6. [Why Evaluate LLMs?](#6-why-evaluate-llms)
7. [Two Levels: Model vs Application Evaluation](#7-two-levels-model-vs-application-evaluation)
8. [Benchmarks](#8-benchmarks)
9. [Automatic Metrics](#9-automatic-metrics)
10. [LLM-as-a-Judge](#10-llm-as-a-judge)
11. [Human Evaluation](#11-human-evaluation)
12. [Evaluating RAG Systems](#12-evaluating-rag-systems)
13. [Building Your Own Eval Pipeline](#13-building-your-own-eval-pipeline)
14. [Common Pitfalls](#14-common-pitfalls)
15. [Code Examples](#15-code-examples)
16. [Cheat Sheet](#16-cheat-sheet)
17. [Quick Revision Q&A](#17-quick-revision-qa)

---

# Part A: Hallucination

## 1. What is Hallucination?

**Hallucination** is when an LLM produces output that is **fluent and confident but false, unsupported, or made up**.

```
User : "Summarize the 2021 paper 'Neural Banana Routing' by Dr. Lee."
LLM  : "Dr. Lee's paper proposes a routing method that improves ..."
        ^ the paper does not exist
```

```mermaid
flowchart LR
    A["Question"] --> B["LLM predicts<br/>plausible text"]
    B --> C{"Is it grounded<br/>in real facts?"}
    C -- Yes --> D["✅ Correct answer"]
    C -- No --> E["⚠️ Hallucination<br/>(sounds right, is wrong)"]
```

> 💡 The danger is not that the model is wrong, but that it is wrong **confidently**.

---

## 2. Types of Hallucination

```mermaid
mindmap
  root((Hallucination<br/>Types))
    Intrinsic
      Contradicts the given input
      Wrong summary of a document
    Extrinsic
      Adds unsupported info
      Not in source, not verifiable
    Factual
      Wrong dates, names, numbers
    Fabrication
      Fake citations and links
      Non existent APIs or functions
    Logical
      Flawed reasoning steps
      Contradicts itself
```

| Type | Meaning | Example |
|---|---|---|
| **Intrinsic** | Output **contradicts the provided source** | Document says "revenue rose 5%", summary says "fell 5%" |
| **Extrinsic** | Output **adds info not in the source** | Summary mentions a CEO quote never in the article |
| **Factual** | Contradicts real-world facts | Wrong year of an event |
| **Fabricated references** | Invented papers, URLs, functions | `pandas.magic_clean()` does not exist |
| **Logical / reasoning** | Steps don't follow | Math reasoning with a wrong middle step |
| **Instruction drift** | Ignores constraints | Asked for 3 bullets, returns 7 |

---

## 3. Why Hallucinations Happen

```mermaid
flowchart TD
    A["Root causes"] --> B["Training objective<br/>predict plausible next token,<br/>not verify truth"]
    A --> C["Data issues<br/>errors, gaps, outdated or<br/>conflicting information"]
    A --> D["Knowledge gaps<br/>rare facts, niche topics,<br/>after cutoff date"]
    A --> E["Decoding randomness<br/>high temperature picks<br/>unlikely tokens"]
    A --> F["Prompt problems<br/>vague or leading questions,<br/>missing context"]
    A --> G["Long context issues<br/>lost in the middle,<br/>context drift"]
    A --> H["Snowballing<br/>one wrong token leads<br/>later tokens to justify it"]
```

### Snowballing (autoregressive errors)

```
Step 1: "The Eiffel Tower was built in 1925"   ← early mistake
Step 2: "...so it celebrated its 100th in 2025" ← built on the mistake
Step 3: "...marking a century since 1925"       ← confidently consistent, still wrong
```

Because each token conditions on previous tokens, a wrong early claim tends to be **reinforced** instead of corrected.

---

## 4. Detecting Hallucinations

```mermaid
flowchart TD
    A["Detection methods"] --> B["Fact-checking<br/>compare with trusted sources"]
    A --> C["Self-consistency<br/>ask multiple times, compare answers"]
    A --> D["Groundedness checks<br/>is each claim supported by context?"]
    A --> E["LLM-as-judge<br/>another model verifies claims"]
    A --> F["Confidence signals<br/>token probabilities / uncertainty"]
    A --> G["Human review<br/>for high-stakes outputs"]
```

### Self-consistency check

```mermaid
flowchart LR
    Q["Same question"] --> A1["Answer 1"]
    Q --> A2["Answer 2"]
    Q --> A3["Answer 3"]
    A1 --> C{"Do answers agree?"}
    A2 --> C
    A3 --> C
    C -- Agree --> OK["More likely reliable"]
    C -- Disagree --> BAD["⚠️ Likely unreliable / hallucinated"]
```

### Claim-level groundedness check

```
Answer: "The policy allows returns within 30 days and includes free shipping."

Claim 1: returns within 30 days   → found in context ✅
Claim 2: free shipping included   → NOT in context ❌  (hallucinated)
```

---

## 5. Reducing Hallucinations

```mermaid
flowchart LR
    subgraph Input["📥 Input side"]
      I1["RAG: ground in documents"]
      I2["Clear, specific prompts"]
      I3["Provide needed context"]
    end
    subgraph Model["🧠 Model side"]
      M1["Lower temperature"]
      M2["Better / larger model"]
      M3["Fine-tune on high quality data"]
      M4["Reasoning / step-by-step mode"]
    end
    subgraph Output["📤 Output side"]
      O1["Require citations"]
      O2["Validate vs sources / schema"]
      O3["Human review for high stakes"]
      O4["Allow 'I don't know'"]
    end
    Input --> Model --> Output
```

| Technique | How it helps |
|---|---|
| **RAG** | Supplies real, current documents to answer from |
| **"Answer only from context"** prompt | Restricts the model to given evidence |
| **Permission to say "I don't know"** | Reduces forced guessing |
| **Require citations / quotes** | Makes claims checkable |
| **Low temperature** | Less random token choice for factual tasks |
| **Tool use** | Calculator, search, database for exact facts |
| **Chain-of-thought / reasoning** | Fewer logic slips on multi-step problems |
| **Verification step** | Second pass checks claims against sources |
| **Fine-tuning / preference tuning** | Train for honesty and calibrated uncertainty |
| **Guardrails + validation** | Reject outputs that fail rules or schema |

### Grounded prompt template

```
You are a careful assistant.
Answer ONLY using the context below.
If the answer is not in the context, reply exactly: "I don't know based on the provided documents."
Quote the sentence that supports your answer.

Context:
{context}

Question: {question}
```

---

# Part B: Evaluation

## 6. Why Evaluate LLMs?

LLM outputs are **open-ended**, so "does it work?" is not obvious. Evaluation answers:

- Is the model/app **accurate** and **safe** enough?
- Did my latest **prompt or model change** make things better or worse?
- Where does it **fail**, and how often?
- Is it worth the **cost and latency**?

```mermaid
flowchart LR
    A["Build / change<br/>prompt, model, RAG"] --> B["Run evaluation"]
    B --> C["Scores + failure analysis"]
    C --> D{"Good enough?"}
    D -- No --> E["Improve"] --> A
    D -- Yes --> F["🚀 Deploy + monitor"]
```

> 🎯 **Golden rule:** *You can't improve what you don't measure.* Gut-feeling "vibe checks" don't scale.

---

## 7. Two Levels: Model vs Application Evaluation

```mermaid
flowchart TD
    A["LLM Evaluation"] --> B["Model evaluation<br/>How good is the base model in general?"]
    A --> C["Application evaluation<br/>How good is MY system on MY task?"]
    B --> B1["Public benchmarks<br/>MMLU, HumanEval, etc."]
    C --> C1["Custom test set<br/>real user queries + expected outputs"]
```

| | Model evaluation | Application evaluation |
|---|---|---|
| **Question** | Which model is generally stronger? | Does my chatbot / RAG / agent work for my users? |
| **Data** | Public benchmark datasets | Your own representative examples |
| **Used for** | Shortlisting models | Shipping decisions, regression tests |
| **Limitation** | May not reflect your task | Needs effort to build |

> 💡 Public benchmarks help you **choose** a model. Your own evals tell you if you can **ship**.

---

## 8. Benchmarks

Standard test sets to compare models.

| Area | Example benchmarks | What they test |
|---|---|---|
| **General knowledge** | MMLU | Multi-subject multiple choice questions |
| **Reasoning / math** | GSM8K, MATH | Grade-school and competition math |
| **Coding** | HumanEval, MBPP, SWE-bench | Writing and fixing code |
| **Truthfulness** | TruthfulQA | Resistance to common falsehoods |
| **Instruction following** | IFEval | Following explicit constraints |
| **Chat quality** | Chatbot Arena style human preference votes | Overall preference |
| **Long context** | Needle-in-a-haystack style tests | Finding facts in long inputs |

### Benchmark limitations

```mermaid
flowchart TD
    A["Benchmark caveats"] --> B["Data contamination<br/>test data leaked into training"]
    A --> C["Saturation<br/>top models all score near max"]
    A --> D["Narrow coverage<br/>doesn't match your real task"]
    A --> E["Gaming / overfitting<br/>optimizing for the leaderboard"]
```

> Benchmark names and leaderboards change often. Treat scores as **rough signals**, not guarantees.

---

## 9. Automatic Metrics

Metrics that compare a generated answer with a **reference answer**.

| Metric | Measures | Typical use | Weakness |
|---|---|---|---|
| **Accuracy / Exact Match** | Output equals the expected answer | Classification, multiple choice, short QA | Too strict for free text |
| **F1 / Precision / Recall** | Overlap of tokens or labels | Extraction, QA | Ignores meaning |
| **BLEU** | n-gram overlap with reference | Machine translation | Poor for open-ended text |
| **ROUGE** | Overlap (recall-oriented) | Summarization | Surface-level match only |
| **Perplexity** | How "surprised" the model is by text | Language modeling quality | Doesn't measure usefulness or truth |
| **BERTScore / embedding similarity** | Semantic similarity | Paraphrase-tolerant comparison | Can miss factual errors |
| **pass@k** | Fraction of problems solved in k attempts | Code generation | Needs runnable unit tests |

```
Reference: "The cat sat on the mat."
Output   : "A cat was sitting on the mat."

Exact Match → 0 ❌      ROUGE/BLEU → moderate      Semantic similarity → high ✅
```

**Insight:** overlap metrics struggle with open-ended text because **many different answers can be correct**.

---

## 10. LLM-as-a-Judge

Use a (usually strong) LLM to **grade** another model's output against a rubric.

```mermaid
flowchart LR
    A["Question"] --> B["Model under test"]
    B --> C["Answer"]
    A --> D["Judge LLM<br/>+ rubric"]
    C --> D
    R["Reference / context<br/>(optional)"] --> D
    D --> E["Score + reasoning"]
```

### Example rubric

```
Score the answer from 1 to 5:
- Correctness: facts are accurate
- Groundedness: every claim is supported by the context
- Completeness: addresses all parts of the question
- Clarity: easy to understand

Return JSON: {"score": <1-5>, "reason": "<short explanation>"}
```

### Evaluation modes

| Mode | Description |
|---|---|
| **Single-answer grading** | Score one answer on a rubric |
| **Pairwise comparison** | Judge which of two answers is better (A vs B) |
| **Reference-based** | Compare to a gold answer |
| **Reference-free** | Judge quality without a gold answer |

### Known judge biases

```mermaid
flowchart TD
    A["LLM judge biases"] --> B["Position bias<br/>prefers the first / second answer"]
    A --> C["Verbosity bias<br/>prefers longer answers"]
    A --> D["Self-preference<br/>favors its own style"]
    A --> E["Inconsistency<br/>scores vary between runs"]
```

**Mitigation:** randomize answer order, use clear rubrics, low temperature, multiple judges, and **calibrate against human labels**.

---

## 11. Human Evaluation

Humans are the **gold standard** for quality, especially for subjective or high-stakes outputs.

| Method | Description |
|---|---|
| **Rating scales** | Annotators score helpfulness, accuracy, safety (1 to 5) |
| **Pairwise preference** | "Which answer is better?" |
| **Expert review** | Domain experts (doctors, lawyers) check correctness |
| **Red teaming** | People try to break the model (safety, jailbreaks) |
| **User feedback in production** | Thumbs up/down, edits, escalations |

**Pros:** captures nuance and real preferences. **Cons:** slow, expensive, inconsistent between people (measure **inter-annotator agreement**).

```mermaid
flowchart LR
    A["Automatic metrics<br/>fast, cheap, shallow"] --> D["Best practice:<br/>combine all three"]
    B["LLM-as-judge<br/>scalable, flexible"] --> D
    C["Human evaluation<br/>accurate, slow, costly"] --> D
```

---

## 12. Evaluating RAG Systems

A RAG app has **two parts to evaluate**: retrieval and generation.

```mermaid
flowchart LR
    Q["Question"] --> R["Retriever"]
    R --> C["Retrieved chunks"]
    C --> G["Generator (LLM)"]
    Q --> G
    G --> A["Answer"]

    R -.-> E1["📏 Retrieval metrics"]
    G -.-> E2["📏 Generation metrics"]
```

### Retrieval metrics

| Metric | Question it answers |
|---|---|
| **Recall@k** | Are the relevant chunks in the top-k results? |
| **Precision@k** | How many of the top-k are actually relevant? |
| **MRR** | How high is the first relevant result ranked? |
| **Context relevance** | Is the retrieved text relevant to the question? |

### Generation metrics (commonly used "RAG triad")

```mermaid
flowchart TD
    Q["Question"] --- A["Answer"]
    Q --- C["Retrieved Context"]
    C --- A
    Q -. "Answer relevance:<br/>does the answer address the question?" .- A
    C -. "Faithfulness / groundedness:<br/>is the answer supported by context?" .- A
    Q -. "Context relevance:<br/>is the context useful for the question?" .- C
```

| Metric | Meaning | Detects |
|---|---|---|
| **Faithfulness / groundedness** | Answer claims are supported by retrieved context | Hallucination |
| **Answer relevance** | Answer actually addresses the question | Off-topic replies |
| **Context relevance** | Retrieved chunks are useful | Bad retrieval |
| **Answer correctness** | Matches a gold answer | Overall accuracy |

> 🔧 **Debugging tip:** low faithfulness means the **generator** is making things up. Low recall or context relevance means fix the **retriever** (chunking, embeddings, top-k).

Tools often used for this: **RAGAS, TruLens, DeepEval, LangSmith, promptfoo** (check each for current features).

---

## 13. Building Your Own Eval Pipeline

```mermaid
flowchart TD
    A["1. Define success<br/>what does 'good' mean?"] --> B["2. Build a test set<br/>50 to a few hundred real examples"]
    B --> C["3. Choose metrics<br/>exact match, judge, groundedness, etc."]
    C --> D["4. Run the system on the test set"]
    D --> E["5. Score + analyze failures"]
    E --> F["6. Improve prompt / model / retrieval"]
    F --> D
    E --> G["7. Add CI regression tests<br/>+ production monitoring"]
```

### Good test set checklist

- Based on **real user queries**
- Covers **easy, hard, and edge cases**
- Includes **should-refuse / should-say-"I don't know"** cases
- Has **gold answers or clear rubrics**
- Kept **separate** from data used to tune prompts (avoid overfitting to the test set)
- **Versioned**, and grows as new failures are found

### Offline vs online evaluation

| | Offline | Online (production) |
|---|---|---|
| **When** | Before release | After release |
| **Data** | Fixed test set | Live traffic |
| **Methods** | Metrics, judges, human review | A/B tests, user feedback, monitoring, drift alerts |
| **Purpose** | Catch regressions early | Catch real-world issues |

---

## 14. Common Pitfalls

| ❌ Pitfall | ✅ Better approach |
|---|---|
| Only "vibe checking" a few prompts | Use a fixed test set with scores |
| Trusting public benchmarks alone | Add task-specific evals |
| Using one metric only | Combine automatic, judge, and human checks |
| Test set too small or unrepresentative | Collect real queries, include edge cases |
| Tuning prompts on the test set | Keep a held-out set |
| Not calibrating the LLM judge | Compare judge scores with human labels |
| Ignoring cost and latency | Track quality, cost, and speed together |
| Evaluating once and forgetting | Re-run on every change; monitor production |
| Measuring only average score | Look at failure categories and worst cases |

---

## 15. Code Examples

### Simple exact-match accuracy

```python
test_set = [
    {"question": "Capital of France?", "answer": "Paris"},
    {"question": "2 + 2?", "answer": "4"},
]

correct = 0
for ex in test_set:
    output = ask_llm(ex["question"]).strip().lower()
    if output == ex["answer"].lower():
        correct += 1

print(f"Accuracy: {correct / len(test_set):.2%}")
```

### LLM-as-a-judge

```python
import json

JUDGE_PROMPT = """You are a strict evaluator.
Context:
{context}

Question: {question}
Answer: {answer}

Check whether EVERY claim in the answer is supported by the context.
Return only JSON: {{"faithful": true/false, "unsupported_claims": ["..."]}}"""

def judge(context, question, answer):
    raw = ask_llm(JUDGE_PROMPT.format(
        context=context, question=question, answer=answer
    ), temperature=0)
    return json.loads(raw)
```

### Self-consistency hallucination check

```python
from collections import Counter

answers = [ask_llm(question, temperature=0.8) for _ in range(5)]
most_common, count = Counter(answers).most_common(1)[0]

confidence = count / len(answers)
if confidence < 0.6:
    print("⚠️ Low agreement, possible hallucination. Verify or escalate.")
```

### Retrieval recall@k

```python
def recall_at_k(retrieved_ids, relevant_ids, k=5):
    top_k = set(retrieved_ids[:k])
    hits = len(top_k & set(relevant_ids))
    return hits / len(relevant_ids)
```

---

## 16. Cheat Sheet

```
┌──────────────────────────────────────────────────────────────────┐
│ HALLUCINATION                                                    │
│  Types : intrinsic, extrinsic, factual, fabricated, logical      │
│  Causes: next-token objective, data gaps, cutoff, randomness,    │
│          vague prompts, snowballing                              │
│  Detect: fact-check, self-consistency, groundedness, LLM judge   │
│  Reduce: RAG, "answer from context", citations, low temperature, │
│          tools, verification, human review                       │
│                                                                  │
│ EVALUATION                                                       │
│  Levels  : model (benchmarks) vs application (your own test set) │
│  Metrics : accuracy/EM, F1, BLEU/ROUGE, perplexity, pass@k,      │
│            semantic similarity                                   │
│  Judges  : LLM-as-judge (watch position/verbosity bias)          │
│  Humans  : gold standard for quality and safety                  │
│  RAG     : retrieval (recall@k, MRR) + generation (faithfulness, │
│            answer relevance, context relevance)                  │
│  Process : define → test set → metrics → run → analyze → improve │
│                                                                  │
│ GOLDEN RULES: measure it, don't vibe-check it. Trust, but verify.│
└──────────────────────────────────────────────────────────────────┘
```

---

## 17. Quick Revision Q&A

**Q1. What is hallucination?**
Fluent, confident output that is false, unsupported, or fabricated.

**Q2. Intrinsic vs extrinsic hallucination?**
Intrinsic contradicts the provided source; extrinsic adds information that isn't in the source.

**Q3. Why do LLMs hallucinate?**
They are trained to predict plausible text, not verify truth, plus data gaps, knowledge cutoff, random sampling, vague prompts, and error snowballing.

**Q4. Best ways to reduce hallucinations?**
RAG, "answer only from context" prompts, allowing "I don't know", citations, low temperature, tool use, verification, and human review.

**Q5. What is a self-consistency check?**
Ask the same question several times and compare; disagreement signals unreliability.

**Q6. Model evaluation vs application evaluation?**
Model evaluation uses public benchmarks to compare base models; application evaluation uses your own test set to check your system on your task.

**Q7. Why are BLEU/ROUGE limited for LLMs?**
They measure word overlap, but many different valid answers exist for open-ended tasks.

**Q8. What is LLM-as-a-judge and its risks?**
Using an LLM with a rubric to grade outputs. Risks include position bias, verbosity bias, self-preference, and inconsistency, so calibrate with human labels.

**Q9. What are the key RAG evaluation metrics?**
Retrieval: recall@k, precision@k, MRR, context relevance. Generation: faithfulness, answer relevance, answer correctness.

**Q10. How do you tell whether a RAG failure is retrieval or generation?**
Low context relevance or recall means retrieval is at fault; low faithfulness with good context means the generator is hallucinating.

**Q11. What is data contamination?**
When benchmark test data leaks into training data, inflating scores.

**Q12. What belongs in a good eval test set?**
Real, diverse queries including edge cases and "should refuse / don't know" cases, with gold answers or rubrics, kept separate from tuning data.

---

## 📚 References

- *TruthfulQA*, *Survey of Hallucination in LLMs*, *Judging LLM-as-a-Judge (MT-Bench)*
- RAGAS, TruLens, DeepEval, LangSmith, promptfoo documentation
- Provider docs on evaluation and reducing hallucinations
- Mermaid diagrams render automatically on GitHub

---

⭐ *Tip: Hallucination is a reliability problem, and evaluation is how you measure whether you've fixed it.*