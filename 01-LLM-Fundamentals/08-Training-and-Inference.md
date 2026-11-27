# 🏋️ Training & Inference in LLMs

> Notes on how Large Language Models are **trained** (learning) and how they are **used** (inference), with diagrams, code, and optimization techniques.

---

## 📑 Table of Contents

1. [Training vs Inference: The Big Picture](#1-training-vs-inference-the-big-picture)
2. [Training Pipeline Overview](#2-training-pipeline-overview)
3. [Stage 1: Data Collection & Preprocessing](#3-stage-1-data-collection--preprocessing)
4. [Stage 2: Pre-training](#4-stage-2-pre-training)
5. [Stage 3: Fine-tuning (SFT)](#5-stage-3-fine-tuning-sft)
6. [Stage 4: Alignment (RLHF / DPO)](#6-stage-4-alignment-rlhf--dpo)
7. [The Training Loop (How Learning Happens)](#7-the-training-loop-how-learning-happens)
8. [Efficient Fine-tuning (LoRA / QLoRA)](#8-efficient-fine-tuning-lora--qlora)
9. [Inference: How a Model Generates Text](#9-inference-how-a-model-generates-text)
10. [Decoding Parameters](#10-decoding-parameters)
11. [Inference Optimizations](#11-inference-optimizations)
12. [Training vs Inference: Comparison](#12-training-vs-inference-comparison)
13. [Code Examples](#13-code-examples)
14. [Cheat Sheet](#14-cheat-sheet)
15. [Quick Revision Q&A](#15-quick-revision-qa)

---

## 1. Training vs Inference: The Big Picture

| Phase | What happens | Weights | Done by |
|---|---|---|---|
| **Training** | Model **learns** from data | **Updated** | Model builders (huge compute) |
| **Inference** | Model **uses** what it learned to answer | **Frozen** | Everyone (apps, APIs) |

```mermaid
flowchart LR
    A["📚 Data"] --> B["🏋️ TRAINING<br/>(learn patterns,<br/>update weights)"]
    B --> C["💾 Trained Model<br/>(weights file)"]
    C --> D["⚡ INFERENCE<br/>(frozen weights,<br/>generate output)"]
    E["💬 User Prompt"] --> D
    D --> F["📝 Response"]
```

**Analogy:** Training is like **studying for years in school**. Inference is like **taking an exam** or answering questions using what you already learned.

---

## 2. Training Pipeline Overview

```mermaid
flowchart TD
    A["1️⃣ Data Collection<br/>web, books, code, papers"] --> B["2️⃣ Cleaning & Tokenization"]
    B --> C["3️⃣ Pre-training<br/>(predict next token)"]
    C --> D["Base Model"]
    D --> E["4️⃣ Supervised Fine-Tuning (SFT)<br/>(instruction → answer pairs)"]
    E --> F["5️⃣ Alignment<br/>(RLHF / DPO / preference tuning)"]
    F --> G["Instruct / Chat Model"]
    G --> H["6️⃣ Evaluation & Safety Testing"]
    H --> I["🚀 Deployment (Inference)"]
```

```
 Raw text ──► Base model ──► Instruct model ──► Aligned chat model
 (pre-train)    (SFT)          (RLHF / DPO)
  huge cost    medium cost       lower cost
```

---

## 3. Stage 1: Data Collection & Preprocessing

**Sources:** web pages, books, Wikipedia, code repositories, academic papers, forums, curated datasets.

```mermaid
flowchart LR
    A["Raw data<br/>(trillions of words)"] --> B["Filter low quality"]
    B --> C["Remove duplicates"]
    C --> D["Remove harmful / private data"]
    D --> E["Tokenize<br/>(text → token IDs)"]
    E --> F["Training-ready dataset"]
```

**Why it matters:** data quality strongly affects model quality. Better, cleaner data often beats simply more data.

---

## 4. Stage 2: Pre-training

**Goal:** teach the model language, facts, and reasoning patterns by **predicting the next token**.

```
Input : "The capital of France is"
Target: " Paris"

The model guesses a probability for every token in its vocabulary,
compares with the real next token, and adjusts its weights.
```

```mermaid
flowchart LR
    A["Tokens: The, capital, of, France, is"] --> B["Transformer"]
    B --> C["Probabilities over vocabulary<br/>Paris: 0.82, Lyon: 0.03, ..."]
    C --> D{"Compare with<br/>true next token"}
    D --> E["Loss (error)"]
    E --> F["Backpropagation"]
    F --> G["Update weights"]
    G --> B
```

- **Self-supervised:** labels come from the text itself (no human labeling).
- **Most expensive stage:** thousands of GPUs, weeks to months.
- Output: a **base model**, which continues text but doesn't reliably follow instructions.

---

## 5. Stage 3: Fine-tuning (SFT)

**Supervised Fine-Tuning** trains the base model on **(instruction, ideal response)** pairs so it learns to follow instructions.

```
Example training pair:
  Prompt  : "Summarize this article in 2 lines: ..."
  Response: "The article explains ... "
```

```mermaid
flowchart LR
    A["Base Model"] --> B["Train on<br/>instruction → response pairs"]
    B --> C["Instruction-tuned Model"]
```

Fine-tuning is also used to **specialize** a model (medical, legal, your company's style) with a much smaller dataset than pre-training.

---

## 6. Stage 4: Alignment (RLHF / DPO)

**Goal:** make outputs **helpful, honest, and safe**, matching human preferences.

### RLHF (Reinforcement Learning from Human Feedback)

```mermaid
flowchart TD
    A["Model generates multiple answers"] --> B["Humans rank answers<br/>(best → worst)"]
    B --> C["Train a Reward Model<br/>(learns preferences)"]
    C --> D["Reinforcement Learning (e.g. PPO)<br/>optimize model to get higher reward"]
    D --> E["Aligned Model"]
```

### DPO (Direct Preference Optimization)

A simpler alternative: train directly on **(preferred answer vs rejected answer)** pairs, with no separate reward model or RL loop.

| | RLHF | DPO |
|---|---|---|
| Needs reward model | ✅ | ❌ |
| Complexity | Higher | Lower |
| Stability | Trickier | Easier |

---

## 7. The Training Loop (How Learning Happens)

```mermaid
flowchart TD
    A["1. Take a batch of data"] --> B["2. Forward pass<br/>(model predicts)"]
    B --> C["3. Compute loss<br/>(how wrong?)"]
    C --> D["4. Backward pass<br/>(compute gradients)"]
    D --> E["5. Optimizer step<br/>(update weights)"]
    E --> F{"More data /<br/>epochs left?"}
    F -- Yes --> A
    F -- No --> G["✅ Trained model"]
```

### Key terms

| Term | Meaning |
|---|---|
| **Weights / parameters** | The numbers the model learns (billions in LLMs) |
| **Loss** | Measure of prediction error (cross-entropy for LLMs) |
| **Gradient** | Direction to change each weight to reduce loss |
| **Backpropagation** | Algorithm that computes gradients |
| **Optimizer** | Applies updates (e.g. Adam / AdamW) |
| **Learning rate** | Size of each update step |
| **Batch size** | Examples processed per step |
| **Epoch** | One full pass over the dataset |

### Minimal PyTorch-style loop

```python
for batch in dataloader:
    inputs, targets = batch

    logits = model(inputs)                 # forward pass
    loss = loss_fn(logits, targets)        # compute loss

    optimizer.zero_grad()
    loss.backward()                        # backpropagation
    optimizer.step()                       # update weights
```

> 🎓 To see this in real code, read the training loop in **nanoGPT**: it's short and clean.

---

## 8. Efficient Fine-tuning (LoRA / QLoRA)

Full fine-tuning updates **all** weights, which is very memory hungry. **Parameter-Efficient Fine-Tuning (PEFT)** updates only a tiny part.

### LoRA (Low-Rank Adaptation)

```
Original weight matrix W (frozen, huge)
        +
Small trainable matrices A × B (low rank, tiny)
        =
Adapted behavior, without changing W
```

```mermaid
flowchart LR
    X["Input"] --> W["Frozen weights W"]
    X --> L["LoRA adapter<br/>(A × B, trainable)"]
    W --> S(("+"))
    L --> S
    S --> Y["Output"]
```

| Method | Trains | Memory need |
|---|---|---|
| Full fine-tuning | All parameters | Very high |
| LoRA | Small adapters (~<1% of params) | Much lower |
| QLoRA | LoRA on a **4-bit quantized** model | Lowest (fits on a single consumer GPU for smaller models) |

---

## 9. Inference: How a Model Generates Text

At inference the weights are **frozen**. The model generates text **one token at a time** (autoregressive generation).

```mermaid
flowchart TD
    A["Prompt text"] --> B["Tokenize"]
    B --> C["Prefill: process all prompt tokens"]
    C --> D["Predict probabilities for next token"]
    D --> E["Pick a token<br/>(greedy / sampling)"]
    E --> F["Append token to sequence"]
    F --> G{"Stop token or<br/>max_tokens reached?"}
    G -- No --> D
    G -- Yes --> H["Detokenize → final text"]
```

### Step-by-step example

```
Prompt: "AI is"

Step 1: predict → " transforming"     → "AI is transforming"
Step 2: predict → " the"             → "AI is transforming the"
Step 3: predict → " world"           → "AI is transforming the world"
Step 4: predict → "<end>"            → stop
```

### Two phases of inference

| Phase | What happens | Speed characteristic |
|---|---|---|
| **Prefill** | Process the entire prompt in parallel | Compute-bound, fast per token |
| **Decode** | Generate tokens one by one | Memory-bound, slower per token |

> 🔗 This is why **`max_tokens`** and the **context window** matter: they limit how long the prefill and decode can be.

---

## 10. Decoding Parameters

These control **how the next token is chosen** from the probability distribution.

```
Next-token probabilities:
  "world"   0.50  ████████████
  "future"  0.25  ██████
  "industry"0.15  ████
  "banana"  0.01  ▏
```

| Parameter | What it does | Low value | High value |
|---|---|---|---|
| **Temperature** | Randomness of sampling | Focused, deterministic | Creative, varied |
| **Top-k** | Sample only from the k most likely tokens | Safer | More diverse |
| **Top-p (nucleus)** | Sample from smallest set whose probability sums to p | Conservative | More diverse |
| **max_tokens** | Max length of output | Short replies | Long replies |
| **Stop sequences** | Strings that end generation | n/a | n/a |

```mermaid
flowchart LR
    A["Greedy decoding<br/>always pick top token"] --> B["Deterministic, can be repetitive"]
    C["Sampling<br/>(temperature, top-k, top-p)"] --> D["Varied, more natural / creative"]
    E["Beam search<br/>keep several candidate paths"] --> F["Good for translation / summarization"]
```

**Rule of thumb:** low temperature (0 to 0.3) for facts, code, extraction. Higher (0.7 to 1.0) for creative writing.

---

## 11. Inference Optimizations

Inference cost and speed matter a lot in production.

```mermaid
mindmap
  root((Faster, Cheaper<br/>Inference))
    Memory
      KV cache
      Quantization
      PagedAttention
    Speed
      Batching
      Speculative decoding
      FlashAttention
    Model
      Distillation
      Pruning
      Smaller models
    Serving
      Prompt caching
      Streaming responses
```

### Key techniques

**KV Cache:** stores the attention keys/values of past tokens so they aren't recomputed for every new token.

```
Without KV cache: recompute attention for ALL tokens at each step  ❌ slow
With KV cache   : compute only for the NEW token, reuse the rest   ✅ fast
```

**Quantization:** store weights in fewer bits to save memory and speed things up.

```
FP32 (32-bit) → FP16/BF16 (16-bit) → INT8 (8-bit) → INT4 (4-bit)
 more memory/precision  ───────────────────────►  less memory, small quality loss
```

**Batching:** serve many users' requests together on the GPU for better throughput.

**Speculative decoding:** a small "draft" model proposes several tokens, and the big model verifies them in one pass.

```mermaid
flowchart LR
    A["Small draft model<br/>proposes 4 tokens"] --> B["Large model verifies<br/>all 4 in one pass"]
    B --> C["Accept correct tokens,<br/>fix first wrong one"]
```

**Distillation:** train a small "student" model to mimic a large "teacher" model.

**Streaming:** send tokens to the user as they are generated, so replies feel faster.

---

## 12. Training vs Inference: Comparison

| Aspect | Training | Inference |
|---|---|---|
| **Goal** | Learn / update weights | Generate outputs |
| **Weights** | Change | Frozen |
| **Compute** | Extremely high (GPU clusters) | Lower per request, but runs constantly |
| **Passes** | Forward + backward | Forward only |
| **Memory** | Weights + gradients + optimizer states + activations | Weights + KV cache |
| **Duration** | Days to months | Milliseconds to seconds |
| **Cost type** | One-time (large) | Ongoing (per request / token) |
| **Data needed** | Huge datasets | Just the user prompt |
| **Main concern** | Quality, stability, cost of compute | Latency, throughput, cost per token |

```
Memory during TRAINING (per parameter, rough idea):
  weights + gradients + optimizer states  → several times model size

Memory during INFERENCE:
  weights + KV cache                      → much smaller
```

---

## 13. Code Examples

### Inference with Hugging Face Transformers

```python
from transformers import AutoTokenizer, AutoModelForCausalLM

model_id = "your-org/your-model"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id)

inputs = tokenizer("Explain inference in one line.", return_tensors="pt")

outputs = model.generate(
    **inputs,
    max_new_tokens=60,
    do_sample=True,
    temperature=0.7,
    top_p=0.9,
)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

### Inference via an API

```python
from anthropic import Anthropic

client = Anthropic()
response = client.messages.create(
    model="your-model-name",
    max_tokens=200,
    temperature=0.3,
    messages=[{"role": "user", "content": "What is inference in LLMs?"}],
)
print(response.content[0].text)
```

### LoRA fine-tuning setup (PEFT)

```python
from peft import LoraConfig, get_peft_model

config = LoraConfig(
    r=8,                 # rank of the adapter matrices
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, config)
model.print_trainable_parameters()   # only a tiny fraction is trainable
```

---

## 14. Cheat Sheet

```
┌───────────────────────────────────────────────────────────────┐
│ TRAINING PIPELINE                                             │
│  Data → Pre-training → SFT → Alignment (RLHF/DPO) → Eval      │
│                                                               │
│ TRAINING LOOP                                                 │
│  forward → loss → backward → optimizer step → repeat          │
│                                                               │
│ INFERENCE                                                     │
│  prompt → tokenize → prefill → decode token by token → text   │
│                                                               │
│ DECODING KNOBS                                                │
│  temperature, top-k, top-p, max_tokens, stop sequences        │
│                                                               │
│ SPEED / COST TRICKS                                           │
│  KV cache, quantization, batching, speculative decoding,      │
│  distillation, prompt caching                                 │
│                                                               │
│ CHEAP FINE-TUNING: LoRA / QLoRA                               │
└───────────────────────────────────────────────────────────────┘
```

---

## 15. Quick Revision Q&A

**Q1. What is the difference between training and inference?**
Training updates the model's weights by learning from data; inference uses the frozen trained model to generate outputs.

**Q2. What is the pre-training objective of LLMs?**
Next-token prediction on huge text datasets (self-supervised).

**Q3. What is a base model vs an instruct model?**
A base model only continues text. An instruct model is fine-tuned (SFT + alignment) to follow instructions.

**Q4. What is RLHF?**
Training a model using human preference rankings: a reward model learns preferences, then reinforcement learning optimizes the LLM for higher reward.

**Q5. How is DPO different from RLHF?**
DPO trains directly on preferred vs rejected pairs, with no separate reward model or RL loop.

**Q6. What does LoRA do?**
Freezes the original weights and trains small low-rank adapter matrices, saving memory and compute.

**Q7. Why is inference done token by token?**
LLMs are autoregressive: each new token depends on all previous tokens.

**Q8. What is the KV cache?**
Stored attention keys and values of previous tokens, reused so they are not recomputed at each step.

**Q9. What does temperature do?**
Controls randomness: low gives focused, predictable output; high gives more varied, creative output.

**Q10. Why is quantization used?**
It reduces memory and speeds up inference by storing weights in fewer bits, with a small quality trade-off.

---

## 📚 References

- *Attention Is All You Need* (Vaswani et al., 2017)
- Hugging Face docs: Transformers, PEFT, TRL
- nanoGPT by Andrej Karpathy (compact training and inference code)
- Provider docs on sampling parameters and max tokens
- Mermaid diagrams render automatically on GitHub

---

⭐ *Tip: Training builds the brain once, inference uses it a million times. Optimize accordingly.*