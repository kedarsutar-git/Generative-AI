# Large Language Models (LLMs)

## What is an LLM?

A **Large Language Model (LLM)** is a generative AI model trained on very large amounts of text and code. It learns patterns in language, such as grammar, facts, writing styles, and relationships between ideas.

An LLM does not search its training data like a database. Instead, it generates text by repeatedly predicting the most likely next **token** from the context it has received.

**Examples:** GPT, Llama, Gemini, Claude, and Mistral.

## What can an LLM do?

- Answer questions and hold conversations
- Summarize, rewrite, translate, and classify text
- Generate emails, articles, and reports
- Write, explain, and debug code
- Extract information from documents
- Help with reasoning, planning, and brainstorming

## How an LLM works

When you send a prompt to an LLM, it follows this general flow:

```text
User prompt
    -> Tokenization
    -> Token embeddings + position information
    -> Transformer layers
    -> Probability for the next token
    -> Generated response
```

1. **Input:** The user provides a prompt, such as `Explain photosynthesis simply`.
2. **Tokenization:** The prompt is split into smaller pieces called tokens.
3. **Embeddings:** Each token is converted into a list of numbers (a vector) that represents its meaning.
4. **Transformer processing:** Transformer layers examine the relationship between tokens and the surrounding context.
5. **Next-token prediction:** The model produces probabilities for possible next tokens and selects one according to its generation settings.
6. **Repetition:** The selected token is added to the context, and the model predicts another token. This continues until the response is complete.
7. **Decoding:** The generated tokens are converted back into readable text.

## LLM architecture

Most modern LLMs use the **Transformer** architecture. GPT-style models specifically use a **decoder-only Transformer** because it is effective at generating text one token at a time.

### LLM architecture diagram

```mermaid
flowchart TB
    A[User prompt] --> B[Tokenizer]
    B --> C[Token IDs]
    C --> D[Token embeddings + positional embeddings]

    subgraph T[Decoder-only Transformer blocks x N]
        E[Masked multi-head self-attention] --> F[Add and normalize]
        F --> G[Feed-forward neural network]
        G --> H[Add and normalize]
    end

    D --> E
    H --> I[Linear output layer]
    I --> J[Softmax: next-token probabilities]
    J --> K[Sampling or token selection]
    K --> L[Generated next token]
    L --> M[Detokenizer]
    M --> N[Readable response]
    L -. append token and repeat .-> B
```

The loop represents autoregressive generation: after choosing a token, the LLM adds it to the existing context and predicts the next token until the response is complete.

```text
Tokens
  -> Token Embeddings + Positional Embeddings
  -> [Transformer Block] x N
       -> Masked Multi-Head Self-Attention
       -> Add & Normalize
       -> Feed-Forward Neural Network
       -> Add & Normalize
  -> Linear Output Layer
  -> Next-token probabilities
```

### Main components

| Component | Purpose |
| --- | --- |
| **Tokenizer** | Converts text into tokens and converts output tokens back into text. |
| **Token embedding** | Maps each token ID to a vector of numbers. |
| **Positional embedding** | Adds information about a token's position, because Transformers do not inherently know word order. |
| **Self-attention** | Lets each token focus on the most relevant earlier tokens in the context. |
| **Multi-head attention** | Uses several attention heads so the model can learn different relationships at the same time. |
| **Feed-forward network** | Processes each token representation to learn more complex patterns. |
| **Residual connections and normalization** | Help information and gradients flow reliably through many layers. |
| **Output layer** | Produces a probability distribution over the model's vocabulary for the next token. |

### Why is attention important?

Attention helps an LLM decide which earlier words matter when interpreting or generating a token. For example, in the sentence below, the word `it` should be connected to `book`.

> I put the book on the table because it was heavy.

In a decoder-only LLM, **causal masking** prevents a token from looking ahead at future tokens. This lets the model generate text in order, using only the prompt and text generated so far.

## Tokens

A **token** is the unit of text that an LLM reads and generates. A token may be a whole word, part of a word, punctuation, a number, or a space. The exact token split depends on the tokenizer used by a model.

For example, a word such as `unhappiness` may be represented as one token or split into smaller parts, such as `un`, `happi`, and `ness`.

### Why tokens matter

- **Context window:** An LLM can consider only a limited number of tokens at one time.
- **Cost:** Many AI services calculate usage by input and output tokens.
- **Speed:** More tokens usually mean more processing time.
- **Output length:** The maximum response length is usually measured in tokens.

As a rough English-language estimate, one token is about 3 to 4 characters, or roughly three-fourths of a word. This is only an approximation; code, numbers, and non-English text can tokenize very differently.

## Context window

A **context window** is the maximum number of tokens an LLM can consider in a single request. It is the model's working memory for the current interaction.

The context can include:

- System instructions and application rules
- Earlier messages in the conversation
- The user's current prompt
- Attached or retrieved document text
- Tool outputs
- Tokens reserved for the model's response

```text
Total context window
| system instructions | chat history | current prompt | retrieved content | response tokens |
```

For example, if a model has an 8,000-token context window and the prompt plus conversation history uses 6,500 tokens, at most about 1,500 tokens remain for the response. In practice, applications often reserve part of the window for the expected output.

### Why the context window matters

- **Memory within a chat:** The model can use earlier information only while it remains in the available context.
- **Document handling:** Long documents may need to be split into smaller chunks before they are sent to the model.
- **Output length:** A long input leaves fewer tokens available for the answer.
- **Cost and latency:** Larger inputs generally take more time and may cost more to process.
- **Accuracy:** Important instructions or facts can be lost if they are omitted, truncated, or buried in an overly large context.

### What happens when the context is too long?

An LLM cannot process more tokens than its context-window limit. An application may reject the request, shorten the input, remove older messages, summarize previous content, or split the work into multiple requests.

### Managing long context

- Keep prompts focused and remove irrelevant chat history.
- Summarize earlier discussion before continuing a long conversation.
- Split large documents into meaningful chunks.
- Use retrieval-augmented generation (RAG) to fetch only the most relevant document sections.
- State critical instructions clearly and include them in the current prompt when needed.

## Tokenization

**Tokenization** is the process of converting text into token IDs that an LLM can process.

```text
Text:       "Learning LLMs is fun!"
Tokenizer:  ["Learning", " L", "LM", "s", " is", " fun", "!"]
Token IDs:  [ ... numerical IDs ... ]
```

The example token split is illustrative. A different tokenizer may divide the same text differently.

Common tokenization approaches include:

- **Word-based tokenization:** Splits text into words. It is simple, but struggles with new or rare words.
- **Character-based tokenization:** Splits text into individual characters. It handles any text but creates long sequences.
- **Subword tokenization:** Splits text into frequently occurring word pieces. It balances vocabulary size and flexibility, so it is widely used in LLMs.

Popular subword algorithms include Byte Pair Encoding (BPE), WordPiece, and SentencePiece.

## Training and use

An LLM is usually developed in three broad stages:

1. **Pre-training:** The model learns general language patterns by predicting missing or next tokens from a large dataset.
2. **Fine-tuning or alignment:** The model is adapted to follow instructions, be more helpful, or perform a specific task.
3. **Inference:** Users send prompts to the trained model, and it generates responses token by token.

## Important limitations

LLMs generate likely text, not guaranteed truth. They can make mistakes, reflect bias in their training data, or produce confident but unsupported answers (hallucinations). Verify important outputs and avoid sharing sensitive information unless the tool is approved for it.



