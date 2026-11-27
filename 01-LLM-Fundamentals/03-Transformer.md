# Transformer Architecture

## What is a Transformer?

A **Transformer** is a deep-learning architecture designed to understand relationships within sequences of data. It was introduced in the 2017 research paper [Attention Is All You Need](https://arxiv.org/abs/1706.03762) by Vaswani and colleagues.

Unlike older sequence models such as RNNs and LSTMs, a Transformer does not need to process words strictly one by one. Its attention mechanism can examine relationships between many tokens in parallel, which makes it highly effective for training on large datasets.

Transformers are the foundation of many modern AI systems, including large language models (LLMs) such as GPT, BERT, Llama, and Gemini.

## Why are Transformers useful?

Transformers are useful because they can:

- Understand long-range relationships in text, such as connecting a pronoun to a noun mentioned earlier.
- Process many tokens in parallel during training, making large-scale training efficient on modern hardware.
- Work with different data types, including text, images, audio, video, and biological sequences.
- Scale to very large models and datasets.
- Generate or analyze sequences depending on the model design.

## Uses of Transformers

| Area | Example use |
| --- | --- |
| **Text generation** | Chatbots, email drafting, article writing, and code generation |
| **Language understanding** | Sentiment analysis, question answering, text classification, and search |
| **Translation** | Translating text between languages |
| **Vision** | Image classification, object detection, and image generation |
| **Audio** | Speech recognition, speech generation, and music generation |
| **Multimodal AI** | Understanding combinations of text, images, audio, and video |

## The main idea: attention

The key mechanism in a Transformer is **self-attention**. It lets each token determine which other tokens are most relevant to its meaning.

For example:

> The animal did not cross the street because **it** was tired.

To understand `it`, the model gives high attention to `animal` and lower attention to less relevant words such as `street`.

### Query, Key, and Value

For every token, self-attention creates three vectors:

- **Query (Q):** What information is this token looking for?
- **Key (K):** What information does each token offer?
- **Value (V):** What information should be passed forward if a token is relevant?

The model compares a token's query with the keys of other tokens. The resulting attention scores decide how much of each value to include in the token's new representation.

```text
Attention(Q, K, V) = softmax((Q x K^T) / sqrt(d_k)) x V
```

You do not need to memorize the formula initially. The important idea is: **attention weighs the most relevant context more heavily.**

## Self-attention

**Self-attention** is the mechanism that lets every token in an input sequence look at other tokens in that same sequence and decide which ones are important.

For example, in the sentence:

> The cat sat on the mat because **it** was tired.

When processing `it`, self-attention can assign a high score to `cat` and lower scores to unrelated tokens. The resulting representation of `it` therefore includes useful context about `cat`.

### How self-attention works

For each input token, the model follows these steps:

1. Create its **Query (Q)**, **Key (K)**, and **Value (V)** vectors using learned weight matrices.
2. Compare the current token's Query with the Key of every relevant token to calculate attention scores.
3. Scale the scores and apply **softmax** to convert them into attention weights that add up to 1.
4. Multiply each token's Value by its attention weight.
5. Add the weighted Values to create a new, context-aware representation of the current token.

```text
Input tokens
    -> Create Q, K, V for every token
    -> Compare Q with all K values
    -> Softmax attention weights
    -> Weighted sum of V values
    -> Context-aware token representations
```

### Self-attention in encoder and decoder models

- **Encoder self-attention:** Each token can attend to all tokens in the input sequence. This helps the encoder understand the complete context.
- **Masked decoder self-attention:** Each token can attend only to earlier tokens and itself. It cannot see future tokens, so the decoder can generate text one token at a time.

This masking is called **causal masking**. For the sequence `I love AI`, when predicting the next token after `love`, the model may use `I` and `love`, but it must not look at `AI` yet.

### Simple self-attention example

Consider the sentence:

> The cat drank milk because **it** was thirsty.

When the model processes `it`, it calculates how relevant the earlier words are. The numbers below are illustrative, not values from a real model.

| Earlier token | Attention score for `it` | Meaning |
| --- | ---: | --- |
| The | 0.02 | Almost no useful information |
| cat | 0.62 | Strong relationship: `it` refers to the cat |
| drank | 0.08 | Some context about the action |
| milk | 0.12 | Related to the situation |
| because | 0.03 | Little meaning on its own |
| it | 0.13 | The token can also retain information about itself |

The weights add up to 1. The model combines the Value vectors for all of these tokens, giving the largest contribution to `cat`. As a result, its new representation for `it` captures the idea that `it` refers to the cat.

```text
Context-aware representation of "it"
  = 0.62 x Value(cat)
  + 0.12 x Value(milk)
  + 0.08 x Value(drank)
  + ... other smaller contributions
```

In a real Transformer, this happens for every token, in every attention head, across many layers. Later layers can build increasingly detailed relationships and meaning.

## Multi-head attention

Instead of calculating attention only once, the Transformer uses multiple attention heads. Each head can learn a different type of relationship, such as grammar, word meaning, nearby context, or a distant reference.

The outputs of all heads are combined to produce a richer representation of the input.

## Transformer architecture

The original Transformer has two main parts:

### Transformer architecture diagram

```mermaid
flowchart TB
    A[Input text] --> B[Tokenizer]
    B --> C[Token embeddings + positional encoding]

    subgraph ENC[Encoder layer x N]
        D[Multi-head self-attention] --> E[Add and normalize]
        E --> F[Feed-forward network]
        F --> G[Add and normalize]
    end

    C --> D
    G --> H[Encoder output / contextual representations]

    I[Previously generated output tokens] --> J[Tokenizer]
    J --> K[Token embeddings + positional encoding]

    subgraph DEC[Decoder layer x N]
        L[Masked multi-head self-attention] --> M[Add and normalize]
        M --> N[Cross-attention]
        N --> P[Add and normalize]
        P --> Q[Feed-forward network]
        Q --> R[Add and normalize]
    end

    K --> L
    H --> N
    R --> S[Linear layer + softmax]
    S --> T[Next-token probabilities]
    T --> U[Generated output]
    U -. next token feeds back .-> I
```

The diagram represents the original encoder-decoder Transformer. GPT-style LLMs use a decoder-only version: they remove the encoder and cross-attention, then generate text with masked self-attention.

```text
Input text
  -> Tokenization
  -> Embeddings + positional encoding
  -> Encoder stack
  -> Decoder stack
  -> Output probabilities
  -> Generated text
```

### Encoder

The **encoder** reads the input sequence and builds contextual representations of it. Each encoder layer contains:

1. Multi-head self-attention
2. Add & Normalize
3. Feed-forward neural network
4. Add & Normalize

Encoder-only models, such as BERT, are especially useful for understanding tasks like classification, search, and named-entity recognition.

### Decoder

The **decoder** generates the output sequence one token at a time. Each decoder layer contains:

1. Masked multi-head self-attention
2. Add & Normalize
3. Encoder-decoder attention (also called cross-attention)
4. Add & Normalize
5. Feed-forward neural network
6. Add & Normalize

The mask prevents the decoder from seeing future output tokens. This is necessary when it generates text sequentially.

Decoder-only models, such as GPT, use stacks of masked self-attention layers to predict the next token. Encoder-decoder models, such as T5, are useful for sequence-to-sequence tasks like translation and summarization.

## Positional encoding

Attention alone has no built-in sense of word order. For example, `dog bites man` and `man bites dog` contain the same words but have different meanings.

**Positional encoding** adds information about each token's position to its embedding. This allows the Transformer to use both the token's meaning and its location in the sequence.

## Transformer workflow

The following is a simplified workflow for text generation:

```text
1. User prompt
       "Write a short poem about rain"

2. Tokenizer
       Converts text into token IDs

3. Embeddings + positions
       Converts IDs into vectors and adds position information

4. Transformer layers
       Self-attention finds relevant context
       Feed-forward layers refine token representations

5. Output layer
       Produces probabilities for the next token

6. Sampling
       Selects one next token

7. Repeat
       Adds the selected token to the input and predicts again

8. Detokenizer
       Converts generated token IDs back into readable text
```

## Training vs inference

During **training**, the model sees many examples and learns by comparing its predicted next token with the correct next token. The difference is used to update the model's parameters.

During **inference**, the trained model receives a new prompt and generates tokens one at a time. Settings such as temperature and top-p can control whether its output is more predictable or more varied.

## Key takeaways

- A Transformer is an attention-based neural-network architecture for sequence data.
- Self-attention helps each token use the most relevant context.
- Positional encoding gives the model information about token order.
- Encoder-only, decoder-only, and encoder-decoder Transformers are suited to different tasks.
- Transformers power modern LLMs and many AI systems for text, images, audio, and video.

## Further reading

- Original paper: [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- Paper PDF: [Attention Is All You Need (PDF)](https://arxiv.org/pdf/1706.03762)
