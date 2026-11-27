# Attention Mechanism

## What is attention?

The **attention mechanism** helps a neural network decide which parts of an input are most relevant when processing or generating an output. Instead of treating every word or token as equally important, attention assigns a weight to each relevant token.

For example, in this sentence:

> The dog chased the ball because **it** was moving.

To understand `it`, an attention-based model should give more importance to `ball` than to `dog` or `chased`.

## Why is attention needed?

Language contains relationships between words that can be far apart. Attention lets a model directly connect related words without having to carry all information through a fixed-size memory.

Attention helps models:

- Focus on the most relevant words or tokens
- Learn long-distance relationships in a sequence
- Process input tokens in parallel during training
- Build context-aware representations of language

## Basic idea

Attention uses three learned vectors for each token:

| Vector | Question it answers | Role |
| --- | --- | --- |
| **Query (Q)** | What information am I looking for? | Represents the current token's request. |
| **Key (K)** | What information do I contain? | Represents what a token can be matched against. |
| **Value (V)** | What information should I pass on? | Contains the information contributed to the output. |

The model compares a Query with all available Keys. More similar Query-Key pairs receive higher attention weights. Those weights are used to combine the Value vectors.

## Attention workflow diagram

```mermaid
flowchart LR
    A[Input token embeddings] --> B[Create Query vectors]
    A --> C[Create Key vectors]
    A --> D[Create Value vectors]
    B --> E[Compare Q with every K]
    C --> E
    E --> F[Scale scores and apply softmax]
    F --> G[Attention weights]
    G --> H[Weighted sum of V vectors]
    D --> H
    H --> I[Context-aware output vectors]
```

## Scaled dot-product attention

The most common Transformer attention calculation is **scaled dot-product attention**:

```text
Attention(Q, K, V) = softmax((Q x K^T) / sqrt(d_k)) x V
```

Where:

- `Q x K^T` calculates how relevant each Key is to a Query.
- `sqrt(d_k)` scales the scores to keep training stable when vector dimensions are large.
- `softmax` converts the scores into weights between 0 and 1 that sum to 1.
- The weights are multiplied by `V` to create a context-aware output.

## Self-attention

**Self-attention** means that the Queries, Keys, and Values all come from the same input sequence. Every token can look at other tokens in that sequence to understand its meaning in context.

### Self-attention diagram

```mermaid
flowchart TB
    A[Input: The cat drank milk because it was thirsty] --> B[Token embeddings]
    B --> C[Create Q, K, V for every token]
    C --> D[Process the token: it]
    D --> E[Compare Query of it with Keys of all tokens]
    E --> F[Highest attention weight: cat]
    E --> G[Other attention weights: drank, milk, and others]
    F --> H[Weighted combination of Value vectors]
    G --> H
    H --> I[Context-aware representation: it refers to cat]
```

### Worked example

Consider the token `it` in the following sentence:

> The cat drank milk because **it** was thirsty.

The attention weights below are illustrative. A real model learns these values during training.

| Token being considered | Attention weight from `it` | Interpretation |
| --- | ---: | --- |
| The | 0.02 | Almost no useful information |
| cat | 0.60 | Strong relationship: `it` refers to the cat |
| drank | 0.08 | Gives action context |
| milk | 0.12 | Gives situation context |
| because | 0.03 | Low importance |
| it | 0.15 | Retains information about itself |

The weights add up to 1. The new vector for `it` is the weighted sum of the Value vectors, with the largest contribution coming from `cat`.

```text
New representation of "it"
  = 0.60 x Value(cat)
  + 0.12 x Value(milk)
  + 0.08 x Value(drank)
  + smaller contributions from the remaining tokens
```

## Multi-head attention

**Multi-head attention** runs several attention calculations in parallel. Each head can learn a different relationship, such as grammatical structure, subject-verb agreement, word meaning, or long-distance references.

```mermaid
flowchart LR
    A[Input embeddings] --> B[Attention head 1]
    A --> C[Attention head 2]
    A --> D[Attention head 3]
    A --> E[Attention head N]
    B --> F[Concatenate head outputs]
    C --> F
    D --> F
    E --> F
    F --> G[Linear projection]
    G --> H[Multi-head attention output]
```

Using multiple heads gives the model several views of the same input instead of relying on only one attention pattern.

## Causal or masked attention

Text-generating models such as GPT use **causal attention**, also called **masked self-attention**. A token can attend only to earlier tokens and itself, never to future tokens.

For the sequence `I love AI`, the model follows this visibility pattern:

| Current token | Tokens it can attend to |
| --- | --- |
| I | I |
| love | I, love |
| AI | I, love, AI |

This restriction prevents the model from cheating during training and makes next-token generation possible.

```mermaid
flowchart LR
    A[I] --> B[Predict next token]
    A --> C[love]
    C --> B
    D[AI: future token] -. blocked by causal mask .-> B
```

## Cross-attention

**Cross-attention** uses Queries from one sequence and Keys and Values from another sequence. In the original encoder-decoder Transformer, the decoder uses cross-attention to focus on the encoder's representation of the input.

For example, while translating English to French, the decoder can attend to the relevant English words while generating each French word.

| Attention type | Q comes from | K and V come from | Common use |
| --- | --- | --- | --- |
| Self-attention | The same sequence | The same sequence | Understanding context within text |
| Masked self-attention | Earlier output tokens | Earlier output tokens | Text generation |
| Cross-attention | Decoder or another modality | Encoder or a different modality | Translation and multimodal models |

## Attention in a Transformer block

Attention is followed by an **Add and Normalize** step and a **feed-forward neural network**. These components are repeated across many layers, allowing the model to learn more complex patterns at each layer.

```text
Input embeddings
  -> Multi-head attention
  -> Add and normalize
  -> Feed-forward network
  -> Add and normalize
  -> Output to the next Transformer layer
```

## Key takeaways

- Attention assigns different importance weights to different tokens.
- Query, Key, and Value vectors determine what information a token looks for, matches, and receives.
- Self-attention builds context-aware representations within one sequence.
- Multi-head attention learns multiple kinds of relationships in parallel.
- Causal masking enables LLMs to generate text one token at a time.
