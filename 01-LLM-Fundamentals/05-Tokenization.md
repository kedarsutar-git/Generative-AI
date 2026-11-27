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
    A[Raw text: "Learning LLMs is fun!"] --> B[Tokenizer]
    B --> C[Tokens: Learning, L, LM, s, is, fun, !]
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
