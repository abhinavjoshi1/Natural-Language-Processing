# Neural Machine Translation (NMT) – LSTM 
## 1) Data Pipeline Module

**Purpose:** Prepare parallel sentences for training.

### Subcomponents

* Dataset loader (from HuggingFace)
* Tokenizer (word-level or subword)
* Vocabulary builder
* Numericalization (tokens → indices)
* Padding + batching

### Key outputs

* `src_tensor → (batch_size, src_len)`
* `tgt_tensor → (batch_size, tgt_len)`

### Special tokens

* `<sos>` (start of sentence)
* `<eos>` (end of sentence)
* `<pad>`

---

## 2) Encoder (Bidirectional LSTM)

**Class:** `Encoder`

### Input

* Source sequence (token indices)

### Steps

* Embedding layer
* Bidirectional LSTM

### Output

* `encoder_outputs → all hidden states (needed for attention)`
* `hidden, cell → final states`

### Shape intuition

* `encoder_outputs: (batch, src_len, hidden_size * 2)`
  *(×2 because bidirectional)*

---

## 3) Decoder (Unidirectional LSTM)

**Class:** `Decoder`

### Input (per time step)

* Previous token
* Previous hidden + cell
* Context vector (from attention)

### Steps

* Embedding
* Combine embedding + context
* Pass through LSTM
* Linear layer → vocabulary logits

### Output

* Probability distribution over target vocab

---

## 4) Attention Mechanism (Luong Attention)

Based on Luong et al. (dot/general/concat scoring).

**Class:** `LuongAttention`

### Inputs

* Decoder hidden state
* Encoder outputs

### Steps

* Compute alignment scores
* Apply softmax → attention weights
* Weighted sum → context vector

### Output

* Context vector
* Attention weights (optional for visualization)

---

## 5) Seq2Seq Wrapper

**Class:** `Seq2Seq`

This ties encoder + decoder together.

### Flow

* Pass source → encoder
* Initialize decoder hidden state
* Loop over target sequence:

  * Apply attention
  * Predict next token
  * Use teacher forcing (optional)

---

## 6) Teacher Forcing

### Concept

Instead of feeding predicted token:

* Use actual target token during training

### Control parameter

* `teacher_forcing_ratio ∈ [0,1]`

### Effect

* Faster convergence
* But mismatch during inference

---

## 7) Training Module

### Components

* Loss function: CrossEntropyLoss (ignore `<pad>`)
* Optimizer (Adam)
* Training loop:

  * Forward pass
  * Compute loss
  * Backward pass
  * Update weights

---

## 8) Inference Module

### Simplest version

* Greedy decoding:

  * Start with `<sos>`
  * Generate until `<eos>`

### Optional

* Beam search (better results)

---

## 9) Evaluation

For your lab (qualitative):

* Print translations
* Compare input vs output

### Optional metric:

* BLEU score

---

## 10) File / Code Structure (recommended)

```
nmt/
 ├── data.py
 ├── vocab.py
 ├── encoder.py
 ├── decoder.py
 ├── attention.py
 ├── seq2seq.py
 ├── train.py
 ├── inference.py
```
