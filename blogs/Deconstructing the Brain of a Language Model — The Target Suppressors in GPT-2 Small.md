## Introduction: The Mystery of the Indirect Object
When reading the sentence: *"When Bob and David went to the store, David gave a book to..."*, your brain instantly fills in **Bob**. This is known as the **Indirect Object Identification (IOI)** task.

But how do generative models like GPT-2 Small solve this?

In mechanistic interpretability, we study "Name-Mover" heads that attend to the target name (Bob) and directly write vectors to promote its probability. However, researchers also discovered "Negative Name-Movers" that seemingly do the opposite.

In this post, we investigate the exact mechanics behind these counter-intuitive circuits by isolating and analyzing two crucial attention heads in **GPT-2 Small**: **L10H7** and **L11H10**.

---

## The Hypotheses
We isolated two key negative name-mover heads to verify their behavior and measure the impact of their suppression on the model's logits:

| Attention head | Role | Expected IO–S attribution | Expected effect of removal |
| :--- | :--- | :--- | :--- |
| **L10H7** | Negative Name-Mover | Negative | Improves IO (target) prediction by removing inhibition |
| **L11H10** | Negative Name-Mover | Negative | Improves IO (target) prediction by removing inhibition |

---

## Unveiling the Mechanism: Direct Vocabulary Projection
To understand *exactly* what these heads write to the residual stream, we performed **Direct Vocabulary Projection** (projecting the raw head output vectors $z W_O$ directly onto the unembedding matrix $W_U$, scaled by the final LayerNorm).

For our prompt: *"When Bob and David went to the store, David gave a book to..."*
* **Target Indirect Object (IO):** Bob
* **Subject (S):** David

Here is the empirical proof of what these heads are doing:

### 1. L10H7 is a Highly Targeted Suppressor
* **Top 10 Suppressed Tokens:** `' Bob'` (-2.98), `'Bob'` (-2.97), `' bob'` (-2.71)
* **Top 10 Promoted Tokens:** Unrelated non-name strings (e.g., `' Spectrum'`, `' Sands'`).

### 2. L11H10 Acts as a Secondary Inhibitory Layer
* **Top 10 Suppressed Tokens:** `' Bob'` (-1.42), `'Bob'` (-1.37), `' bob'` (-1.01)
* **Top 10 Promoted Tokens:** Unrelated gibberish/symbols.

### The Critical Takeaway
This directly proves that **negative name-mover heads are not proposing alternative names; they act as explicit, highly-targeted target suppressors**. Their entire computational role is to locate the target Indirect Object and write a vector that subtracts logit weight from its identity.

---

## Why This Matters for Mechanistic Interpretability

1. **Redundancy and Fine-Tuning**
   Why does the model have multiple negative heads (both L10H7 and L11H10) suppressing the same target? This suggests a layered error-correcting or calibration network designed to keep the model's confidence in check.

2. **Targeted Interventions**
   The extreme precision of the suppression (specifically targeting `' Bob'`, `'Bob'`, and `' bob'`) indicates that we can manipulate model behaviors, factual associations, or biases directly by targeting these specific inhibitory pathways.
