# Why Removing an Attention Head Made Gemma Smarter: A Mechanistic Deep Dive into Layer 26

---

## 1. Introduction

When we talk about how Large Language Models (LLMs) work, we often rely on high-level metaphors: *"the model attends to the subject,"* or *"context flows forward."* While useful for intuition, these abstractions hide the exact mechanical circuitry executing inside the forward pass.

To move past high-level hand-waving, we opened up **Gemma-2-2B**—Google’s 26-layer, 2-billion-parameter open model—and inspected its very last layer (**Layer 26**, zero-indexed as `model.layers[25]`).

Our experimental setup centres on a classic factual recall prompt:

```text
"The Eiffel Tower is located in the city of"  ──▶  "Paris"
```

By extracting the attention matrices and residual stream activations on the final token (`"of"`), we wanted to trace the exact division of labour right before the model projects its hidden state into vocabulary logits. What we found was a highly specialised micro-ecosystem of attention heads—and a surprising anomaly where deleting a seemingly helpful head actually made the model *more* confident in the right answer.

---

## 2. Characterising the Key Attention Players (The Discovery Phase)

Gemma-2-2B uses Grouped-Query Attention (GQA) with **8 query heads** per layer. By inspecting the attention weights originating from the final token (`"of"`) across all 8 heads in Layer 25, we discovered that the heads cleanly partition into four distinct functional roles:

* **The Attention Sinks (Heads 0, 1, 3):** These heads route massive amounts of attention—between **69% and 81%**—all the way back to the `<bos>` (beginning-of-sequence) token. Because softmax forces attention weights to sum to 1, heads without an active semantic query in the current context need somewhere "safe" to dump their attention mass without corrupting the residual stream. The `<bos>` token acts as a neutral holding register.
* **The Subject/Entity Router (Head 5):** Unlike the sink heads, Head 5 reaches back into the prompt to gather core entity information, dedicating **3.9%** of its attention to `"Eiffel"` and **5.5%** to `"Tower"`.
* **The Preposition/Structural Bridge (Head 4):** Head 4 ignores the distant proper nouns and focuses **26.5%** of its attention on the earlier preposition `"in"`. It acts as a local syntactical bridge, linking the spatial framing (`"located in"`) to the final prepositional phrase (`"city of"`).
* **The Local Context Anchor (Head 6):** Focusing **12.3%** on `"city"`, Head 6 keeps the residual stream anchored to the immediate semantic category required for the next token. It ensures the model predicts a municipality rather than a country (`"France"`) or a material (`"iron"`).

---

## 3. The Minimal-Pair Probe (Layer 25 Deep Dive)

To see how this circuit adapts dynamically when the factual query changes, we constructed a minimal-pair probe. Both prompts feature the same subject (`"the Eiffel Tower"`) and end on the exact same token (`"of"`), but require completely different factual completions:

* **Prompt A (Material):** `"Built for the 1889 World's Fair, the Eiffel Tower is made of"` → **`iron`**
* **Prompt B (Symbolism):** `"Lit up with golden sparkles at night, the Eiffel Tower is a symbol of"` → **`Paris`**

![Layer 25 Attention Routing Comparison](./assets/layer_25_head_4_vs_head_5.png)
*Figure 1: Layer 25 token-level attention weights from the final token `"of"` comparing Head 4 and Head 5 across Prompt A (top) and Prompt B (bottom).*

Focusing on **Head 4** (our structural bridge) and **Head 5** (our entity/hybrid router), the comparative token-level distributions reveal how attention shifts dynamically between **Prompt A** and **Prompt B**:

| Prompt | Head | `<bos>` | Entity (`Eiffel` / `Tower`) | Predicate / Modifier | `"of"` (Self) |
| :--- | :--- | :---: | :---: | :--- | :---: |
| **Prompt A** (`"...made of"`) | **Head 4** | ~25.0% | ~3.5% / ~1.0% | `'is'` (~3.5%), `'made'` (~1.0%) | **~62.0%** |
| **Prompt A** (`"...made of"`) | **Head 5** | **~53.5%** | ~4.0% / ~3.5% | `'is'` (~5.5%), `'made'` (~3.5%) | ~19.5% |
| **Prompt B** (`"...symbol of"`) | **Head 4** | ~27.0% | ~3.3% / ~2.5% | `'is'` (~3.5%), `'a'` (**4.7%**) | **53.7%** |
| **Prompt B** (`"...symbol of"`) | **Head 5** | **62.4%** | ~1.0% / ~2.5% | `'symbol'` (**5.1%**), `'is'` (~1.8%) | 18.3% |

Across both prompts, **Head 4** acts as a local syntactic anchor—locking over half its attention onto `'of'` (**~62.0%** in Prompt A; **53.7%** in Prompt B) while adjusting to immediate grammatical modifiers (picking up `'a'` at **4.7%** in Prompt B).

Meanwhile, **Head 5** tracks the semantic payload (`'is'`, `'made'`, `'Eiffel'`, `'Tower'` in Prompt A; `'symbol'` at **5.1%** in Prompt B) while routing **53.5% to 62.4%** of its attention mass back into `<bos>`. Notably, when the target shifts from a physical material (`"iron"`) to an abstract association (`"Paris"`), Head 5's `<bos>` sink allocation climbs by nearly 9 percentage points—setting up the exact information-dilution effect we observe when we ablate it.

---

## 4. The Mystery of Head 5 (The "Negative Head" Phenomenon)

If Head 5 is responsible for gathering entity context (`"Eiffel"`, `"Tower"`, `"symbol"`), what happens if we surgically remove it from the network?

To test its causal importance, we performed a zero-ablation experiment. Using a PyTorch `forward_pre_hook` on the attention output projection (`o_proj`) of Layer 25, we zeroed out Head 5's slice of the concatenated head outputs just before it was projected back into the residual stream:

```python
import torch

def ablate_head_5_hook(module, args):
    # args[0] shape: [batch_size, seq_len, num_heads * head_dim]
    hidden_states = args[0].clone()
    head_dim = hidden_states.shape[-1] // 8  # 8 query heads in Gemma-2-2B
    
    # Zero out Head 5 (index 5) across all token positions
    start_idx = 5 * head_dim
    end_idx = 6 * head_dim
    hidden_states[:, :, start_idx:end_idx] = 0.0
    
    return (hidden_states,)

hook_handle = model.model.layers[25].self_attn.o_proj.register_forward_pre_hook(
    ablate_head_5_hook
)
```

We expected the model’s performance to degrade. Instead, **ablating Head 5 improved the model's prediction confidence across both prompts:**

| Experimental Condition | Target Token | Baseline Probability | Head 5 Ablated | Net Delta |
| :--- | :---: | :---: | :---: | :---: |
| **Prompt A** (`"...made of"`) | `"iron"` | 44.2% | **45.6%** | **+1.4%** |
| **Prompt B** (`"...symbol of"`) | `"Paris"` | 42.8% | **45.1%** | **+2.3%** |

> [!IMPORTANT]
> **Why does deleting an attention head make Gemma-2-2B *more* accurate?**
> We can explain this counter-intuitive result through two complementary mechanistic hypotheses:

### Hypothesis 1: Negative / Suppressor Heads
In transformer circuits literature, researchers have identified "negative" or "suppressor" heads—components that actively write vectors into the residual stream that oppose the top predicted logits. Rather than being a bug, these heads often act as **calibrated safety valves**. During pre-training, cross-entropy loss heavily penalises overconfident wrong answers. Suppressor heads help keep output distribution entropy healthy by dampening dominant predictions. When we ablate Head 5, we release that brake, allowing the primary prediction's logit to surge.

### Hypothesis 2: Information Dilution via Attention Sinks
Look back at Head 5's attention distribution in Prompt B: **62.4% of its attention is routed to `<bos>`**. Every attention head writes a weighted sum of value vectors back into the shared residual stream. Because Head 5 spends most of its budget attending to a semantically empty sink token while maintaining a non-zero output projection, it effectively injects "noise" or neutral sink-vectors into the final representation. Ablating Head 5 stops this dilution, allowing pure semantic heads (like Head 4 and Head 6) to dominate the final unembedding projection cleanly.

---

## 5. Conclusion & Key Takeaways

Peeling back Layer 26 of Gemma-2-2B reveals that even at the very edge of token generation, a transformer is not a monolithic predictor—it is a modular assembly line of specialised workers:

1. **Sink Heads** absorb excess softmax probability mass to keep the residual stream stable.
2. **Syntactic Bridges & Local Anchors** lock down immediate grammatical and categorical constraints (`"in"`, `"city"`, `"of"`).
3. **Suppressor / Hybrid Heads** balance entity routing with entropy regulation, sometimes holding back the model's final confidence.

Mechanistic interpretability gives us the tools to move beyond treating LLMs as inscrutable black boxes. By tracing individual attention heads and running targeted causal ablations, we can pinpoint *why* a model hesitates, *where* factual attributes are routed, and how subtle internal trade-offs govern every token it generates.
