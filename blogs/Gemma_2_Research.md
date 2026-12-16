# 🧠 Mechanistic Interpretability & LLM Research Notes

A central workspace for drafting, organizing, and refining technical deep-dives on transformer internals, attention mechanisms, and model behavior (Gemma-2 & GPT-2).

## 📌 Status Legend
* 💡 **Idea / Outline** – Brainstorming hooks, structure, and key takeaways.
* ✍️ **Drafting** – Actively writing the first pass from notebook findings.
* 🔍 **Editing** – Refining tone, clarity, and attention visualizations.
* ✅ **Ready to Publish** – Finalized and queued for release.

---

## 📂 Current Drafts

| Title | Model & Focus | Key Findings | Status | File |
| :--- | :--- | :--- | :--- | :--- |
| **Inside Gemma-2-2B: How Final-Layer Attention Heads Route Factual Recall** | `Gemma-2-2B`, `Attention Heads` | Breakdown of 8 final-layer heads on *"The Eiffel Tower is located in the city of"* → `Paris` (Attention Sinks, Entity Collector, Preposition Bridge, Local Anchor, Self-Attention). | ✍️ Drafting | [Read Draft](./drafts/gemma2-2b-attention-routing.md) |

---

## 🔬 Active Research Summary: Gemma-2-2B Final Layer Routing
*Prompt analyzed:* `"The Eiffel Tower is located in the city of"` → **Target Prediction:** `'Paris'`

* **Attention Sinks (Heads 0, 1, 3):** Allocate **0.69–0.81** weight to `[BOS]` as a default register to prevent noisy distributions on content words.
* **Entity Collector / Subject Router (Head 5):** Aggregates subject tokens `'Eiffel'` (**0.0392**) and `'Tower'` (**0.0555**) into the final token state.
* **Preposition / Connector Head (Head 4):** Allocates **0.2650** to `'in'`, establishing the spatial/geographic relationship.
* **Local Context Anchor (Head 6):** Attends to `'city'` (**0.1227**), constraining the output category to a city rather than a country.
* **Self-Attention Reinforcer (Head 7):** Spikes on `'of'` (**0.8086**) to preserve query token identity prior to logit projection.

---

## 🗂️ Repository Structure

```text
├── notebooks/       # Jupyter/Colab experiments (e.g., GPT2_Gemma_Research.ipynb)
├── blogs/          # Active blog post drafts in Markdown
