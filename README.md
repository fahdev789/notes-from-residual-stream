# Under the Hood of Gemma-2: Interpretability Notes on Constrained Hardware

A candid technical and reflective series documenting mechanistic interpretability experiments on **Gemma-2-2B**—covering both the engineering workarounds for Grouped-Query Attention (GQA) and the mental game of debugging stubborn research setups.

## Series Index
- **Part 1:** [Mapping the Dark: What Happens Between a Broken Cell and a Working Experiment](./posts/01-mapping-the-dark.md) *(Published)*
- **Part 2:** Unpacking 4-Bit Weights for TransformerLens *(Coming next)*
- **Part 3:** Do Induction Heads Survive Grouped-Query Attention? *(In progress)*
- **Part 4:** **Attention-Pattern Analysis:** Which Tokens Does a Head Read? *(Evidence about information routing)*

## Notebooks
- `Attention-Heads-Similarity.ipynb` — Induction head detection across layers in `gemma-2-2b`.
