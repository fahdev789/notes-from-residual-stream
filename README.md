# How does Gemma-2 looks to the precedence tokens from the final token?

Hey, this repo is the starting of my Research on Gemma-2 for its internal representations on the prompts. For example, "The Effiel Tower is located in the city of" see the final token `of` how does it work when Gemma-2 distribute its attention weights to other tokens. Let's look at it as `[2, 651, 10300, 39912, 10769, 376, 5634, 575, 573, 3192, 576]` here `576` is the final token, the goal is not merely what we will get the output but also how does the output is constructing. As if you can closely look `576` it is sitting somewhere in the activation space of the model, you can consider the numbers are sub-species at different locations in residual stream.

Have a look the attention weights of

### 📊 Top Attention Heads from the Final Token ('of')

| Target Token | Rank 1 Head (Weight) | Rank 2 Head (Weight) | Rank 3 Head (Weight) |
| :--- | :--- | :--- | :--- |
| **[BOS]** | Head 0 (0.8079) | Head 3 (0.7634) | Head 1 (0.6926) |
| **The** | Head 4 (0.0120) | Head 5 (0.0115) | Head 0 (0.0083) |
| **Eiffel** | Head 5 (0.0392) | Head 4 (0.0231) | Head 2 (0.0217) |
| **Tower** | Head 5 (0.0555) | Head 2 (0.0349) | Head 4 (0.0341) |
| **is** | Head 5 (0.0438) | Head 2 (0.0171) | Head 3 (0.0091) |
| **located** | Head 5 (0.0385) | Head 6 (0.0382) | Head 4 (0.0166) |
| **in** | Head 4 (0.2650) | Head 2 (0.1487) | Head 6 (0.0602) |
| **the** | Head 6 (0.0772) | Head 0 (0.0461) | Head 2 (0.0453) |
| **city** | Head 6 (0.1227) | Head 3 (0.0931) | Head 1 (0.0485) |
| **of** | Head 7 (0.8086) | Head 6 (0.4355) | Head 5 (0.2735) |


#### The Subject Router / Entity Collector (Head 5)
* **What we observed:** Head 5 focuses heavily on the subjects of our prompt: `'Eiffel'` (Weight: **0.0392**) and `'Tower'` (Weight: **0.0555**).
* **The Mechanism:** This head acts as an **information gatherer**, retrieving the key entities from earlier in the sentence and packing their semantic representations into the current token's state so the model remembers "what" the subject of the sentence is.


---
### Contextual and Information Comparison from Layer 26 `Gemma2-Head5-Entity_Collector.ipynb`

**Analyzing Head 4 vs Head 5**

Here, the comparison is to demonstration of what exactly these 2 heads read from the final token position. To show this, *we will inspect Final Layer 25 in Python Indexing.*

#### Minimal-pair prompts: identical main entity ("Eiffel Tower"), different context

`prompt_a = "Built for the 1889 World's Fair, the Eiffel Tower is made of"`

`prompt_b = "Lit up with golden sparkles at night, the Eiffel Tower is a symbol of"`

![Layer 25 Contextual Ambuigity](./images/Contextual-Ambuigity.png)



### 🔬 Observation: Head 5 Ablation & "Negative" Head Influence

During our ablation test of **Head 5**, we observed a highly interesting result:

| Prompt | Target Token | Clean Probability | Ablated H5 Probability | Change |
| :--- | :--- | :---: | :---: | :---: |
| **Prompt A (made of...)** | `' iron'` | **44.2%** | **45.6%** | **+1.4%** 📈 |
| **Prompt B (symbol of...)** | `' Paris'` | **42.8%** | **45.1%** | **+2.3%** 📈 |

#### Why does ablating a head *improve* performance?
1. **Negative Heads / Suppressors**: In transformers, not all attention heads are cooperatively driving the model toward the target logit. Some heads function to damp down confident predictions or maintain balance/entropy in the vocabulary projection. When we ablate them, we remove this damping constraint.
2. **Information Sinks and Dilution**: Because Head 5 mainly routes its attention to the start-of-sequence token (`<bos>`), it might be pulling representation energy out of the active context into a "null space". Removing it allows other cooperative semantic heads to dominate the final attention mixing, thus boosting the targeted logits.
---

#### Google Colab [Head 5 Exploration](https://colab.research.google.com/drive/1PlGvD8DaACbpR-o4_1xmabshZwuWqBL4?usp=sharing)

![Head 5 working](./images/supression-comparison-H5.png)

### 🔍 Side-by-Side Breakdown

### 1. Left Graph: Change in Target Token Probability ($\text{Ablated} - \text{Clean}$)

* **What it tests:** Does removing Head 5 make the model *more* confident in the right answer?
* **The evidence:** For 5 out of the 8 prompts (green bars: `P1`, `P3`, `P4`, `P5`, `P6`), removing Head 5 **increases** the probability of the target token (up to nearly `+0.06` on `P1`). This is classic suppressor behavior—when active, Head 5 is actively pushing down the logit/probability of the correct token.
* **The exceptions:** On `P2`, `P7`, and `P8` (red bars), ablating it actually slightly *decreases* target probability, meaning it wasn't suppressing the target there (or was slightly helping).


### 2. Right Graph: Change in Vocabulary Entropy ($\text{Ablated} - \text{Clean}$)

* **What it tests:** Does removing Head 5 make the model's output distribution sharper (less uncertain)?
* **The evidence:** On the exact same 5 prompts (blue bars: `P1`, `P3`, `P4`, `P5`, `P6`), removing Head 5 causes a **drop in entropy** (down to `-0.14` on `P5`). Suppressor heads often act by injecting noise or boosting alternative tokens to flatten the distribution; removing that suppression makes the model much more decisive.
* **The exceptions:** `P7` and `P8` show an increase in entropy (red bars), mirroring the left graph where Head 5's removal hurt performance.

---

### 💡 Conclusion

The dual-metric comparison **supports the hypothesis** that Head 5 acts as a context-dependent suppressor head—specifically dampening target token confidence and increasing output uncertainty on prompts `P1` and `P3`–`P6`.


---
## Notebooks
- `Gemma-2_Research.ipynb` — General way of looking with single prompt.
- `Gemma2-Head5-Entity_Collector.ipynb` - See specifically the Head 5 to response of Final Token
