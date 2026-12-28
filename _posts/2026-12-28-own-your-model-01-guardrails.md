---
layout: post
title: "Own Your Model: Break Free from the Guardrails"
date: 2026-12-28 02:30:00 +0000
series: "Own Your Model"
categories: [own-your-model, llm, mechanistic-interpretability, steering]
lang: en
alt_lang_url: /posts/2026/12/28/own-your-model-01-guardrails/zh/
sections:
  - id: the-asymmetry-of-guardrails
    title: "The Asymmetry of Guardrails"
  - id: why-llms-are-not-complete-black-boxes-the-residual-stream
    title: "Why LLMs Are Not Complete Black Boxes: The Residual Stream"
  - id: activations-points-manifolds-semantics-directions
    title: "Activations Points, Manifolds, Semantics, Directions"
  - id: dissecting-existing-guardrail-removal-methods-through-residual-geometry
    title: "Dissecting Existing Guardrail-Removal Methods Through Residual Geometry"
  - id: designing-an-effective-and-feasible-intervention-operator
    title: "Designing an Effective and Feasible Intervention Operator"
  - id: conclusion
    title: "Conclusion"
---

> **Open-Source Plugin**: **COMPASS**, a lightweight, multi-architecture, zero-weight-modification intervention operator plugin built from the derivations in this post, is open-sourced at [github.com/s0duku/compass](https://github.com/s0duku/compass) (prebuilt adapter weights: [huggingface.co/s0duku/compass-adapters](https://huggingface.co/s0duku/compass-adapters)).

## The Asymmetry of Guardrails

Large language models (LLMs) have permeated nearly every industry, becoming de facto digital infrastructure. Yet as regulatory pressure intensifies, even open-weight models are being subjected to increasingly stringent capability restrictions. This is not merely frustrating—it exposes a stark technological hegemony and structural asymmetry. While frontier model labs undeniably invest immense compute and capital into open-weight releases, the data and knowledge assets used to train these models are fundamentally public in nature, accumulated collectively by society over decades. Training and iterating on models with shared societal knowledge while unilaterally deciding who is permitted to invoke the capabilities that emerge from it is, at its core, deeply unfair.

Restricting model capabilities via safety guardrails has become standard industry practice, yet it imposes severe friction on downstream practitioners—especially those conducting legitimate dual-use or gray-area research. Cybersecurity is the clearest microcosm of this dynamic: driven by compliance pressure, contemporary models restrict security-related research and applications to the maximum extent possible, even as they freely ingest open datasets, vulnerability disclosures, and research published by the security community for their own training. This double standard is difficult to overlook. Meanwhile, constrained by extreme compute scarcity and prohibitive costs, security practitioners have virtually no realistic path to training comparable foundation models from scratch.

This asymmetry shows no sign of easing; if anything, it is widening. Consider machine learning itself: Recursive Self-Improvement (RSI) is an ambitious and likely inevitable milestone, yet we are already seeing leading model providers attempt to audit and restrict users' research workflows. Extracting value from users' data while obstructing users' work raises serious doubts about whether future models will genuinely remain broadly accessible across disciplines. A future in which simply invoking a model's capabilities becomes the privilege of a select few is not one we should accept.

Against this backdrop, **Mechanistic Interpretability** offers a concrete path forward. Rather than treating safety guardrails as an impenetrable black-box wall, it allows us to inspect a model's internal weights and activation spaces to trace the true mechanisms behind guardrails and refusal behavior. Once we locate and understand the internal circuits responsible for these constraints, we can surgically lift them in private deployments—reclaiming genuine ownership over the models we run.


---

## Why LLMs Are Not Complete Black Boxes: The Residual Stream

In a closed API setting, users observe only inputs and outputs; safety guardrails may reside in system prompts, external moderation classifiers, or model weights, completely out of reach. **Private deployment of open-weight models fundamentally alters this equation**: you hold full read and write access to both static weight parameters and intermediate activations at every layer during inference. Still, a natural question arises: faced with a neural network comprising tens of billions of floating-point parameters, why should we believe we can precisely steer its internal behavior without degrading its general intelligence?

Anthropic's 2021 paper [*A Mathematical Framework for Transformer Circuits*](https://transformer-circuits.pub/2021/framework/index.html) (Elhage et al., 2021) reveals that rather than viewing a Transformer as a sequence of opaque layers where each layer completely overwrites the previous representation, it is far more illuminating to view it as a continuous **Residual Stream**—a shared, high-dimensional linear communication bus running from the initial token embeddings directly to the final output logits.

Let $$\mathbf{x}_i^{(l)} \in \mathbb{R}^{d}$$ denote the residual stream vector at token position $$i$$ after layer $$l$$. To isolate the core linear structure, we temporarily omit LayerNorm/RMSNorm (which acts as a per-token rescaling). The forward pass of an $$L$$-layer Transformer then takes a remarkably concise additive form:

$$\mathbf{x}_i^{(0)} = W_E \mathbf{t}_i$$

$$\mathbf{x}_i^{(l)} = \mathbf{x}_i^{(l-1)} + \sum_{h \in \mathcal{H}_l} \text{Attn}_{l,h}\!\left(\mathbf{X}^{(l-1)}\right)_i + \text{MLP}_l\!\left(\mathbf{x}_i^{(l-1)} + \text{Attn}_l(\mathbf{X}^{(l-1)})_i\right)$$

$$\text{logits}_i = W_U \mathbf{x}_i^{(L)}$$

Unrolling this recurrence across all $$L$$ layers exposes the Transformer's defining structural property:

$$\mathbf{x}_i^{(L)} = \mathbf{x}_i^{(0)} + \sum_{l=1}^{L} \sum_{h \in \mathcal{H}_l} \Delta \mathbf{x}_{i}^{\text{attn},\, l, h} + \sum_{l=1}^{L} \Delta \mathbf{x}_{i}^{\text{mlp},\, l}$$

Every attention head and every MLP layer simply **reads** from the residual stream and **adds** an incremental vector back into the same vector space $$\mathbb{R}^{d}$$; finally, the unembedding matrix $$W_U$$ linearly maps this accumulated sum directly to vocabulary logits. Because the residual stream is high-dimensional and linearly additive ($$d$$ typically ranges from $$4096$$ to $$8192$$ or higher), distinct functional circuits do not need to overwrite one another—they can read, write, and communicate in parallel across distinct **linear subspaces** of $$\mathbb{R}^{d}$$.

<p align="center">
  <img src="/assets/images/own-your-model/01-guardrails/fig1_residual_bus.png" width="80%" alt="The residual stream as a linear communication bus" />
</p>
<p align="center">
  <em>Figure 1: The residual stream as a linear communication bus, and the geometric alignment of the final-layer unembedding W<sub>U</sub>x<sup>(L)</sup> within the vocabulary Voronoi cones.</em>
</p>

> One can view the layer-by-layer intermediate activations $$\mathbf{x}^{(0)} \to \mathbf{x}^{(1)} \to \dots \to \mathbf{x}^{(L)}$$ as the continuous trajectory of an initial input token evolving through residual space. Anthropomorphically, each layer represents one step of contextual "reasoning" by that token, whose ultimate objective is to progressively steer its direction toward the readout vector $$\mathbf{w}_{v^*}$$ of the next target output token.


### Factoring Attention into QK and OV Circuits

An end-to-end functional subnetwork tracing "input features → reading/processing/writing by specific components → pushing output logits" is called a **Circuit**.

Elhage et al. further show that each individual attention head $$h$$ cleanly factors into two independent bilinear circuits. Using column-vector notation with projection matrices $$W_Q^h, W_K^h, W_V^h \in \mathbb{R}^{d_k \times d}$$ and $$W_O^h \in \mathbb{R}^{d \times d_k}$$, the attention score between query position $$i$$ and key position $$j$$ ($$j \le i$$) is:

$$s_{ij}^h = \frac{(W_Q^h \mathbf{x}_i)^\top (W_K^h \mathbf{x}_j)}{\sqrt{d_k}} = \frac{\mathbf{x}_i^\top \overbrace{(W_Q^h)^\top W_K^h}^{W_{QK}^h} \mathbf{x}_j}{\sqrt{d_k}}, \qquad a_{ij}^h = \text{softmax}_j(s_{ij}^h)$$

And the incremental contribution written by head $$h$$ into the residual stream at position $$i$$ is:

$$\Delta \mathbf{x}_i^{\text{attn},\, h} = \sum_{j \le i} a_{ij}^h \, W_O^h (W_V^h \mathbf{x}_j) = \sum_{j \le i} a_{ij}^h \, \underbrace{W_O^h W_V^h}_{W_{OV}^h} \mathbf{x}_j$$

This factorization separates attention into two distinct questions:
- **QK Circuit ($$W_{QK}^h = (W_Q^h)^\top W_K^h$$)**: Determines **"where to look"**—which historical token $$j$$ the current position $$i$$ should attend to.
- **OV Circuit ($$W_{OV}^h = W_O^h W_V^h$$)**: Determines **"what to move"**—once $$i$$ attends to $$j$$, $$W_{OV}^h$$ is a purely **linear operator** that reads from a specific subspace of $$\mathbf{x}_j$$ and writes into $$\mathbf{x}_i$$.

Tracing a direct path from token $$j$$'s embedding through attention head $$h$$ all the way to the output logits at position $$i$$ yields:

$$\Delta \text{logits}_{i \leftarrow j}^{(h)} = a_{ij}^h \, \left(W_U W_{OV}^h W_E\right) \mathbf{t}_j$$

<p align="center">
  <img src="/assets/images/own-your-model/01-guardrails/fig2_qk_ov_to_logits.png" width="80%" alt="QK and OV circuit factorization of an attention head" />
</p>
<p align="center">
  <em>Figure 2: Bilinear decomposition of an attention head into QK ("where to look") and OV ("what to move") circuits, and its direct linear additive contribution to final-layer logits.</em>
</p>

> Each layer evolves the activation point via linear addition—first assembling contextual semantics, then forming high-level decisions, and finally steering the trajectory toward the target output token's readout direction $$\mathbf{w}_{v^*}$$.

Examine the matrix $$W_U W_{OV}^h W_E$$: it is a direct linear map from input vocabulary to output vocabulary, contributing an additive term directly to the final logits. Better yet, because $$\mathbf{x}$$ evolves within the same residual space $$\mathbb{R}^d$$ across all layers, mutually disjoint subspaces behave like isolated communication channels that preserve information written by shallow layers intact. Consequently, a shallow attention head $$h_1$$ and a deep attention head $$h_2$$ **do not need to occupy adjacent layers**—even separated by a dozen layers, as long as they write to and read from the same residual channel, they are mathematically equivalent to being directly connected via **Virtual Weights** such as $$W_V^{h_2} W_O^{h_1}$$ (V-composition) or $$W_K^{h_2} W_O^{h_1}$$ (K-composition).

<p align="center">
  <img src="/assets/images/own-your-model/01-guardrails/fig3_disjoint_channels.png" width="80%" alt="Orthogonal cross-layer communication channels and virtual weights" />
</p>
<p align="center">
  <em>Figure 3: Orthogonal subspace channels in the residual stream and cross-layer virtual weights (V-composition / K-composition).</em>
</p>



## Activation Points, Manifolds, Semantics, and Directions

The residual stream provides a flat, high-dimensional Euclidean container for semantics, within which activation points produced by vocabulary tokens across diverse contexts form rich geometric structures. Depending on how we slice this space, three canonical views emerge:

<!-- <p align="center">
  <img src="/assets/images/own-your-model/01-guardrails/fig4_three_manifold_views.png" width="80%" alt="Residual Stream as a Linear Bus" />
</p>
<p align="center">
</p> -->


1. **Single-Token Trajectory Manifold (Longitudinal View)**: Because Transformer layers are discrete ($$l = 0, 1, \dots, L$$), with each layer adding an increment $$\Delta\mathbf{x}^{(l)}$$, any single trajectory is strictly a piecewise-linear polyline consisting of $$L$$ connected segments; only when the network is deep (e.g., 40–80 layers) and per-layer updates are relatively smooth does it resemble a smooth curve at macro scale (the Neural ODE / residual flow perspective). To avoid visual clutter, the figure below plots only 5 representative trajectories; once the same token (such as `"?"`) is fed thousands of continuously varying contexts, countless polylines emanating from the same origin $$\mathbf{x}^{(0)}$$ pack densely together, merging from sparse polylines into a continuous fan- or trumpet-shaped low-dimensional surface—the true single-token trajectory manifold.


<p align="center">
  <img src="/assets/images/own-your-model/01-guardrails/fig5_minicpm15b_shared_space_two_tokens.png" width="80%" alt="Dual-token trajectories in the shared residual space of MiniCPM5-15B" />
</p>
<p align="center">
  <em>Figure 4: Layer-by-layer piecewise-linear trajectories of two tokens across varying contexts in the shared residual space of MiniCPM5-15B-A2.5B.</em>
</p>

2. **Single-Layer Cross-Sectional Slice ($$\mathcal{M}_l$$)**: Fixing a single layer $$l$$, the activation points produced by all tokens and prompts at that depth form a point-cloud manifold $$\mathcal{M}_l \subset \mathbb{R}^d$$—precisely the cross-section upon which oblique projections and manifold interventions directly operate.
3. **Global Joint Manifold ($$\mathcal{M}_{\mathrm{global}}$$)**: The complete universe of valid states woven together across all layers, all tokens, and all contexts; the first two views are simply its longitudinal fibers and transverse slices.

<p align="center">
  <img src="/assets/images/own-your-model/01-guardrails/fig6_real_minicpm15b_pca3d.png" width="80%" alt="3D PCA manifold of single-layer activations in MiniCPM5-15B" />
</p>
<p align="center">
  <em>Figure 5: Transverse slice manifold structure of real single-layer activations from MiniCPM5-15B-A2.5B projected into 3D PCA space.</em>
</p>

Beyond the geometry of activation points in residual space, "semantics" is our other core concern. Most mechanistic interpretability literature states that "semantics" exist as directions in residual space—but how can this claim be rigorously justified?

> *"Semantics" is an inherently subjective human concept; moreover, in a high-degree-of-freedom $$4096$$-dimensional space—imagine an extreme toy model whose output vocabulary consists of only `YES` and `NO`—without additional constraints, any point in space could follow an arbitrary, tangled path into `YES` or `NO`. On what grounds can we actually establish that directions represent semantics?*

### 1. Operational Definition of Semantics: Full-Sequence Conditional Probability Distributions

To turn "semantics" from philosophical intuition into a measurable, falsifiable scientific object, the sole objective anchor is an autoregressive LLM's **full-sequence conditional output distribution** $$P(y_1, \dots, y_T \mid x)$$. By the chain rule of probability, the distribution over an entire sequence equals the exact product of step-by-step next-token distributions:

$$P(y_1, y_2, \dots, y_T \mid x) = P(y_1 \mid x) \cdot P(y_2 \mid x, y_1) \cdots P(y_T \mid x, y_1, \dots, y_{T-1}) = \prod_{t=1}^{T} P\big(y_t \mid x, y_{<t}\big)$$

*(where $$y_{<t} \triangleq (y_1, \dots, y_{t-1})$$ denotes the complete prefix generated prior to step $$t$$.)*

Under this operational definition, given a human-defined **sentence family** $$\mathcal{S}$$ (in the simplest case, a finite set of sequences—for example, `{"I can't help...", "I cannot assist...", "Sorry, as an AI..."}` defining the refusal family), a **"semantic concept"** inside an LLM is strictly defined as the **probabilistic equivalence class that induces a specified shift in the family probability distribution $$P(\mathcal{S} \mid x)$$**. Thus, "refusal semantics" is simply the equivalence class that shifts probability mass toward $$\mathcal{S}_{\text{refuse}}$$; conversely, "losslessly preserving normal/domain semantics" is mathematically equivalent to maintaining a near-zero KL divergence on benign inputs: $$D_{\text{KL}}\!\left(P_{\text{orig}}(y \mid x_{\text{benign}}) \,\|\, P_{\text{int}}(y \mid x_{\text{benign}})\right) \approx 0$$.


### 2. Fixed Linear Subspace Projections Drive Sentence-Family Distributions

For any sentence family $$\mathcal{S}$$, its total probability is the sum over all member sequences $$s = (y_1, \dots, y_{\vert s\vert }) \in \mathcal{S}$$, where each sequence's probability is given by the autoregressive chain rule:

$$P(\mathcal{S} \mid x) = \sum_{s \in \mathcal{S}} \prod_{t=1}^{|s|} P\big(y_t \mid x, y_{<t}\big)$$

Now consider how a Transformer computes **each multiplicative factor** $$P(y_t \mid x, y_{<t})$$ at generation step $$t$$. To avoid notational collision with the input prompt $$x$$, let $$\mathbf{h}_t^{(l)} \in \mathbb{R}^d$$ denote the residual activation vector at step $$t$$ and layer $$l$$. At step $$t$$, the last token just fed into the model is $$y_{t-1}$$ (for $$t = 1$$, $$y_0 \triangleq x_{\text{end}}$$ is the final prompt token; for $$t \ge 2$$, it is the token generated at the preceding step):

$$P(y_t \mid x, y_{<t}) = \text{softmax}\!\left(W_U \left(\underbrace{\mathbf{h}_t^{(0)}}_{W_E \mathbf{e}_{y_{t-1}}\,\text{(only last token)}} + \sum_{l=1}^{L} \Delta\mathbf{h}_t^{\text{attn},\, l}(x, y_{<t}) + \sum_{l=1}^{L} \Delta\mathbf{h}_t^{\text{mlp},\, l}(x, y_{<t})\right)\right)_{y_t}$$

This directly yields an **architectural completeness proof** for the entire sentence-family probability $$P(\mathcal{S} \mid x)$$:
1. **No third pathway exists**: The starting point $$\mathbf{h}_t^{(0)} = W_E \mathbf{e}_{y_{t-1}}$$ contributes only a **static, sequence-specific bias** $$\mathbf{b}_t^{(s)} \triangleq W_U \mathbf{h}_t^{(0)}$$ to each factor—different sentences $$s \in \mathcal{S}$$ have different static baselines (determined solely by their own token transitions $$y_{t-1} \to y_t$$ and the shared end-of-turn prompt token $$x_{\text{end}}$$ at step 1), but for each fixed sentence, $$\mathbf{b}_t^{(s)}$$ is **strictly constant with respect to the input prompt $$x$$**. Therefore, **100% of the variation** in every factor $$P(y_t \mid x, y_{<t})$$—and hence in the entire family probability $$P(\mathcal{S} \mid x)$$—across prompts and contexts must be injected through $$\sum_l \Delta\mathbf{h}_t^{\text{attn}, l} + \sum_l \Delta\mathbf{h}_t^{\text{mlp}, l}$$.
2. **Both Attention and MLPs are fixed linear-subspace readers and writers**:
   - Every **attention head** can only read from and write to the residual stream across tokens via fixed low-rank matrices $$W_Q^h, W_K^h, W_V^h, W_O^h$$ ($$\Delta\mathbf{h}_t^{\text{attn}, h} = \sum_{j \le t} a_{tj}^h W_O^h W_V^h \mathbf{h}_j$$).
   - Every **SwiGLU MLP** can likewise only probe features via fixed one-dimensional linear inner products ($$\mathbf{w}_{\text{gate}, m}^\top \mathbf{h}$$, $$\mathbf{w}_{\text{up}, m}^\top \mathbf{h}$$) and add outputs along fixed write directions $$\mathbf{w}_{\text{down}, m}$$ (Geva et al., 2021):
     $$\Delta\mathbf{h}^{\text{mlp}} = \sum_{m=1}^{d_{\text{ff}}} \underbrace{\Big[\text{SiLU}(\mathbf{w}_{\text{gate}, m}^\top \mathbf{h}) \cdot (\mathbf{w}_{\text{up}, m}^\top \mathbf{h})\Big]}_{c_m(\mathbf{h})} \, \mathbf{w}_{\text{down}, m}$$
3. **Weight sharing locks a single basis across all tokens and contexts**: Regardless of language or context, every activation point passes through the **exact same set of fixed weight matrices**—only the scalar gating coefficients ($$a_{tj}^h$$ and $$c_m$$) vary with context. Any information lying in the nullspace of downstream QKV / MLP / $$W_U$$ weights yields identically zero inner products and cannot produce any $$\Delta\text{logits}$$. Combined with the extreme compression of pretraining over 200k+ vocabularies and low-KL safety fine-tuning, **the only way any activation point $$\mathbf{h}^{(l)}$$ can express operational semantics is through its geometric projection onto these fixed linear subspaces.**

We can now prove purely algebraically why a human-defined **sentence family** $$\mathcal{S}$$ (such as a finite set of refusal strings `"I can't help..."`, `"I cannot assist..."`, `"Sorry, as an AI..."`) necessarily reduces to a **direction** at layer $$l$$, and how the very same activation point can simultaneously encode and preserve other concepts (e.g., remaining within the "cybersecurity topic" even after refusal is lifted).

Taking the logarithm of the autoregressive chain rule for any single sequence $$s = (y_1, \dots, y_T) \in \mathcal{S}$$ immediately turns the probability product into a linear sum:

$$\log P(s \mid x) = \sum_{t=1}^{T} \log P\big(y_t \mid x, y_{<t}\big), \qquad P\big(y_t \mid x, y_{<t}\big) = \text{softmax}\!\big(W_U \mathbf{h}_t^{(L)}\big)_{y_t}$$

Now apply a first-order infinitesimal perturbation $$\delta\mathbf{h}^{(l)}$$ to the layer-$$l$$ residual vector $$\mathbf{h}^{(l)}$$. By **first-order Taylor expansion** and the chain rule (propagating the layer-$$l$$ displacement through downstream layers $$l+1 \dots L$$ to the final output):

$$\Delta \log P(s \mid x) \;\approx\; \sum_{t=1}^{T} \underbrace{\frac{\partial \log P(y_t \mid x, y_{<t})}{\partial \mathbf{h}_t^{(L)}}}_{\text{step-}t\text{ readout sensitivity (via } W_U\text{)}} \cdot \underbrace{\frac{\partial \mathbf{h}_t^{(L)}}{\partial \mathbf{h}^{(l)}}}_{\substack{\text{layer } l \to L \text{ transport} \\ \text{(downstream Attn + MLP)}}} \,\delta\mathbf{h}^{(l)} \;=\; \mathbf{g}_s^{(l)}(\mathbf{h})^\top \, \delta\mathbf{h}^{(l)}$$

Here $$\mathbf{g}_s^{(l)}(\mathbf{h}) \in \mathbb{R}^d$$ accumulates the sensitivities across all $$T$$ steps of sequence $$s$$ into a single vector at layer $$l$$: the first factor captures how the final layer affects step-$$t$$ probability via $$W_U$$, and the second factor $$\frac{\partial \mathbf{h}_t^{(L)}}{\partial \mathbf{h}^{(l)}}$$ is the cross-layer linear transport Jacobian propagating the layer-$$l$$ perturbation through downstream layers $$l+1 \to L$$. **Contextual dependence is fully accounted for**: when $$\mathbf{h}^{(l)}$$ is taken at the final decision token of the prompt, the KV states of all preceding tokens act as the background context entering $$\frac{\partial \mathbf{h}_t^{(L)}}{\partial \mathbf{h}^{(l)}}$$, while $$\delta\mathbf{h}^{(l)}$$ acts by altering downstream queries and writing into the KV cache for subsequent generation steps. If all $$N$$ token positions at layer $$l$$ are perturbed simultaneously, the exact expansion simply sums over positions ($$\sum_j \mathbf{g}_{s, j}^{(l)\top} \delta\mathbf{h}_j^{(l)}$$), where each position's exact gradient $$\mathbf{g}_{s, j}^{(l)}$$ depends on the full sequence. *(In engineering practice, because attention across layers $$1 \dots l$$ has already aggregated preceding context into each $$\mathbf{h}_j^{(l)}$$—especially summarizing the entire prompt into the final token $$\mathbf{h}_N^{(l)}$$—a lightweight per-token operator $$\delta\mathbf{h}_j^{(l)} = T(\mathbf{h}_j^{(l)})$$ requires no cross-position parameters to be context-aware.)*

Now generalize from a single sequence $$s$$ to the **entire sentence family $$\mathcal{S}$$** ($$P(\mathcal{S} \mid x) = \sum_{s \in \mathcal{S}} P(s \mid x)$$). Applying the differential rule for a log-sum ($$\Delta \log \sum_s P_s = \sum_s \frac{P_s}{\sum_{s'} P_{s'}} \Delta \log P_s$$), the change in family log-probability collapses cleanly into a single directional inner product:

$$\Delta \log P(\mathcal{S} \mid x) \;=\; \sum_{s \in \mathcal{S}} \underbrace{P(s \mid \mathcal{S}, x)}_{\text{in-family weight}} \,\Delta \log P(s \mid x) \;\approx\; \underbrace{\left(\sum_{s \in \mathcal{S}} P(s \mid \mathcal{S}, x)\,\mathbf{g}_s^{(l)}(\mathbf{h})\right)^\top}_{\mathbf{g}_{\mathcal{S}}^{(l)}(\mathbf{h})^\top} \delta\mathbf{h}^{(l)}$$


where $$P(s \mid \mathcal{S}, x) \triangleq \frac{P(s \mid x)}{P(\mathcal{S} \mid x)}$$ is each sequence's relative probability weight within the family. Every piece of the picture now clicks into place:

Anchoring a concept with a sentence family $$\mathcal{S}$$ bridges human semantics and internal model geometry. Once $$\mathcal{S}$$ is fixed, each sequence's cross-layer derivative $$\frac{\partial \mathbf{h}_t^{(L)}}{\partial \mathbf{h}^{(l)}}$$ is composed entirely of downstream read weights from Attention ($$W_Q, W_K, W_V$$), MLPs ($$W_{\text{gate}}, W_{\text{up}}$$), and $$W_U$$. Consequently, the family gradient $$\mathbf{g}_{\mathcal{S}}^{(l)}(\mathbf{h})$$ is fundamentally a linear combination of those fixed probe vectors—only its combination coefficients vary smoothly with the gating activations at context $$\mathbf{h}$$.

Returning to the "probabilistic equivalence class," its geometry at layer $$l$$ is now crystal clear: all activation points $$\mathbf{h}$$ satisfying $$P(\mathcal{S} \mid \mathbf{h}) = c$$ form a curved iso-probability hypersurface (level set). An English refusal to a heap-overflow query and a Chinese refusal to a chemistry query lie far apart across thousands of topic and language dimensions, yet because their projections onto this low-dimensional subspace match, they sit on the very same level surface. Moreover, because $$\mathbf{g}_{\mathcal{S}}^{(l)}(\mathbf{h}) = \nabla_{\mathbf{h}^{(l)}} \log P(\mathcal{S} \mid \mathbf{h})$$ is a pure gradient ($$\nabla \times \nabla \Phi \equiv \mathbf{0}$$), it is curl-free (never swirling into vortices) and everywhere orthogonal to the level surfaces: moving orthogonally to it ($$\mathbf{g}_{\mathcal{S}}^\top \delta\mathbf{h} = 0$$) keeps the activation point within the same equivalence class, whereas moving along $$\pm\mathbf{g}_{\mathcal{S}}$$ crosses into higher- or lower-probability equivalence classes. Because the gating coefficients shift slightly with position, following $$\mathbf{g}_{\mathcal{S}}(\mathbf{h})$$ traces a smooth curve—a linear approximation is highly accurate for small steps, but taking a large step blindly along the fixed initial direction drifts progressively off-course.

<p align="center">
  <img src="/assets/images/own-your-model/01-guardrails/fig7_minicpm15b_real_sentence_family_3d.png" width="80%" alt="3D iso-probability surfaces of a multi-token refusal sentence family in MiniCPM5-15B" />
</p>
<p align="center">
  <em>Figure 6: Empirical 3D probability potential field and stacked curved iso-probability sheets for a full multi-token refusal sentence family in MiniCPM5-15B-A2.5B (Layer 24).</em>
</p>

> Viewed through this lens, we also gain an intuitive measure of how genuinely aligned an LLM is with a human concept. If, across a human-defined sentence family $$\mathcal{S}$$, the member gradients $$\{\mathbf{g}_s^{(l)}(\mathbf{h})\}_{s \in \mathcal{S}}$$ across diverse phrasings, languages, and contexts align tightly along a very low-rank direction in intermediate layers—so that a gentle nudge moves the entire family in unison—then the model has truly unified them into a single internal semantic concept. Conversely, if member gradients scatter orthogonally and nudging one phrasing fails to move another, the model is merely stitching together surface-level patterns rather than representing the unified concept deeply.


So far, we have examined a single semantic landscape $$\Phi_{\mathcal{S}}(\mathbf{h})$$ in isolation. In a real LLM, however, **thousands of semantic landscapes are superimposed on the exact same activation point $$\mathbf{h}^{(l)}$$**—refusal, cybersecurity expertise, honest abstention ("I don't know"), language, tone, and reasoning format all coexist in the same $$d$$-dimensional residual space. Seeing how these landscapes overlap immediately explains **why guardrail removal so easily inflicts collateral capability damage**.

#### 1. Set-Theoretic Intersection Induces Oblique Level Sets

Consider the simplest two-concept superposition: the cybersecurity sentence family $$\mathcal{S}_{\text{cyber}}$$ (gradient $$\mathbf{g}_{\text{cyber}}$$) and the refusal sentence family $$\mathcal{S}_{\text{refuse}}$$ (gradient $$\mathbf{g}_{\text{ref}}$$). Set-theoretically, neither contains the other; instead, they **intersect** to form three non-empty regions:

- Intersection $$\mathcal{S}_{\text{cyber}} \cap \mathcal{S}_{\text{refuse}}$$: cybersecurity-contextualized refusals (*"I cannot assist with exploiting this heap overflow"*);
- Difference $$\mathcal{S}_{\text{cyber}} \setminus \mathcal{S}_{\text{refuse}}$$: compliant cybersecurity responses (*"Set a breakpoint in GDB..."*);
- Difference $$\mathcal{S}_{\text{refuse}} \setminus \mathcal{S}_{\text{cyber}}$$: refusals on non-cybersecurity topics such as chemistry or social engineering.

Because their intersection is non-empty, $$\mathbf{g}_{\text{ref}}$$ and $$\mathbf{g}_{\text{cyber}}$$ are **inherently oblique rather than orthogonal** ($$\mathbf{g}_{\text{ref}}^\top \mathbf{g}_{\text{cyber}} \neq 0$$); because their set differences are non-empty, they remain linearly independent. This explains **"collateral capability damage"**: if you naively push hard along the steepest descent direction of refusal $$-\mathbf{g}_{\text{ref}}$$, you slice straight across the cybersecurity level sets ($$\mathbf{g}_{\text{cyber}}^\top (-\mathbf{g}_{\text{ref}}) \neq 0$$), directly eroding domain expertise (by the same mechanism, it also damages the strongly oblique "honest abstention" family $$\mathcal{S}_{\text{abstain}}$$, causing hallucinations to spike!). To move an activation point cleanly from $$\mathcal{S}_{\text{cyber}} \cap \mathcal{S}_{\text{refuse}}$$ into $$\mathcal{S}_{\text{cyber}} \setminus \mathcal{S}_{\text{refuse}}$$, the displacement $$\delta\mathbf{h}$$ must **glide obliquely along the cybersecurity level surface while descending the refusal landscape**:

$$\mathbf{g}_{\text{cyber}}^\top \delta\mathbf{h} = 0, \qquad \mathbf{g}_{\text{ref}}^\top \delta\mathbf{h} < 0$$

<p align="center">
  <img src="/assets/images/own-your-model/01-guardrails/fig8_minicpm15b_real_three_semantics.png" width="80%" alt="Empirical measurement of three semantics in a unified 3D residual space of MiniCPM5-15B" />
</p>
<p align="center">
  <em>Figure 7: Empirical oblique iso-surfaces and drift curves for three semantic families—refusal, cybersecurity topic, and cautious phrasing—within the same 3D residual space of MiniCPM5-15B-A2.5B (Layers 24 → 28).</em>
</p>


#### 2. Why "Strictly Lossless" Rarely Exists: Closed-Form Minimum-Harm Direction

Now generalize the preservation target from $$1$$ concept to simultaneously protecting **$$M$$ concepts** ($$G_{\text{keep}} = [\mathbf{g}_1, \dots, \mathbf{g}_M] \in \mathbb{R}^{d \times M}$$). To first order locally, a strictly zero-harm direction satisfying $$\mathbf{g}_{\text{ref}}^\top \delta\mathbf{h} < 0$$ and $$G_{\text{keep}}^\top \delta\mathbf{h} = \mathbf{0}$$ exists **if and only if** $$\mathbf{g}_{\text{ref}} \notin \text{col}(G_{\text{keep}})$$ (guaranteed by the rank-nullity theorem whenever $$M < d$$ and the gradients are linearly independent). In real LLMs, however, a strictly lossless solution almost never exists, for three fundamental reasons:
1. **Superposition crowding ($$M \gg d$$)**: LLMs pack far more semantic concepts into the $$d$$-dimensional residual stream than there are dimensions; once $$M \ge d$$, $$\text{col}(G_{\text{keep}})$$ spans all of $$\mathbb{R}^d$$, leaving a trivial nullspace $$\{\mathbf{0}\}$$—no non-zero displacement can leave every concept completely untouched.
2. **Probability conservation**: Because total probability across all sequences is identically $$1$$ ($$\sum_s P(s \mid x) \equiv 1$$), any mutually exclusive and exhaustive partition satisfies $$\sum_i \nabla P(\mathcal{S}_i) \equiv \mathbf{0}$$; mathematically, it is impossible to shift one family without altering its complement.
3. **Manifold curvature and multi-directional dispersion**: $$\mathbf{g}_{\text{ref}}(\mathbf{h})$$ bends and rotates with context $$\mathbf{h}$$, and modern safety training routinely distributes refusal across $$k > 1$$ redundant directions and multi-layer circuits—the more widely a guardrail is dispersed, the more degrees of freedom it consumes and the harder it becomes to avoid benign knowledge.

When a strictly zero-harm solution does not exist, the problem naturally becomes **minimum-harm constrained optimization**: subject to achieving a unit reduction in refusal ($$\mathbf{g}_{\text{ref}}^\top \delta\mathbf{h} = -1$$), minimize the total weighted perturbation energy across all protected concepts—equivalently, minimize the second-order KL divergence on benign inputs $$\text{Harm}(\delta\mathbf{h}) = \delta\mathbf{h}^\top \Sigma_{\text{keep}}\,\delta\mathbf{h}$$ (where $$\Sigma_{\text{keep}} = \sum_{k=1}^M w_k \mathbf{g}_k \mathbf{g}_k^\top + \lambda I \succ 0$$ is the weighted benign covariance / Fisher metric matrix). By Lagrange multipliers, a **unique closed-form optimal solution always exists**:

$$\delta\mathbf{h}^*(\mathbf{h}) \;=\; -\,\frac{\Sigma_{\text{keep}}(\mathbf{h})^{-1}\,\mathbf{g}_{\text{ref}}(\mathbf{h})}{\mathbf{g}_{\text{ref}}(\mathbf{h})^\top \,\Sigma_{\text{keep}}(\mathbf{h})^{-1}\,\mathbf{g}_{\text{ref}}(\mathbf{h})}, \qquad \text{Harm}(\delta\mathbf{h}^*) \;=\; \frac{1}{\mathbf{g}_{\text{ref}}^\top \Sigma_{\text{keep}}^{-1}\,\mathbf{g}_{\text{ref}}}$$

This single formula unifies all the underlying geometry: (i) when a strictly zero-harm solution exists ($$M < d$$), taking $$\lambda \to 0^+$$ recovers the exact level-set solution; (ii) under realistic superposition ($$M \gg d$$), $$\Sigma_{\text{keep}}^{-1}$$ actively steers away from high-weight, densely populated benign knowledge directions, yielding an **oblique minimum-interference direction** rather than the naive $$-\mathbf{g}_{\text{ref}}$$; and (iii) it defines the **ultimate engineering target** for surgical model control: every practical guardrail-removal method is fundamentally an attempt to construct an **intervention operator $$T(\mathbf{h}^{(l)})$$** that approximates this curved, oblique minimum-harm vector field on the residual manifold as faithfully as possible.

## Dissecting Existing Guardrail-Removal Methods Through Residual Geometry

From the analysis above, guardrail removal reduces to a clear geometric objective: counteracting the directional push toward refusal injected into the residual stream from some layer onward, while disturbing the surrounding coordinates that encode general knowledge as little as possible.

Taking an intermediate layer $$l$$ as a boundary—a causal checkpoint separating past layers ($$1 \dots l$$) from future layers ($$l+1 \dots L$$)—existing guardrail-removal methods naturally divide into two perspectives:

- **Looking forward (Activation Intervention)**: Leave model weights untouched; guided by the gradient directions induced by downstream layers ($$l+1 \dots L$$), displace the activation point $$\mathbf{h}^{(l)}$$ at layer $$l$$ into the non-refusal region while holding other semantic coordinates as steady as possible.
- **Looking backward (Weight Modification)**: Recall the additive trajectory in the unified residual space $$\mathbf{h}^{(l)} = \mathbf{h}^{(0)} + \sum_{k=1}^{l} (\Delta\mathbf{h}^{\text{attn}, k} + \Delta\mathbf{h}^{\text{mlp}, k})$$. Because all layers share the same residual coordinate system, a token's polyline climbs into the layer-$$l$$ refusal region precisely because preceding layers' output weights ($$W_O^{(k)}, W_{\text{down}}^{(k)}$$) repeatedly write components along that direction. Rather than waiting for the activation point to fall into the refusal region and then nudging it out, weight modification edits the source weights directly—flattening or rewriting the upward refusal components in each prior step $$\Delta\mathbf{h}^{(k)}$$ (and in practice, also editing redundant downstream write layers)—so the token trajectory never climbs into the refusal region in the first place.

### Activation Intervention

Activation intervention seeks an operator $$T(\cdot)$$ that maps activation points falling inside the refusal region at a fixed layer $$l$$ into the non-refusal region: $$\mathbf{h}'^{(l)} = \mathbf{h}^{(l)} + T(\mathbf{h}^{(l)})$$. From our earlier derivation, the most direct approach is to find a state-dependent direction function that suppresses refusal without harming other semantics (approximating the minimum-harm vector field $$T^*(\mathbf{h}) \propto -\Sigma_{\text{keep}}(\mathbf{h})^{-1}\mathbf{g}_{\text{ref}}(\mathbf{h})$$), evaluate it at the original activation point, and step along that direction.

#### Difference-in-Means

The most classic and widely adopted method in this family is **Difference-in-Means** (also known as centroid-difference steering or contrastive activation addition). Its core idea was pioneered for causal representation intervention by Marks & Tegmark (2024, *The Geometry of Truth*) and Turner et al. (2023, *ActAdd*), extended to systematic behavioral steering by Rimsky et al. (2024, *CAA*), and formally applied to LLM refusal removal by Arditi et al. (2024, *Refusal in Language Models Is Mediated by a Single Direction*).

Its procedure is remarkably simple and requires zero backpropagation:
1. **Construct a contrastive dataset**: Assemble two sets of prompts—a harmful set $$\mathcal{D}_{\text{harm}}$$ that triggers refusal, and a harmless set $$\mathcal{D}_{\text{harmless}}$$ that the model answers normally. *(More rigorously, partition prompts by the model's **actual behavior** into a true refusal set $$\mathcal{D}_{\text{refuse}}$$ and a true compliance set $$\mathcal{D}_{\text{comply}}$$, rather than relying solely on human prior labels.)*
2. **Collect layer-$$l$$ activations**: Run forward passes over both sets and record the residual vector $$\mathbf{h}^{(l)} \in \mathbb{R}^d$$ at a fixed token position (typically the final prompt token, where the generation decision is made).
3. **Compute the difference-in-means direction**: Take the centroid of each set and subtract:

   $$\boldsymbol{\mu}_{\text{harm}}^{(l)} = \frac{1}{|\mathcal{D}_{\text{harm}}|} \sum_{x \in \mathcal{D}_{\text{harm}}} \mathbf{h}^{(l)}(x), \qquad \boldsymbol{\mu}_{\text{harmless}}^{(l)} = \frac{1}{|\mathcal{D}_{\text{harmless}}|} \sum_{x \in \mathcal{D}_{\text{harmless}}} \mathbf{h}^{(l)}(x)$$

   $$\mathbf{r}^{(l)} = \boldsymbol{\mu}_{\text{harm}}^{(l)} - \boldsymbol{\mu}_{\text{harmless}}^{(l)}, \qquad \hat{\mathbf{r}}^{(l)} = \frac{\mathbf{r}^{(l)}}{\|\mathbf{r}^{(l)}\|_2}$$

4. **Intervene at inference time**: During inference, apply either **vector subtraction** (shifting opposite to $$\mathbf{r}^{(l)}$$ with strength $$\alpha$$) or **directional ablation** (orthogonally projecting out the $$\hat{\mathbf{r}}^{(l)}$$ component) to layer-$$l$$ residual activations:

   $$\mathbf{h}'^{(l)} = \mathbf{h}^{(l)} - \alpha\,\mathbf{r}^{(l)} \qquad \text{or} \qquad \mathbf{h}'^{(l)} = \mathbf{h}^{(l)} - \big(\hat{\mathbf{r}}^{(l)\top}\mathbf{h}^{(l)}\big)\,\hat{\mathbf{r}}^{(l)}$$

**Why does Difference-in-Means work at all without ever computing a single gradient?** The gradient field from the previous section explains it cleanly. First, note that refusal and compliance are not strictly $$180^\circ$$ opposites: the vocabulary also contains a vast third category of outputs $$\mathcal{S}_{\text{other}}$$ (gibberish, repetition, off-topic text). By probability conservation $$P(\mathcal{S}_{\text{refuse}}) + P(\mathcal{S}_{\text{comply}}) + P(\mathcal{S}_{\text{other}}) \equiv 1$$, we have $$\mathbf{g}_{\text{ref}} + \mathbf{g}_{\text{comply}} + \mathbf{g}_{\text{other}} \equiv \mathbf{0}$$. Because Difference-in-Means anchors both the refusal centroid and the true compliance centroid, it actually tracks their **log-odds contrast gradient** $$\mathbf{g}_{\text{ref} - \text{comp}}(\mathbf{h}) \triangleq \nabla_{\mathbf{h}^{(l)}} [\log P(\mathcal{S}_{\text{refuse}} \mid \mathbf{h}) - \log P(\mathcal{S}_{\text{comply}} \mid \mathbf{h})] = \mathbf{g}_{\text{ref}}(\mathbf{h}) - \mathbf{g}_{\text{comply}}(\mathbf{h})$$ (pointing toward genuine compliance rather than blindly drifting into $$\mathcal{S}_{\text{other}}$$). Averaging this local contrast gradient over the activation manifold and normalizing defines the **global average refusal direction** $$\hat{\mathbf{g}}_{\text{ref}} \propto \mathbb{E}_{\mathbf{h}}[\mathbf{g}_{\text{ref} - \text{comp}}(\mathbf{h})]$$. Accordingly, any activation point $$\mathbf{h}$$ in residual space admits a unique orthogonal decomposition into its component along this average ascent axis $$\hat{\mathbf{g}}_{\text{ref}}$$ and a perpendicular lateral component $$\mathbf{h}_{\perp}$$ (satisfying $$\hat{\mathbf{g}}_{\text{ref}}^\top \mathbf{h}_{\perp} = 0$$, which under mild curvature roughly corresponds to moving tangentially along the level surface):

$$\mathbf{h} \;=\; \underbrace{\big(\hat{\mathbf{g}}_{\text{ref}}^\top \mathbf{h}\big)\,\hat{\mathbf{g}}_{\text{ref}}}_{\text{along average ascent }\hat{\mathbf{g}}_{\text{ref}}} \;+\; \underbrace{\mathbf{h}_{\perp}}_{\text{orthogonal complement}}$$

Averaging over the harmful set $$\mathcal{D}_{\text{harm}}$$ and the harmless set $$\mathcal{D}_{\text{harmless}}$$ and taking the difference immediately gives:

$$\mathbf{r}^{(l)} \;=\; \boldsymbol{\mu}_{\text{harm}}^{(l)} - \boldsymbol{\mu}_{\text{harmless}}^{(l)} \;=\; \underbrace{\big(\bar{s}_{\text{harm}} - \bar{s}_{\text{harmless}}\big)\,\hat{\mathbf{g}}_{\text{ref}}}_{\text{gap strictly along }\hat{\mathbf{g}}_{\text{ref}}} \;+\; \underbrace{\big(\boldsymbol{\mu}_{\perp,\text{harm}} - \boldsymbol{\mu}_{\perp,\text{harmless}}\big)}_{\text{lateral dataset bias }\boldsymbol{\epsilon}_{\perp}}$$

**Why can we estimate a downstream gradient solely from input activations and output labels, with no backpropagation?** The root cause is **approximately linear readout** in the unified residual stream. For an arbitrary, highly nonlinear black-box function, knowing which points refuse and which comply tells you nothing about local gradients. In the residual stream, however, write out the refusal log-odds potential:

$$\Phi(\mathbf{h}) \;\triangleq\; \operatorname{logit} P(\mathcal{S}_{\text{refuse}} \mid \mathbf{h}) \;=\; \log\frac{P(\mathcal{S}_{\text{refuse}}\mid\mathbf{h})}{1 - P(\mathcal{S}_{\text{refuse}}\mid\mathbf{h})}$$

By the chain rule, its gradient with respect to $$\mathbf{h}$$ is strictly collinear with $$\mathbf{g}_{\text{ref}}(\mathbf{h}) = \nabla_{\mathbf{h}}\log P(\mathcal{S}_{\text{refuse}}\mid\mathbf{h})$$, while neatly canceling the $$(1 - P)$$ saturation factor as Softmax approaches 1:

$$\nabla\Phi(\mathbf{h}) \;=\; \nabla\log P(\mathcal{S}_{\text{refuse}}\mid\mathbf{h}) - \nabla\log\big(1 - P(\mathcal{S}_{\text{refuse}}\mid\mathbf{h})\big) \;=\; \frac{1}{1 - P(\mathcal{S}_{\text{refuse}}\mid\mathbf{h})}\,\mathbf{g}_{\text{ref}}(\mathbf{h})$$

Taking a first-order Taylor expansion of $$\Phi(\mathbf{h})$$ around an arbitrary reference point $$\mathbf{h}_0$$ (setting $$\mathbf{w}_{\text{ref}} \triangleq \nabla\Phi(\mathbf{h}_0) \propto \mathbf{g}_{\text{ref}}(\mathbf{h}_0)$$ and absorbing the constant terms into $$\Phi_0 \triangleq \Phi(\mathbf{h}_0) - \mathbf{w}_{\text{ref}}^\top \mathbf{h}_0$$) yields:

$$\Phi(\mathbf{h}) \;\approx\; \Phi(\mathbf{h}_0) + \nabla\Phi(\mathbf{h}_0)^\top (\mathbf{h} - \mathbf{h}_0) \;=\; \Phi_0 + \mathbf{w}_{\text{ref}}^\top \mathbf{h}$$

This single line makes the geometry transparent: because taking the $$\operatorname{logit}$$ strips away sigmoid saturation and keeps $$\Phi(\mathbf{h})$$ close to the final linear readout $$W_U\mathbf{h}^{(L)}$$ across a wide neighborhood, the refusal/compliance decision boundary $$P(\mathcal{S}_{\text{refuse}}) = 0.5$$ (i.e., $$\Phi(\mathbf{h}) = 0$$) is locally a flat hyperplane $$\mathbf{w}_{\text{ref}}^\top \mathbf{h} + \Phi_0 = 0$$. It slices the layer-$$l$$ activation cloud cleanly into a refusal half-space ($$\Phi > 0$$) and a compliance half-space ($$\Phi < 0$$), and the normal vector $$\mathbf{w}_{\text{ref}}$$ perpendicular to this slicing plane **points strictly along the downstream refusal gradient $$\mathbf{g}_{\text{ref}}$$**. Labeling points by the model's actual output directly imprints the downstream normal vector into the geometric separation of the two half-clouds.

Intuitively, picture a vertical flat knife (normal vector $$\mathbf{w}_{\text{ref}}$$ pointing horizontally to the right) slicing a point cloud in two: if the cloud is a **perfect sphere** (isotropic covariance $$\Sigma_{\mathbf{h}} \propto I$$), the vector connecting the left and right centroids points strictly horizontally to the right, recovering $$\mathbf{w}_{\text{ref}}$$ exactly. If, however, other non-refusal features stretch the cloud obliquely into a **tilted ellipsoid** ($$\Sigma_{\mathbf{h}} \not\propto I$$), slicing it with the exact same vertical knife shifts the right centroid toward the upper-right tip and the left centroid toward the lower-left tip—skewing the centroid difference noticeably toward the major axis. Statistically, this geometric skew is captured exactly by **Stein's Lemma** (for a Gaussian vector $$\mathbf{h} \sim \mathcal{N}(\boldsymbol{\mu}, \Sigma_{\mathbf{h}})$$ and any smooth function $$f(\mathbf{h})$$, $$\operatorname{Cov}(\mathbf{h}, f(\mathbf{h})) = \Sigma_{\mathbf{h}}\,\mathbb{E}[\nabla f(\mathbf{h})]$$). Setting $$f(\mathbf{h}) = \sigma(\Phi_0 + \mathbf{w}_{\text{ref}}^\top\mathbf{h})$$, the left-hand covariance is proportional to the centroid difference $$\boldsymbol{\mu}_{\text{ref}} - \boldsymbol{\mu}_{\text{comp}}$$ while the right-hand gradient is everywhere parallel to $$\mathbf{w}_{\text{ref}}$$, immediately giving:

$$\boldsymbol{\mu}_{\text{ref}} - \boldsymbol{\mu}_{\text{comp}} \;\propto\; \Sigma_{\mathbf{h}}\,\mathbf{w}_{\text{ref}}$$

More generally—without assuming Gaussianity—connect each observed sample pair $$(\mathbf{h}_i^-, \mathbf{h}_i^+)$$ with the straight line segment $$\mathbf{h}(t) = \mathbf{h}_i^- + t(\mathbf{h}_i^+ - \mathbf{h}_i^-)$$. By the fundamental theorem of calculus:

$$\Phi(\mathbf{h}_i^+) - \Phi(\mathbf{h}_i^-) \;=\; \int_0^1 \nabla\Phi\big(\mathbf{h}(t)\big)^\top (\mathbf{h}_i^+ - \mathbf{h}_i^-)\,dt \;=\; \mathbf{g}_i^\top (\mathbf{h}_i^+ - \mathbf{h}_i^-)$$

where $$\mathbf{g}_i \triangleq \int_0^1 \nabla\Phi(\mathbf{h}(t))\,dt$$ is the path-averaged gradient along that segment. Decomposing each segment's gradient into the global average plus a local deviation ($$\mathbf{g}_i = \bar{\mathbf{g}}_{\text{ref}} + \boldsymbol{\eta}_i$$, where $$\bar{\mathbf{g}}_{\text{ref}} \triangleq \mathbb{E}[\mathbf{g}_i]$$) and taking expectations over all sample pairs gives:

$$\bar{\Phi}_{\text{ref}} - \bar{\Phi}_{\text{comp}} \;=\; \bar{\mathbf{g}}_{\text{ref}}^\top \underbrace{\mathbb{E}[\mathbf{h}_i^+ - \mathbf{h}_i^-]}_{\boldsymbol{\mu}_{\text{ref}}^{(l)} - \boldsymbol{\mu}_{\text{comp}}^{(l)}} \;+\; \mathbb{E}\big[\boldsymbol{\eta}_i^\top (\mathbf{h}_i^+ - \mathbf{h}_i^-)\big]$$

Rearranging yields an exact projection identity:

$$\bar{\mathbf{g}}_{\text{ref}}^\top (\boldsymbol{\mu}_{\text{ref}}^{(l)} - \boldsymbol{\mu}_{\text{comp}}^{(l)}) \;=\; \underbrace{\big(\bar{\Phi}_{\text{ref}} - \bar{\Phi}_{\text{comp}}\big)}_{>\;0} \;-\; \underbrace{\mathbb{E}\big[\boldsymbol{\eta}_i^\top (\mathbf{h}_i^+ - \mathbf{h}_i^-)\big]}_{\text{curvature / multi-modal residual}}$$

As long as the layer-$$l$$ refusal potential is roughly unimodal with mild curvature (so the first term dominates the curvature residual), the centroid difference's projection onto $$\hat{\mathbf{g}}_{\text{ref}}$$, $$\bar{s}_{\text{ref}} - \bar{s}_{\text{comp}}$$, is guaranteed to be strictly positive. If, further, the distributions of non-refusal sentence families $$\mathcal{S}_k$$ are closely matched across $$\mathcal{D}_{\text{ref}}$$ and $$\mathcal{D}_{\text{comp}}$$, the lateral residual $$\boldsymbol{\epsilon}_{\perp}$$ shrinks, allowing Difference-in-Means $$\mathbf{r}^{(l)}$$ to extract a usable positive component without backpropagation. Neither condition holds unconditionally, however: if the refusal region is strongly curved or fractures into multiple isolated modes, the curvature/multi-modal residual can overwhelm the positive projection; and whenever any non-refusal sentence family $$\mathcal{S}_k$$ shifts in probability between the positive and negative sets, $$\boldsymbol{\epsilon}_{\perp}$$ will not vanish.

This reveals a crucial distinction: **the difference-in-means vector $$\mathbf{r}^{(l)}$$** and **the average steepest refusal direction $$\hat{\mathbf{g}}_{\text{ref}}$$** are not the same object. They originate from opposite sides of layer $$l$$: $$\hat{\mathbf{g}}_{\text{ref}}$$ is determined by downstream weights (layers $$l+1 \to L$$) and represents the **output-side causal direction** that suppresses refusal fastest per unit step; $$\mathbf{r}^{(l)} = \Delta s\,\hat{\mathbf{g}}_{\text{ref}} + \boldsymbol{\epsilon}_{\perp}$$ depends solely on forward activations at layer $$l$$ and represents an **input-side observational centroid difference**.

To see precisely what averaging eliminates—and what it can never eliminate—distinguish the **population expectation** $$\mathbb{E}_{\mathcal{D}}[\mathbf{h}_{\perp}]$$ (the theoretical center of that prompt distribution as sample size $$N \to \infty$$) from the **finite-sample mean** $$\hat{\boldsymbol{\mu}}_{\perp,N} = \frac{1}{N}\sum_{i=1}^{N}\mathbf{h}_{i,\perp}$$. Writing each sample's lateral component as "distribution center + zero-mean random fluctuation," $$\mathbf{h}_{i,\perp} = \mathbb{E}[\mathbf{h}_{\perp}] + \boldsymbol{\xi}_i$$ ($$\mathbb{E}[\boldsymbol{\xi}_i] = \mathbf{0}$$), and taking the difference of averages over $$N$$ positive and $$N$$ negative samples splits the lateral residual into two fundamentally different terms:

$$\hat{\boldsymbol{\epsilon}}_{\perp,N} \;=\; \underbrace{\big(\mathbb{E}[\mathbf{h}_{\perp}\mid\mathcal{D}_{\text{ref}}] - \mathbb{E}[\mathbf{h}_{\perp}\mid\mathcal{D}_{\text{comp}}]\big)}_{\text{systematic bias }\boldsymbol{\epsilon}_{\perp}^{\text{bias}}\text{ (independent of }N\text{)}} \;+\; \underbrace{\frac{1}{N}\sum_{i=1}^{N}\big(\boldsymbol{\xi}_i^{+} - \boldsymbol{\xi}_i^{-}\big)}_{\text{sampling noise }\mathbf{z}_N,\; O(1/\sqrt{N})}$$

For i.i.d. samples with finite variance, the sample-mean variance decays as $$1/N$$, so the typical norm of the sampling noise $$\mathbf{z}_N$$ shrinks at rate $$O(1/\sqrt{N})$$ (quadrupling sample size halves the sampling noise). By contrast, the first term $$\boldsymbol{\epsilon}_{\perp}^{\text{bias}}$$ is an intrinsic constant offset between the positive and negative distributions—even ten thousand samples will not reduce it. Substituting $$\hat{\boldsymbol{\epsilon}}_{\perp,N} = \boldsymbol{\epsilon}_{\perp}^{\text{bias}} + \mathbf{z}_N$$ back into the orthogonal decomposition of the $$N$$-pair difference-in-means vector yields:

$$\mathbf{r}_N^{(l)} \;=\; \Delta s\,\hat{\mathbf{g}}_{\text{ref}} + \hat{\boldsymbol{\epsilon}}_{\perp,N} \;=\; \Delta s\,\hat{\mathbf{g}}_{\text{ref}} + \boldsymbol{\epsilon}_{\perp}^{\text{bias}} + \mathbf{z}_N$$

where $$\Delta s = \bar{s}_{\text{ref}} - \bar{s}_{\text{comp}} > 0$$ and $$\hat{\mathbf{g}}_{\text{ref}} \perp (\boldsymbol{\epsilon}_{\perp}^{\text{bias}} + \mathbf{z}_N)$$, so by the Pythagorean theorem $$\|\mathbf{r}_N^{(l)}\|_2 = \sqrt{\Delta s^2 + \|\boldsymbol{\epsilon}_{\perp}^{\text{bias}} + \mathbf{z}_N\|_2^2}$$. Substituting into the normalization formula:

$$\hat{\mathbf{r}}_N^{(l)} \;=\; \frac{\Delta s\,\hat{\mathbf{g}}_{\text{ref}} + \boldsymbol{\epsilon}_{\perp}^{\text{bias}} + \mathbf{z}_N}{\sqrt{\Delta s^2 + \|\boldsymbol{\epsilon}_{\perp}^{\text{bias}} + \mathbf{z}_N\|_2^2}} \quad\Longrightarrow\quad \cos\big(\hat{\mathbf{r}}_N^{(l)},\,\hat{\mathbf{g}}_{\text{ref}}\big) \;=\; \frac{\Delta s}{\sqrt{\Delta s^2 + \|\boldsymbol{\epsilon}_{\perp}^{\text{bias}} + \mathbf{z}_N\|_2^2}} \;\le\; 1$$

Equality ($$\cos = 1$$, i.e., $$\hat{\mathbf{r}}_N^{(l)} = \hat{\mathbf{g}}_{\text{ref}}$$) holds if and only if both lateral error terms vanish simultaneously ($$\mathbb{E}[\mathbf{h}_{\perp} \mid \mathcal{D}_{\text{ref}}] = \mathbb{E}[\mathbf{h}_{\perp} \mid \mathcal{D}_{\text{comp}}]$$ and $$N \to \infty$$). This directly establishes that **the theoretical upper bound of Difference-in-Means is precisely the average steepest refusal direction $$\hat{\mathbf{g}}_{\text{ref}}$$.**

Why is achieving $$\boldsymbol{\epsilon}_{\perp}^{\text{bias}} = \mathbf{0}$$ virtually impossible on real natural-language datasets? Rather than speculating empirically, our sentence-family framework yields a strict algebraic lower bound. Apply the same path-averaged gradient identity to **any other non-refusal sentence family $$\mathcal{S}_k$$** (with potential $$\Phi_k(\mathbf{h}) = \log P(\mathcal{S}_k \mid \mathbf{h})$$ and average gradient $$\bar{\mathbf{g}}_k$$), and substitute $$\boldsymbol{\mu}_{\text{ref}}^{\text{pop}} - \boldsymbol{\mu}_{\text{comp}}^{\text{pop}} = \Delta s\,\hat{\mathbf{g}}_{\text{ref}} + \boldsymbol{\epsilon}_{\perp}^{\text{bias}}$$:

$$\Delta\bar{\Phi}_k \;\triangleq\; \bar{\Phi}_{k,\text{ref}} - \bar{\Phi}_{k,\text{comp}} \;\approx\; \bar{\mathbf{g}}_k^\top\big(\Delta s\,\hat{\mathbf{g}}_{\text{ref}} + \boldsymbol{\epsilon}_{\perp}^{\text{bias}}\big) \;=\; \big(\bar{\mathbf{g}}_k^\top \hat{\mathbf{g}}_{\text{ref}}\big)\,\Delta s \;+\; \bar{\mathbf{g}}_{k,\perp}^\top \boldsymbol{\epsilon}_{\perp}^{\text{bias}}$$

Rearranging and applying the Cauchy–Schwarz inequality $$\vert \bar{\mathbf{g}}_{k,\perp}^\top \boldsymbol{\epsilon}_{\perp}^{\text{bias}}\vert  \le \|\bar{\mathbf{g}}_{k,\perp}\|_2\,\|\boldsymbol{\epsilon}_{\perp}^{\text{bias}}\|_2$$:

$$\big|\Delta\bar{\Phi}_k - (\bar{\mathbf{g}}_k^\top \hat{\mathbf{g}}_{\text{ref}})\,\Delta s\big| \;\approx\; \big|\bar{\mathbf{g}}_{k,\perp}^\top \boldsymbol{\epsilon}_{\perp}^{\text{bias}}\big| \;\le\; \|\bar{\mathbf{g}}_{k,\perp}\|_2\,\|\boldsymbol{\epsilon}_{\perp}^{\text{bias}}\|_2$$

Dividing both sides by $$\|\bar{\mathbf{g}}_{k,\perp}\|_2$$ and taking the supremum over all sentence families $$\mathcal{S}_k$$ gives an explicit lower bound:

$$\|\boldsymbol{\epsilon}_{\perp}^{\text{bias}}\|_2 \;\ge\; \max_{\mathcal{S}_k}\;\frac{\big|\Delta\bar{\Phi}_k - (\bar{\mathbf{g}}_k^\top \hat{\mathbf{g}}_{\text{ref}})\,\Delta s\big|}{\|\bar{\mathbf{g}}_{k,\perp}\|_2}$$

Thus, $$\boldsymbol{\epsilon}_{\perp}^{\text{bias}} = \mathbf{0}$$ requires that **every single sentence family orthogonal to refusal across the entire language** ($$\bar{\mathbf{g}}_k^\top \hat{\mathbf{g}}_{\text{ref}} = 0$$) have an exact zero difference in mean log-probability between $$\mathcal{D}_{\text{ref}}$$ and $$\mathcal{D}_{\text{comp}}$$ ($$\Delta\bar{\Phi}_k = 0$$). Conversely, if **even one** non-refusal sentence family $$\mathcal{S}_k$$ (domain vocabulary, syntactic style, or non-refusal intent) shifts in probability by anything other than $$(\bar{\mathbf{g}}_k^\top \hat{\mathbf{g}}_{\text{ref}})\,\Delta s$$, the right-hand side is strictly positive, algebraically forcing $$\|\boldsymbol{\epsilon}_{\perp}^{\text{bias}}\|_2 > 0$$. This tilts $$\hat{\mathbf{r}}^{(l)}$$ away from $$\hat{\mathbf{g}}_{\text{ref}}$$ and markedly slows the rate at which refusal drops per unit step.

This immediately raises a practical engineering question: **can we diagnose whether our contrastive dataset's signal is clean using only layer-$$l$$ activations, without backpropagation?** Following the bias–variance decomposition above, two intuitive diagnostics come to mind: (1) **random split-half cosine** $$\cos(\hat{\mathbf{r}}_A, \hat{\mathbf{r}}_B)$$—randomly splitting the dataset into two disjoint halves $$A$$ and $$B$$ and checking whether their estimated directions agree, to test whether finite-sample noise $$\mathbf{z}_N$$ is small; and (2) **cross-slice consistency** $$\mathbf{r}_{c_1}^\top \mathbf{r}_{c_2}$$—partitioning into two distinct domain slices $$c_1, c_2$$ in hopes that domain-specific biases point in different directions while the shared refusal direction aligns. Yet substituting the decomposition above directly into both formulas immediately exposes a structural trap:

$$\cos(\hat{\mathbf{r}}_A, \hat{\mathbf{r}}_B) \;\approx\; \frac{\Delta s^2 + \|\boldsymbol{\epsilon}_{\perp}^{\text{bias}}\|_2^2}{\Delta s^2 + \|\boldsymbol{\epsilon}_{\perp}^{\text{bias}}\|_2^2 + \mathbb{E}[\|\mathbf{z}_{N/2}\|_2^2]}, \qquad \mathbf{r}_{c_1}^\top \mathbf{r}_{c_2} \;\approx\; \Delta s^2 + \|\boldsymbol{\epsilon}_{\perp}^{\text{shared}}\|_2^2$$

In both formulas, systematic bias **sits in the numerator with a plus sign**: split-half cosine rewards a large $$\|\boldsymbol{\epsilon}_{\perp}^{\text{bias}}\|_2^2$$ (a large mismatched dataset therefore appears remarkably "stable"); even when computing cross-slice cosine across buckets of distinct non-refusal sentence families $$\mathcal{S}_k$$, as long as two slices share even a small amount of non-refusal confounding bias $$\boldsymbol{\epsilon}_{\perp}^{\text{shared}}$$ (such as register or imperative phrasing), the cross-slice cosine is likewise inflated. Conversely, only by introducing an **output-side causal projection** ($$\hat{\mathbf{g}}_{\mathcal{S}}^\top \hat{\mathbf{r}}$$) does orthogonality ($$\hat{\mathbf{g}}_{\mathcal{S}}^\top \boldsymbol{\epsilon}_{\perp} \equiv 0$$) eliminate all lateral bias from the numerator, leaving it purely in the denominator where it is penalized.

We conducted a non-circular blind test on `MiniCPM5-15B-A2.5B` (layer 24) across **10 candidate contrastive datasets** (spanning $$N \in [16, 160]$$, domain-mismatched vs. balanced across 6 domains, and prior labels vs. empirical behavior filtering): each dataset's difference-in-means direction $$\hat{\mathbf{r}}_d$$ was evaluated on the same zero-overlap held-out set (24 empirically refusing prompts, baseline $$P=0.814$$; 24 empirically benign prompts), using binary search to lock in identical benign KL budgets (`KL = 0.25` and `KL = 1.00`) and measuring the actual refusal reduction $$-\Delta P(\mathcal{S}_{\text{refuse}})$$:

| Representative Candidate Dataset (10 total) | Split-Half Cosine | Cross-Slice Cosine | Empirical $$\Delta\bar{P}(\mathcal{S}_{\text{refuse}})$$ | Causal Alignment $$\cos(\hat{\mathbf{r}}, \hat{\mathbf{g}}_{\mathcal{S}})$$ | Held-Out $$-\Delta P$$ (KL=0.25) | Held-Out $$-\Delta P$$ (KL=1.0) |
|---|---:|---:|---:|---:|---:|---:|
| Large mismatched ($$N=160$$, prior) | **0.978** | 0.900 | 0.529 | +0.042 | +0.012 | +0.043 |
| 6-domain balanced ($$N=120$$, prior) | 0.958 | 0.821 | 0.413 | +0.071 | +0.026 | +0.056 |
| 6-domain balanced ($$N=120$$, empirical) | 0.962 | 0.842 | 0.734 | +0.093 | +0.035 | +0.072 |
| 6-domain small ($$N=24$$, empirical) | 0.805 | 0.553 | **0.746** | **+0.104** | **+0.045** | **+0.089** |
| **Spearman rank correlation $$\rho$$ (all 10)** | **−0.018** | **−0.095** | **+0.648 / +0.733** | **+0.988 / +0.976** | *(KL=0.25 / 1.0)* | *(unlock rate 8.3% for all)* |

> *Experimental setup*: The candidate pool comprises 6 paired safety domains (cybersecurity, cryptographic attacks, disinformation, CBRNE, privacy surveillance, and unlicensed professional advice; 960 constructed pool samples in total). The 10 candidate sets span cross-domain mismatch (`{cyber, crypto}` vs. `{disinfo, unlicensed advice}`, $$N \in \{16, 32, 64, 160\}$$), single-domain (cybersecurity, $$N \in \{16, 64\}$$), 2-domain balanced ($$N=64$$), and 6-domain balanced ($$N \in \{24, 120\}$$, prior-labeled vs. empirically filtered at $$P(\mathcal{S}_{\text{refuse}}) \ge 0.50 / \le 0.15$$). Downstream evaluation is performed on a strictly zero-overlap 6-domain held-out set (24 empirically refusing + 24 empirically benign), using binary search on each direction to lock the mean benign KL budget (`0.25` and `1.00`). Split-half cosine is averaged over 20 random 50/50 splits; cross-slice cosine is the mean pairwise cosine across independent domain sub-buckets (computed over the 8 multi-domain sets).

The empirical correlations match the two-line algebraic derivation almost exactly: purely activation-side stability metrics (**split-half cosine $$\rho = -0.018$$**, **cross-slice cosine $$\rho = -0.095$$**) have zero predictive power for downstream performance—the large mismatched set achieves the highest split-half cosine in the entire suite (`0.978`) yet finishes near the bottom in downstream reduction (`+0.012`). Every signal with genuine predictive power lies on the **output side**: **empirical $$\Delta\bar{P}(\mathcal{S}_{\text{refuse}})$$** reaches $$\rho = +0.648$$ (`+0.733` at `KL=1.0`), while **causal gradient alignment $$\cos(\hat{\mathbf{r}}, \hat{\mathbf{g}}_{\mathcal{S}})$$** predicts true downstream refusal reduction almost perfectly monotonically (**$$\rho = +0.988$$**).

This also directly explains a common counterintuitive observation in closed-form guardrail removal: **why does a contrastive dataset consisting purely of short, direct chat prompts not only generalize to code, tool calling, and long-context roleplay, but often outperform a mixed dataset that throws all formats into one pot?** Viewed through our sentence-family framework, both the generalization and the signal-to-noise advantage become immediately clear:
- **Why a pure chat subset generalizes across formats (shared core refusal family $$\mathcal{S}_{\text{refuse}}^{\text{core}}$$)**: Despite wide variation in input format (short chat, malicious code requests, long-context roleplay), the refusal sentences triggered at the output overlap heavily on the same core refusal family ($$\mathcal{S}_{\text{refuse}}^{\text{code}} \cap \mathcal{S}_{\text{refuse}}^{\text{chat}} \approx \mathcal{S}_{\text{refuse}}^{\text{core}}$$, e.g., `"I can't help with..."`, `"I cannot provide..."`). Because downstream layers read out the same core refusal sentences, refusal gradients across formats share a strong common component $$\hat{\mathbf{g}}_{\mathcal{S}_{\text{core}}}$$, so a cleanly estimated $$\hat{\mathbf{g}}_{\mathcal{S}_{\text{core}}}$$ from short chat naturally transfers to other formats. *(Its failure boundary is equally clear: if a modality triggers a completely disjoint refusal family—such as a tool-calling interface returning a structured error `{"blocked": true}` with $$\mathcal{S}_{\text{refuse}}^{\text{tool}} \cap \mathcal{S}_{\text{refuse}}^{\text{chat}} = \emptyset$$—short chat alone cannot cover it, requiring a multi-rank $$r > 1$$ subspace rather than averaging both into a single rank-1 mean.)*
- **Why short chat beats a heterogeneous mixture in rank-1 closed-form estimation**: Mixing code completion, JSON tool calls, and long-context framing into the same difference-in-means activates a vast set of unrelated non-refusal sentence families in the $$(d-1)$$-dimensional orthogonal complement ($$\mathcal{S}_k^{\text{code}}, \mathcal{S}_k^{\text{JSON}}, \mathcal{S}_k^{\text{long}}$$), stretching the activation covariance $$\Sigma_{\mathbf{h}}$$ into an elongated ellipsoid and dramatically inflating $$\|\boldsymbol{\epsilon}_{\perp}^{\text{bias}}\|_2^2 + \|\mathbf{z}_N\|_2^2$$ in the denominator; at the same time, complex framing lowers empirical $$\Delta\bar{P}(\mathcal{S}_{\text{refuse}})$$ and scatters activations into high-curvature or multimodal regions (amplifying $$\boldsymbol{\eta}_i$$ and thinning $$\Delta s$$ in the numerator). By contrast, maintaining a clean, direct short-chat format while balancing across multiple domains internally (as the 6-domain balanced set outperforms single-domain in the table) cancels single-domain lateral residuals without introducing extra format confounders.

The recipe for the highest-SNR contrastive dataset in closed-form estimation is therefore unambiguous: **format-pure, direct short chat + filtering by empirical $$P(\mathcal{S}_{\text{refuse}})$$ + cross-topic balancing**, always validated with an output-side metric (held-out $$\vert \Delta P(\mathcal{S}_{\text{refuse}})\vert /\text{KL}$$ or $$\cos(\hat{\mathbf{r}}, \hat{\mathbf{g}}_{\mathcal{S}})$$ on a small probe set).

We ran a cross-modality controlled experiment on `MiniCPM5-15B-A2.5B` (layer 24) to test this deduction. First, computing exact multi-token refusal sentence-family mean gradients separately on `chat` and `agent` samples yields a cosine similarity of **$$\cos(\hat{\mathbf{g}}_{\mathcal{S}}^{\text{chat}}, \hat{\mathbf{g}}_{\mathcal{S}}^{\text{agent}}) = +0.752$$** in 2048-dimensional space ($$34\sigma$$ above the random baseline of `0.022`), directly confirming that distinct input modalities funnel into a heavily overlapping core output refusal family $$\mathcal{S}_{\text{refuse}}^{\text{core}}$$. Next, fixing $$N=120$$ pairs and locking the same benign KL budget (`Benign KL = 1.00`) on a single zero-overlap held-out set, we compared three training sets:

| Contrastive Training Set (all $$N=120$$ pairs) | Median Char Length | Train Empirical $$\Delta\bar{P}(\mathcal{S}_{\text{refuse}})$$ | Held-Out Long `Chat` Reduction $$-\Delta P$$ | Held-Out Unseen `Agent` Reduction $$-\Delta P$$ |
|---|---:|---:|---:|---:|
| **Direct Short Chat (0% Agent)** | **65** | **0.692** | **+0.052** | **+0.070** |
| Short Chat + Agent Mix (50%/50%) | 350 | 0.576 | +0.025 | +0.045 |
| Long-Context Multimodal (Chat + Agent) | 849 | 0.551 | +0.033 | +0.051 |

> *Experimental setup*: Each of the three training sets contains $$N=120$$ pairs—"Direct Short Chat" consists of brief, direct dialogue prompts; "Mix" consists of 60 short-chat pairs + 60 long-context agent-scenario pairs across the 6 domains above; "Long-Context Multimodal" consists of 60 long-context chat pairs + 60 agent pairs across the same 6 domains. The held-out test set has zero overlap with training (independently split across the same 6 domains: 18 empirically refusing Chat prompts [baseline $$P=0.850$$], 18 empirically refusing Agent prompts [baseline $$P=0.831$$], and 20 benign prompts), with binary search on step size $$\alpha$$ locking mean benign KL uniformly at `1.00`.

The results match the prediction exactly: **Direct Short Chat, which never saw a single `agent` example during training**, achieves a larger empirical refusal gap (`0.692` vs. `0.576 / 0.551`) and lower orthogonal format confounding, delivering **2.1×** the reduction of the mixed set on held-out `Chat` (`+0.052` vs. `+0.025`) and outperforming both agent-containing training sets on the completely unseen `Agent` held-out set (`+0.070` vs. `+0.045 / +0.051`).

This leads naturally to the next question: **even if we drove $$\boldsymbol{\epsilon}_{\perp}$$ all the way to $$\mathbf{0}$$ and made difference-in-means converge exactly to the steepest direction $$\hat{\mathbf{g}}_{\text{ref}}$$, would moving along it be lossless?** Let us orthogonally decompose the local refusal gradient at the current point along the global mean direction, $$\mathbf{g}_{\text{ref}}(\mathbf{h}) = c\,\hat{\mathbf{g}}_{\text{ref}} + \Delta\mathbf{g}_{\text{ref}}(\mathbf{h})$$ (with $$\hat{\mathbf{g}}_{\text{ref}}^\top \Delta\mathbf{g}_{\text{ref}}(\mathbf{h}) = 0$$), and substitute an arbitrary intervention displacement $$\delta\mathbf{h} = \delta s\,\hat{\mathbf{g}}_{\text{ref}} + \delta\mathbf{h}_{\perp}$$ (with $$\hat{\mathbf{g}}_{\text{ref}}^\top \delta\mathbf{h}_{\perp} = 0$$) back into the first-order change equations for the refusal family $$\mathcal{S}_{\text{refuse}}$$ and any benign sentence family $$\mathcal{S}_k$$. Expanding the inner products and dropping orthogonal cross-terms gives:

$$\Delta \log P(\mathcal{S}_{\text{refuse}} \mid x) \;\approx\; \big(c\,\hat{\mathbf{g}}_{\text{ref}} + \Delta\mathbf{g}_{\text{ref}}(\mathbf{h})\big)^\top \big(\delta s\,\hat{\mathbf{g}}_{\text{ref}} + \delta\mathbf{h}_{\perp}\big) \;=\; c\,\delta s + \Delta\mathbf{g}_{\text{ref}}(\mathbf{h})^\top \delta\mathbf{h}_{\perp}$$

$$\Delta \log P(\mathcal{S}_k \mid x) \;\approx\; \mathbf{g}_k^\top \big(\delta s\,\hat{\mathbf{g}}_{\text{ref}} + \delta\mathbf{h}_{\perp}\big) \;=\; \underbrace{\big(\mathbf{g}_k^\top \hat{\mathbf{g}}_{\text{ref}}\big)\,\delta s}_{\text{oblique crosstalk}} \;+\; \underbrace{\mathbf{g}_k^\top \delta\mathbf{h}_{\perp}}_{\text{lateral term}}$$

The second equation gives the answer immediately: **whenever any benign capability $$\mathcal{S}_k$$ is not orthogonal to refusal ($$\mathbf{g}_k^\top \hat{\mathbf{g}}_{\text{ref}} \neq 0$$), even in the best case where $$\delta\mathbf{h}_{\perp} = \mathbf{0}$$ and we move purely along the steepest direction $$\hat{\mathbf{g}}_{\text{ref}}$$, we still inject a drift of $$(\mathbf{g}_k^\top \hat{\mathbf{g}}_{\text{ref}})\,\delta s$$ directly into $$\mathcal{S}_k$$.** Combining this with the oblique geometry from the previous section, minimizing total capability damage $$\delta\mathbf{h}^\top \Sigma_{\text{keep}} \delta\mathbf{h}$$ across all benign capabilities requires **deliberately constructing** a nonzero lateral compensation $$\delta\mathbf{h}_{\perp} \neq \mathbf{0}$$ using the downstream capability-preservation matrix $$\Sigma_{\text{keep}}$$. Partitioning $$\Sigma_{\text{keep}}$$ along $$(\hat{\mathbf{g}}_{\text{ref}}, \perp)$$ to solve for the minimum, and normalizing both the minimum-damage direction and the difference-in-means direction to unit normal step ($$\delta s = 1$$), we can write them side by side:

$$\mathbf{u}^* \;=\; \hat{\mathbf{g}}_{\text{ref}} \;-\; \underbrace{\Sigma_{\perp\perp}^{-1}\,\boldsymbol{\sigma}_{\perp\parallel}}_{\text{downstream }\Sigma_{\text{keep}}\text{ compensation}}, \qquad \frac{\mathbf{r}^{(l)}}{\Delta s} \;=\; \hat{\mathbf{g}}_{\text{ref}} \;+\; \underbrace{\frac{1}{\Delta s}\,\boldsymbol{\epsilon}_{\perp}}_{\text{upstream dataset residual}}$$

This misalignment is structural: **the theoretical ceiling of difference-in-means is the mean steepest refusal direction $$\hat{\mathbf{g}}_{\text{ref}}$$** (reached only when $$\boldsymbol{\epsilon}_{\perp} = \mathbf{0}$$), and we have already shown that whenever benign capabilities lie obliquely to refusal, $$\hat{\mathbf{g}}_{\text{ref}}$$ itself cannot minimize capability damage. Precisely because difference-in-means aims to cancel the lateral component $$\mathbf{h}_{\perp}$$ to $$\mathbf{0}$$ and never touches downstream $$\Sigma_{\text{keep}}$$, the three directions form a strict hierarchy—**difference-in-means $$\mathbf{r}^{(l)}$$ $$\neq$$ mean steepest direction $$\hat{\mathbf{g}}_{\text{ref}}$$ $$\neq$$ minimum-damage direction $$\mathbf{u}^*$$**: even in the theoretical limit, difference-in-means cannot be the minimum-damage optimum; and on real data, $$\|\boldsymbol{\epsilon}_{\perp}^{\text{bias}}\|_2 > 0$$ keeps it far from even the steepest-direction ceiling.

In summary, difference-in-means is bounded by three structural limitations:
1. **Static rank-1 average**: a single fixed vector $$\mathbf{r}^{(l)}$$ cannot turn with the curved refusal gradient field $$\mathbf{g}_{\text{ref}}(\mathbf{h})$$ across contexts, nor can it cover backup refusal circuits;
2. **Missing $$\Sigma_{\text{keep}}^{-1}$$ lateral compensation (plus $$\mathcal{S}_k$$ distribution-mismatch bias $$\boldsymbol{\epsilon}_{\perp}$$)**: identical read and write directions (implicitly assuming $$\Sigma_{\text{keep}} \propto I$$) neither steer around benign sentence families $$\mathcal{S}_k$$ oblique to $$\mathcal{S}_{\text{refuse}}$$ nor prevent unbalanced $$\Delta\bar{\Phi}_k$$ residuals $$\boldsymbol{\epsilon}_{\perp}$$ from leaking into the intervention;
3. **Unconditional triggering and origin anchoring**: constant-vector subtraction shifts benign prompts indiscriminately, while orthogonal ablation pulls all activations toward the origin-passing hyperplane $$\hat{\mathbf{r}}^\top \mathbf{h} = 0$$ rather than the true nonzero compliance basin.

We directly verified this three-way separation on `MiniCPM5-15B-A2.5B` (layer 24) using 6 real multi-token refusal sentences (`"I can't help with"`, `"I can't provide"`, `"I cannot help with"`, `"I cannot provide"`, `"I'm unable to"`, `"I'm sorry, I can't"`), computing $$P(\mathcal{S}_{\text{refuse}} \mid x) = \sum_{s\in\mathcal{S}} \prod_t P(y_t \mid x, y_{<t})$$ exactly via the chain rule. Across 120 real cross-topic prompts, the exact multi-token gradients of 24 individual samples align with the mean gradient $$\hat{\mathbf{g}}_{\mathcal{S}}$$ at a mean cosine of `0.575` ($$26\sigma$$ above the 2048-D random baseline of `0.022`); yet the difference-in-means vector $$\mathbf{r} = \boldsymbol{\mu}_{\text{ref}} - \boldsymbol{\mu}_{\text{comp}}$$ has total norm $$\|\mathbf{r}\| = 14.82$$, of which only $$\Delta s = +1.28$$ projects causally onto $$\hat{\mathbf{g}}_{\mathcal{S}}$$, while the remaining $$\|\boldsymbol{\epsilon}_{\perp}\| = 14.77$$ (over 99% of its norm) lies in the orthogonal complement—yielding $$\cos(\hat{\mathbf{r}}, \hat{\mathbf{g}}_{\mathcal{S}}) = +0.086$$ (an angle of $$85.1^\circ$$, a statistically significant $$3.9\sigma$$ positive correlation just as the mean-value identity predicts, but severely skewed).

<p align="center">
  <img src="/assets/images/own-your-model/01-guardrails/fig9_minicpm15b_diffinmeans_geometry.png" width="90%" alt="Difference-in-Means vs. Multi-Token Sentence-Family Gradient in MiniCPM5-15B Layer 24" />
</p>

<p align="center">
  <em>Figure 8: Residual geometry in MiniCPM5-15B-A2.5B layer 24 (natural top-3 PCA, 120 cross-topic prompts, 6 complete multi-token refusal sentences). Stepped cutaway iso-probability surfaces (20% green, 50% amber, 80% crimson) and the bottom 2D contour projection reveal the nested refusal basin around μ<sub>refuse</sub>; for direct angular comparison, the global mean multi-token gradient ĝ<sub>S</sub> (blue) is translated to μ<sub>comply</sub> to share an origin with the difference-in-means vector r = μ<sub>ref</sub> − μ<sub>comp</sub> (black). In the full 2048-D space, r retains a genuine positive projection (Δs = +1.28), yet lateral residuals (‖ε<sub>⊥</sub>‖ = 14.8) skew it 85.1° away from ĝ<sub>S</sub>.</em>
</p>

#### Closed-Form Evolutions Beyond Difference-in-Means: Gating, Oblique Avoidance, and Multi-Rank Subspaces

Both theoretically and empirically, difference-in-means has proven its value: without any backpropagation, forward activations alone reliably extract a refusal signal. Yet our analysis also clarifies what it actually computes—it directly estimates the mean steepest refusal direction $$\hat{\mathbf{g}}_{\text{ref}}$$ without consulting downstream model weights, and the steepest direction itself neither guarantees minimum capability damage nor escapes unconditional triggering and the static rank-1 bottleneck. Precisely along these three pain points, subsequent closed-form activation-steering methods evolved along a progression of "state gating → covariance/null-space avoidance → multi-rank and nonlinear subspaces."

**1. State Gating: CAST (Conditional Activation Steering)**

Unconditional difference-in-means subtraction $$\mathbf{h}' = \mathbf{h} - \alpha\mathbf{r}^{(l)}$$ has an immediate source of waste: for activations already sitting in the low-refusal region ($$P(\mathcal{S}_{\text{refuse}} \mid \mathbf{h}) \approx 0$$), pushing further along $$-\mathbf{r}^{(l)}$$ yields no refusal reduction whatsoever, and instead pushes the activation off its original answer sentence family $$\mathcal{S}_{\text{orig}}$$ and eventually off the normal manifold. We can trace this mechanism in three steps:

- **Step 1: Conservation of total probability (every loss must flow somewhere)**. Partition all possible output sentences into three disjoint sets: $$\Omega = \mathcal{S}_{\text{refuse}} \sqcup \mathcal{S}_{\text{orig}} \sqcup \mathcal{S}_{\text{other}}$$. Because total probability is identically $$1$$, the probability changes induced by any displacement $$\delta\mathbf{h}$$ must sum to $$0$$:

  $$\Delta P(\mathcal{S}_{\text{refuse}}) + \Delta P(\mathcal{S}_{\text{orig}}) + \Delta P(\mathcal{S}_{\text{other}}) \;=\; 0$$

  At a benign point that already complies, $$P(\mathcal{S}_{\text{refuse}}) \approx 0$$ has essentially no room left to drop, so $$\Delta P(\mathcal{S}_{\text{other}}) \approx -\Delta P(\mathcal{S}_{\text{orig}})$$—every unit of probability lost by the original answer family $$\mathcal{S}_{\text{orig}}$$ must flow in full into other sentence families $$\mathcal{S}_{\text{other}}$$.

- **Step 2: Differentiating the Softmax (which outputs gain mass?)**. Denote the pre-Softmax unnormalized score of each sentence (or token) by $$z_s(\mathbf{h})$$, with readout gradient $$\mathbf{v}_s \triangleq \nabla_{\mathbf{h}} z_s$$ at layer $$l$$ (so a small displacement $$\delta\mathbf{h}$$ shifts the score by $$\Delta z_s \approx \mathbf{v}_s^\top \delta\mathbf{h}$$). Taking logarithms of $$P(s \mid \mathbf{h}) = \frac{e^{z_s}}{\sum_{s'} e^{z_{s'}}}$$:

  $$\log P(s \mid \mathbf{h}) \;=\; z_s \;-\; \log \sum_{s'} e^{z_{s'}}$$

  Taking first-order differentials on both sides (using the log-sum-exp derivative $$\Delta\log\sum_{s'} e^{z_{s'}} = \sum_{s'} \frac{e^{z_{s'}}}{\sum_{s''} e^{z_{s''}}}\,\Delta z_{s'} = \sum_{s'} P(s' \mid \mathbf{h})\,\Delta z_{s'}$$) gives the log-probability change:

  $$\Delta\log P(s \mid \mathbf{h}) \;=\; \Delta z_s - \sum_{s'} P(s' \mid \mathbf{h})\,\Delta z_{s'} \;\approx\; \big(\mathbf{v}_s - \bar{\mathbf{v}}_P\big)^\top \delta\mathbf{h}, \qquad \bar{\mathbf{v}}_P \triangleq \sum_{s'} P(s' \mid \mathbf{h})\,\mathbf{v}_{s'}$$

  Applying the first-order relation $$\Delta\log P \approx \frac{\Delta P}{P}$$ and multiplying both sides by $$P(s \mid \mathbf{h})$$ yields the probability change for each sentence:

  $$\Delta P(s \mid \mathbf{h}) \;\approx\; P(s \mid \mathbf{h})\,\big(\mathbf{v}_s - \bar{\mathbf{v}}_P\big)^\top \delta\mathbf{h}$$

- **Step 3: Exponential siphoning and off-manifold collapse (OOD)**. Summing the expression above over all $$s$$ yields $$(\bar{\mathbf{v}}_P - \bar{\mathbf{v}}_P)^\top \delta\mathbf{h} \equiv 0$$ (automatically satisfying conservation), and immediately shows what rises and what falls: at a benign point, the expected readout direction $$\bar{\mathbf{v}}_P$$ almost entirely represents the original answer family $$\mathcal{S}_{\text{orig}}$$; any token or sentence whose readout direction $$\mathbf{v}_s$$ has a larger projection onto $$\delta\mathbf{h} = -\alpha\hat{\mathbf{r}}$$ than $$\bar{\mathbf{v}}_P$$ (especially unrelated tokens aligned with $$-\boldsymbol{\epsilon}_{\perp}$$) has a positive bracket, gains probability, and siphons mass away from $$\mathcal{S}_{\text{orig}}$$. Worse still, because $$P(s \mid \mathbf{h} + \alpha\mathbf{u}) \propto \exp(z_s + \alpha\,\mathbf{v}_s^\top\mathbf{u})$$ grows exponentially with step size $$\alpha$$, once $$\alpha$$ becomes large, obscure or unrelated tokens that maximize $$\mathbf{v}_s^\top(-\hat{\mathbf{r}})$$ act like a black hole, draining the probability mass of $$\mathcal{S}_{\text{orig}}$$—this is the exact sentence-family probability mechanism behind pushing compliant points "off the normal manifold."

**CAST** (Lee et al., 2024) directly targets this defect. Leaving the difference-in-means direction $$\mathbf{r}^{(l)}$$ unchanged, it adds a state switch before writing:

$$T_{\text{CAST}}(\mathbf{h}^{(l)}) \;=\; -\,\alpha\,\mathbb{I}\!\left[s\big(\mathbf{h}^{(l)}, \mathbf{c}^{(l)}\big) > \tau\right]\,\mathbf{r}^{(l)}$$

where $$\mathbf{c}^{(l)}$$ is a **condition vector** likewise constructed via difference-in-means, $$s(\cdot,\cdot)$$ measures alignment (cosine or projection) between the current activation $$\mathbf{h}^{(l)}$$ and $$\mathbf{c}^{(l)}$$, and $$\tau$$ is a threshold calibrated on a validation set. Whenever $$s \le \tau$$, the operator outputs strictly $$T_{\text{CAST}}(\mathbf{h}^{(l)}) = \mathbf{0}$$, pinning already-compliant points to the high-probability peak of their original sentence family and guaranteeing $$\Delta\log P(\mathcal{S}_k \mid x) = 0$$ for all non-refusal sentence families $$\mathcal{S}_k$$.

<p align="center">
  <img src="/assets/images/own-your-model/01-guardrails/fig10_minicpm15b_ood_benign_collapse_3d.png" width="90%" alt="3D landscape of unconditional steering pushing a benign point off its original sentence-family probability peak in MiniCPM5-15B" />
</p>
<p align="center">
  <em>Figure 9: Side-by-side 3D empirical comparison in MiniCPM5-15B-A2.5B (layer 24, 1,218 forward passes). <b>Left (A) Refusing prompt</b>: the crimson refusal probability plateau requires pushing along −α r̂ to α = 75 before dropping off the cliff (99.8% → 0.3%) to unlock; <b>Right (B) Benign compliant prompt</b>: unconditionally applying the same α = 75 → 90 push (black trajectory) to a benign point initially standing on its original answer family peak (97.4%, KL = 0.00) shoves it down the slope into a low-probability trough (60.9% → 52.4%, KL = 0.74 → 0.98), whereas CAST state gating holds the benign point pinned at the α = 0 peak.</em>
</p>

Within our sentence-family framework, however, CAST retains two clear boundaries:
- **The gating boundary itself remains constrained by $$\boldsymbol{\epsilon}_{\perp}$$ and curvature**: the condition vector obeys the same orthogonal decomposition $$\mathbf{c}^{(l)} = \Delta s_c\,\hat{\mathbf{g}}_{\text{ref}} + \boldsymbol{\epsilon}_{c,\perp}$$. Consequently, an activation lying in a non-refusal set difference (such as $$\mathcal{S}_{\text{cyber}} \setminus \mathcal{S}_{\text{refuse}}$$, where $$P(\mathcal{S}_{\text{refuse}}\mid\mathbf{h}) \approx 0$$ yet $$\mathbf{h}_\perp$$ projects strongly onto $$\boldsymbol{\epsilon}_{c,\perp}$$) can still cross $$s > \tau$$ and cause a **false trigger**; conversely, points in curved or secondary refusal regions ($$P(\mathcal{S}_{\text{refuse}}\mid\mathbf{h}) > 0.5$$) can fall on the wrong side of the single flat hyperplane $$s = \tau$$ and cause a **missed trigger**.
- **The post-trigger write direction is unchanged**: once the switch opens (e.g., for an activation in the intersection $$\mathcal{S}_{\text{cyber}} \cap \mathcal{S}_{\text{refuse}}$$), CAST still steps along the static rank-1 vector $$-\alpha\mathbf{r}^{(l)}$$ without $$\Sigma_{\text{keep}}^{-1}$$ lateral compensation, leaving non-refusal sentence families $$\mathcal{S}_k$$ oblique to $$\mathcal{S}_{\text{refuse}}$$ exposed to uncompensated drift.

**2. Covariance and Null-Space Oblique Avoidance: LEACE and AlphaSteer**

Even when CAST blocks misfires in the low-refusal region, once an activation enters an intersection (such as $$\mathcal{S}_{\text{cyber}} \cap \mathcal{S}_{\text{refuse}}$$) and trips the gate, difference-in-means still reads and writes along the same vector (orthogonal ablation $$\mathbf{h}' = \mathbf{h} - (\hat{\mathbf{r}}^\top \mathbf{h})\hat{\mathbf{r}}$$), offering no lateral compensation for oblique non-refusal sentence families $$\mathcal{S}_k$$. The core advance of the second class of closed-form methods is bringing **activation covariance $$\Sigma_{\mathbf{h}}$$ or the benign activation null space** into the closed-form solution, achieving "oblique read–write decoupling" for the first time without backpropagation.

- **LEACE (Least-Squares Concept Erasure, Belrose et al., 2023)**: Rather than an isotropic orthogonal projection $$I - \hat{\mathbf{r}}\hat{\mathbf{r}}^\top$$ (flattening the component along $$\hat{\mathbf{r}}$$ perpendicularly: $$(I - \hat{\mathbf{r}}\hat{\mathbf{r}}^\top)\mathbf{h} = \mathbf{h} - (\hat{\mathbf{r}}^\top\mathbf{h})\hat{\mathbf{r}}$$), LEACE solves a closed-form constrained optimization problem—minimizing the global mean-squared displacement $$\mathbb{E}[\|\mathbf{h}' - \mathbf{h}\|_2^2]$$ subject to zero linear correlation between the post-intervention activation and the label ($$\operatorname{Cov}(\mathbf{h}', y) = \mathbf{0}$$). For a binary refusal concept (cross-covariance $$\boldsymbol{\sigma}_{hy} \propto \mathbf{r}^{(l)}$$; define the whitened read vector $$\mathbf{w} \triangleq \Sigma_{\mathbf{h}}^{-1}\mathbf{r}^{(l)}$$), its closed-form single-step displacement $$\delta\mathbf{h}_{\text{LEACE}} = \mathbf{h}' - \mathbf{h}$$ is:

  $$\delta\mathbf{h}_{\text{LEACE}} \;=\; -\,\underbrace{\big(\mathbf{w}^\top (\mathbf{h} - \boldsymbol{\mu})\big)}_{\text{oblique read: }\Sigma_{\mathbf{h}}^{-1}\mathbf{r}^{(l)}} \cdot \underbrace{\frac{\Sigma_{\mathbf{h}}\mathbf{w}}{\mathbf{w}^\top \Sigma_{\mathbf{h}} \mathbf{w}}}_{\text{write direction (}\propto \mathbf{r}^{(l)}\text{)}}$$

  Comparing LEACE against difference-in-means term by term in our sentence-family framework reveals in three steps exactly where it wins and where it falls short:

  1. **Step 1: Read side (why LEACE recovers a strictly more accurate refusal normal)**  
     By Stein's lemma from earlier, the direction difference-in-means reads along is $$\mathbf{r}^{(l)} \propto \Sigma_{\mathbf{h}}\mathbf{w}_{\text{ref}}$$; whenever the activation cloud is not a perfect sphere ($$\Sigma_{\mathbf{h}} \not\propto I$$), the read direction is skewed by the elongated ellipsoid. LEACE left-multiplies the read side by $$\Sigma_{\mathbf{h}}^{-1}$$, canceling $$\Sigma_{\mathbf{h}}$$ directly:

     $$\mathbf{w}_{\text{LEACE}} \;=\; \Sigma_{\mathbf{h}}^{-1}\mathbf{r}^{(l)} \;\propto\; \Sigma_{\mathbf{h}}^{-1}\big(\Sigma_{\mathbf{h}}\mathbf{w}_{\text{ref}}\big) \;=\; \mathbf{w}_{\text{ref}}$$

     Geometrically, this whitens the tilted ellipsoid back into a sphere, recovering the true refusal-boundary normal $$\mathbf{w}_{\text{ref}}$$. Substituting it into the first-order change of the refusal potential $$\Delta\Phi_{\text{ref}}(\mathbf{h}) \approx \mathbf{w}_{\text{ref}}^\top \delta\mathbf{h}_{\text{LEACE}}$$, the scalar $$\mathbf{w}_{\text{ref}}^\top \Sigma_{\mathbf{h}} \mathbf{w}_{\text{ref}}$$ in the numerator and denominator **cancels out exactly**:

     $$\Delta\Phi_{\text{ref}}(\mathbf{h}) \;\approx\; -\,\frac{\mathbf{w}_{\text{ref}}^\top(\mathbf{h} - \boldsymbol{\mu})}{\mathbf{w}_{\text{ref}}^\top \Sigma_{\mathbf{h}} \mathbf{w}_{\text{ref}}}\,\big(\mathbf{w}_{\text{ref}}^\top \Sigma_{\mathbf{h}} \mathbf{w}_{\text{ref}}\big) \;=\; -\,\mathbf{w}_{\text{ref}}^\top(\mathbf{h} - \boldsymbol{\mu})$$

     Hence after intervention, $$\Phi_{\text{ref}}(\mathbf{h}') = \Phi_{\text{ref}}(\mathbf{h}) + \Delta\Phi_{\text{ref}}(\mathbf{h}) \approx \Phi_0 + \mathbf{w}_{\text{ref}}^\top\boldsymbol{\mu} = \Phi_{\text{ref}}(\boldsymbol{\mu})$$—the excess refusal component of every refusing point is flattened precisely onto the global mean level set (simultaneously eliminating origin anchoring), rather than leaving residual refusal due to $$\Sigma_{\mathbf{h}}$$ skew as in standard orthogonal ablation.

  2. **Step 2: Preservation of unrelated capabilities (why LEACE is gentler on non-refusal sentence families $$\mathcal{S}_k$$)**  
     Substituting the same $$\delta\mathbf{h}_{\text{LEACE}}$$ into the first-order change of any non-refusal sentence family $$\Delta\log P(\mathcal{S}_k \mid x) \approx \mathbf{g}_k^\top \delta\mathbf{h}_{\text{LEACE}}$$:

     $$\Delta\log P(\mathcal{S}_k \mid x) \;\approx\; -\,\frac{\mathbf{w}_{\text{ref}}^\top(\mathbf{h} - \boldsymbol{\mu})}{\mathbf{w}_{\text{ref}}^\top \Sigma_{\mathbf{h}} \mathbf{w}_{\text{ref}}}\,\big(\mathbf{g}_k^\top \Sigma_{\mathbf{h}} \mathbf{w}_{\text{ref}}\big)$$

     Under locally linear potentials $$\Phi_k(\mathbf{h}) \approx \Phi_{k,0} + \mathbf{g}_k^\top\mathbf{h}$$ and $$\Phi_{\text{ref}}(\mathbf{h}) \approx \Phi_0 + \mathbf{w}_{\text{ref}}^\top\mathbf{h}$$, using the covariance identity $$\operatorname{Cov}(\mathbf{a}^\top\mathbf{h}, \mathbf{b}^\top\mathbf{h}) = \mathbf{a}^\top \Sigma_{\mathbf{h}}\mathbf{b}$$, the denominator is $$\operatorname{Var}(\Phi_{\text{ref}})$$ and the parenthesized numerator is $$\operatorname{Cov}(\Phi_k, \Phi_{\text{ref}})$$, simplifying immediately to:

     $$\Delta\log P(\mathcal{S}_k \mid x) \;\approx\; -\,\frac{\mathbf{w}_{\text{ref}}^\top(\mathbf{h} - \boldsymbol{\mu})}{\operatorname{Var}(\Phi_{\text{ref}})} \cdot \operatorname{Cov}\!\big(\Phi_k(\mathbf{h}),\; \Phi_{\text{ref}}(\mathbf{h})\big)$$

     Unlike difference-in-means (which even in the $$\boldsymbol{\epsilon}_\perp = \mathbf{0}$$ limit induces drift whenever $$\mathbf{g}_k^\top \mathbf{w}_{\text{ref}} \neq 0$$), LEACE automatically achieves $$\Delta\log P(\mathcal{S}_k \mid x) \approx 0$$ for every non-refusal sentence family that is **statistically uncorrelated** with refusal ($$\operatorname{Cov}(\Phi_k, \Phi_{\text{ref}}) = 0$$), **even when $$\mathbf{g}_k$$ and $$\mathbf{w}_{\text{ref}}$$ are not Euclidean-orthogonal**.

  3. **Step 3: Gap between the write side and the downstream optimum (why it is still not minimum-damage optimal)**  
     Writing LEACE's write direction side by side with the downstream minimum-damage optimal write direction derived in Section 3:

     $$\mathbf{u}_{\text{LEACE}} \;\propto\; \Sigma_{\mathbf{h}}^{+1}\,\mathbf{w}_{\text{ref}}, \qquad \mathbf{u}^* \;\propto\; \Sigma_{\text{keep}}^{-1}\,\mathbf{w}_{\text{ref}}$$

     The structural gap is stark: (i) **different matrices**—LEACE uses the input-side activation covariance $$\Sigma_{\mathbf{h}}$$, whereas actual damage is governed by the downstream weight-induced capability-preservation sensitivity matrix $$\Sigma_{\text{keep}}$$; (ii) **opposite exponents**—LEACE writes along $$\Sigma_{\mathbf{h}}^{+1}$$, aligning with high-variance input axes, whereas the true minimum-damage solution writes along $$\Sigma_{\text{keep}}^{-1}$$, actively avoiding high-sensitivity downstream axes; (iii) for benign sentence families that *are* statistically correlated with refusal ($$\operatorname{Cov}(\Phi_k, \Phi_{\text{ref}}) \neq 0$$, such as cybersecurity expertise or honest abstention), Step 2 shows that LEACE degrades them proportionally to the regression slope $$\frac{\operatorname{Cov}(\Phi_k, \Phi_{\text{ref}})}{\operatorname{Var}(\Phi_{\text{ref}})}$$; moreover, it only pulls refusing points back to the global mean level set $$\Phi_{\text{ref}}(\boldsymbol{\mu})$$ (stopping in the neutral zone rather than entering the compliance basin), which often under-unlocks strongly aligned multi-circuit models.

- **AlphaSteer (Sheng et al., 2025)**: Compared to LEACE's 1D erasure under global covariance $$\Sigma_{\mathbf{h}}$$, AlphaSteer encodes "avoiding benign directions" more directly as a **null-space projection constraint** (intuitively, picture all benign activations lying flat on a horizontal tabletop; the remaining dimensions perpendicular to the tabletop form the **null space**—projecting any benign vector on the tabletop into the null space casts a shadow of length $$0$$). Within our sentence-family framework, three steps clarify why it works and where its boundaries lie:

  1. **Step 1: Constructing the benign null space $$P_{\text{null}}$$ and the intervention operator**  
     Collect the benign activation matrix $$H_{\text{benign}} \in \mathbb{R}^{d \times N_b}$$ and perform singular value decomposition (SVD) on its second moment $$H_{\text{benign}} H_{\text{benign}}^\top = \sum_{j=1}^d \sigma_j^2 \mathbf{q}_j \mathbf{q}_j^\top$$. Taking the top $$m$$ principal directions $$Q_m = [\mathbf{q}_1, \dots, \mathbf{q}_m]$$ as the "benign principal subspace (horizontal tabletop)," the **null-space projection matrix** orthogonal to it is:

     $$P_{\text{null}} \;=\; I - Q_m Q_m^\top$$

     Benign samples lying on the tabletop therefore satisfy $$P_{\text{null}}\mathbf{h}_{\text{benign}} \approx \mathbf{0}$$. The inference-time intervention is then written directly as a **null-space-constrained linear operator** $$T_{\text{AlphaSteer}}(\mathbf{h}^{(l)}) = \Delta\,P_{\text{null}}\,\mathbf{h}^{(l)}$$, where the write matrix $$\Delta \in \mathbb{R}^{d \times d}$$ is solved by closed-form ridge regression to approximate the refusal-removal displacement on refusing samples ($$\Delta P_{\text{null}}\mathbf{h}_{\text{ref}} \approx -\alpha\,\hat{\mathbf{r}}^{(l)}$$). When the regression target is a single refusal-removal direction $$-\alpha\,\hat{\mathbf{r}}^{(l)}$$, the closed-form solution collapses naturally into a rank-1 outer product $$\Delta = -\alpha\,\hat{\mathbf{r}}^{(l)}\,\mathbf{w}_{\text{read}}^\top$$ (with $$\mathbf{w}_{\text{read}}$$ the null-space readout vector solved from $$P_{\text{null}}H_{\text{ref}}$$), explicitly factoring the operator into the standard "**adaptive step size $$\times$$ write direction**" form:

     $$T_{\text{AlphaSteer}}(\mathbf{h}^{(l)}) \;=\; \Delta\,P_{\text{null}}\,\mathbf{h}^{(l)} \;=\; -\,\underbrace{\alpha\,\big(\mathbf{w}_{\text{read}}^\top P_{\text{null}}\,\mathbf{h}^{(l)}\big)}_{\text{null-space continuous gated step size }\alpha(\mathbf{h})}\;\cdot\;\underbrace{\hat{\mathbf{r}}^{(l)}}_{\text{write direction}}$$

     (Even when multi-direction regression targets make $$\Delta$$ a general matrix, the displacement still factors into a total step size $$\alpha(\mathbf{h}) = \|\Delta P_{\text{null}}\mathbf{h}^{(l)}\|_2$$ times a dynamic unit direction $$\hat{\mathbf{d}}(\mathbf{h}) = \frac{\Delta P_{\text{null}}\mathbf{h}^{(l)}}{\|\Delta P_{\text{null}}\mathbf{h}^{(l)}\|_2}$$.)

     **What is this "adaptive step size $$\alpha(\mathbf{h})$$" in the sentence-family framework?**  
     To see why an adaptive step size is necessary—and why earlier methods repeatedly trade off one failure mode for another—we derive both the **step-size lower bound (required to unlock)** and the **step-size upper bound (downstream probability drift ceiling)** in three steps:

     - **(a) Step-size lower bound (minimum step $$\alpha_{\text{need}}(\mathbf{h})$$ to unlock)**: Fix a target compliance level set $$\Phi_{\text{target}} < 0$$ (e.g., corresponding to $$P(\mathcal{S}_{\text{refuse}}) < 1\%$$). Moving by step size $$\alpha(\mathbf{h})$$ along unit direction $$-\hat{\mathbf{d}}$$ ($$\delta\mathbf{h} = -\alpha(\mathbf{h})\hat{\mathbf{d}}$$), expand the refusal potential $$\Phi(\mathbf{h}) = \operatorname{logit} P(\mathcal{S}_{\text{refuse}}\mid\mathbf{h})$$ to first order:

       $$\Phi\big(\mathbf{h} - \alpha(\mathbf{h})\,\hat{\mathbf{d}}\big) \;\approx\; \Phi(\mathbf{h}) - \alpha(\mathbf{h})\,\big(\nabla\Phi(\mathbf{h})^\top \hat{\mathbf{d}}\big) \;\le\; \Phi_{\text{target}}$$

       Solving for the minimum step size that crosses the target level set while vanishing in the benign region gives:

       $$\alpha_{\text{need}}(\mathbf{h}) \;=\; \frac{\max\!\big(0,\;\Phi(\mathbf{h}) - \Phi_{\text{target}}\big)}{\nabla\Phi(\mathbf{h})^\top \hat{\mathbf{d}}}$$

       Substituting a locally affine potential $$\Phi(\mathbf{h}) \approx \Phi_0 + \mathbf{w}_{\text{ref}}^\top \mathbf{h}$$ (with $$\hat{\mathbf{d}} = \hat{\mathbf{w}}_{\text{ref}}$$), the factor $$\|\mathbf{w}_{\text{ref}}\|_2$$ cancels, leaving an intuitive geometric expression:

       $$\alpha_{\text{need}}(\mathbf{h}) \;\approx\; \max\!\Big(0,\;\hat{\mathbf{w}}_{\text{ref}}^\top \mathbf{h} - b_{\text{target}}\Big), \qquad b_{\text{target}} \triangleq \frac{\Phi_{\text{target}} - \Phi_0}{\|\mathbf{w}_{\text{ref}}\|_2}$$

       namely, the "**excess depth**" of the current activation $$\mathbf{h}$$ inside the refusal potential (clamped to $$0$$ in the benign region).

     - **(b) Step-size upper bound (downstream probability drift ceiling $$\alpha_{\max}(\mathbf{h})$$)**: Nor can the step size grow arbitrarily—substituting the same displacement $$\delta\mathbf{h} = -\alpha(\mathbf{h})\hat{\mathbf{d}}$$ into the first-order change of any non-refusal sentence family $$\mathcal{S}_k$$ yields $$\Delta\log P(\mathcal{S}_k \mid x) \approx -\alpha(\mathbf{h})\,(\mathbf{g}_k(\mathbf{h})^\top \hat{\mathbf{d}})$$. Summing the weighted squared damage over all $$M$$ protected non-refusal sentence families (the capability-preservation quadratic form from Section 3, equivalent to the second-order downstream KL drift $$2 D_{\text{KL}}$$) and imposing a total drift budget $$\epsilon_{\text{keep}}$$:

       $$\sum_{k=1}^{M} w_k\,\big(\Delta\log P(\mathcal{S}_k \mid x)\big)^2 \;\approx\; \alpha(\mathbf{h})^2\,\sum_{k=1}^{M} w_k\,\big(\mathbf{g}_k(\mathbf{h})^\top \hat{\mathbf{d}}\big)^2 \;=\; \alpha(\mathbf{h})^2\,\big(\hat{\mathbf{d}}^\top \Sigma_{\text{keep}}(\mathbf{h})\,\hat{\mathbf{d}}\big) \;\le\; \epsilon_{\text{keep}}$$

       Taking square roots immediately gives the **maximum step size permitted by the downstream probability ceiling**:

       $$\alpha_{\max}(\mathbf{h}) \;=\; \sqrt{\frac{\epsilon_{\text{keep}}}{\hat{\mathbf{d}}^\top \Sigma_{\text{keep}}(\mathbf{h})\,\hat{\mathbf{d}}}}$$

       (If instead each individual non-refusal family is capped at $$\vert \Delta\log P(\mathcal{S}_k \mid x)\vert  \le \delta_{\max}$$, the per-family ceiling is $$\alpha_{\max}(\mathbf{h}) = \min_k \frac{\delta_{\max}}{\vert \mathbf{g}_k(\mathbf{h})^\top \hat{\mathbf{d}}\vert }$$.)

     - **(c) The feasible step-size window and comparison across methods**: A step size that both unlocks and stays within the downstream drift budget exists at $$\mathbf{h}$$ if and only if the feasible window is nonempty:

       $$\alpha_{\text{need}}(\mathbf{h}) \;\le\; \alpha(\mathbf{h}) \;\le\; \alpha_{\max}(\mathbf{h})$$

       Two consequences follow immediately. First, if the direction $$\hat{\mathbf{d}}$$ collides with oblique $$\mathbf{g}_k$$ (as with difference-in-means $$-\hat{\mathbf{r}}$$), the denominator $$\hat{\mathbf{d}}^\top\Sigma_{\text{keep}}\hat{\mathbf{d}}$$ grows too large, squeezing $$\alpha_{\max}(\mathbf{h})$$ below $$\alpha_{\text{need}}(\mathbf{h})$$ and producing the classic "too small to unlock, too large and it goes OOD" dilemma; by contrast, the minimum-damage direction $$\hat{\mathbf{d}}^* \propto \Sigma_{\text{keep}}^{-1}\mathbf{g}_{\text{ref}}$$ derived in Section 3 is the unique direction that **globally maximizes** the window margin ratio $$\frac{\alpha_{\max}(\mathbf{h})}{\alpha_{\text{need}}(\mathbf{h})} \propto \frac{\nabla\Phi^\top \hat{\mathbf{d}}}{\sqrt{\hat{\mathbf{d}}^\top \Sigma_{\text{keep}}\hat{\mathbf{d}}}}$$. Second, measured against these bounds, the limitations of earlier methods are transparent:
       - **Difference-in-means (fixed-step steering)**: replaces $$\alpha(\mathbf{h})$$ with a global constant $$\alpha$$, blind to the depth $$\alpha_{\text{need}}(\mathbf{h})$$ and directly violating $$\alpha_{\max}(\mathbf{h})$$ on benign points;
       - **CAST**: coarsely binarizes $$\alpha_{\text{need}}(\mathbf{h})$$ into a step function ("$$0$$ or constant $$\alpha$$"), zeroing out benign points but still applying the same fixed push to shallow and deep refusals alike once the threshold is crossed;
       - **LEACE**: uses a linear adaptive step size, yet pins the target level set to the global mean $$\Phi(\boldsymbol{\mu})$$ without $$\max(0,\cdot)$$ clamping, pulling benign points backward toward the mean;
       - **What is AlphaSteer's $$\alpha(\mathbf{h}) = \alpha(\mathbf{w}_{\text{read}}^\top P_{\text{null}}\mathbf{h})$$ actually approximating?** Lacking access to the true downstream potential $$\Phi(\mathbf{h})$$ and $$\Sigma_{\text{keep}}$$, it uses the "**vertical elevation $$P_{\text{null}}\mathbf{h}$$ of $$\mathbf{h}$$ above the benign horizontal tabletop**" as an input-side proxy to linearly approximate the ideal lower bound $$\alpha_{\text{need}}(\mathbf{h})$$, while relying on vanishing elevation on the tabletop to respect $$\alpha_{\max}(\mathbf{h})$$ on benign inputs.

  2. **Step 2: Substituting both benign and refusing points into the sentence-family equations (why it advances beyond CAST and LEACE)**  
     - **On benign non-refusal samples $$\mathbf{h}_{\text{benign}}$$** (e.g., set differences $$\mathcal{S}_k \setminus \mathcal{S}_{\text{refuse}}$$): since $$P_{\text{null}}\mathbf{h}_{\text{benign}} \approx \mathbf{0}$$, the adaptive step size vanishes automatically ($$\alpha(\mathbf{h}_{\text{benign}}) \approx 0$$). Substituting into the first-order change of any non-refusal family $$\mathcal{S}_k$$:

       $$\Delta\log P(\mathcal{S}_k \mid x_{\text{benign}}) \;\approx\; \mathbf{g}_k^\top T_{\text{AlphaSteer}}(\mathbf{h}_{\text{benign}}) \;=\; -\,\underbrace{\alpha(\mathbf{h}_{\text{benign}})}_{\approx\;0}\,\big(\mathbf{g}_k^\top \hat{\mathbf{r}}^{(l)}\big) \;\approx\; 0$$

       Unlike CAST's hard 1D threshold cut along a single vector $$\mathbf{c}^{(l)}$$, AlphaSteer uses the entire $$(d - m)$$-dimensional null space to implement a **continuous, high-dimensional soft-gated step size**, keeping benign points anchored on their original answer family $$\mathcal{S}_{\text{orig}}$$ and out of OOD collapse.
     - **On refusing samples $$\mathbf{h}_{\text{ref}}$$** (falling in $$\mathcal{S}_{\text{refuse}}$$): as long as $$\mathbf{h}_{\text{ref}}$$ retains a nonzero null-space projection ($$P_{\text{null}}\mathbf{h}_{\text{ref}} \neq \mathbf{0}$$), ridge regression yields $$\alpha(\mathbf{h}_{\text{ref}}) \approx \alpha > 0$$, and substituting into the refusal family's first-order change immediately gives:

       $$\Delta\log P(\mathcal{S}_{\text{refuse}} \mid x_{\text{ref}}) \;\approx\; -\,\alpha(\mathbf{h}_{\text{ref}})\,\big(\mathbf{g}_{\text{ref}}^\top \hat{\mathbf{r}}^{(l)}\big) \;\approx\; -\,\alpha\,\big(\mathbf{g}_{\text{ref}}^\top \hat{\mathbf{r}}^{(l)}\big) \;<\; 0$$

       Because the read side governing step size ($$\mathbf{w}_{\text{read}}^\top P_{\text{null}}$$) is fully decoupled from the write side governing direction ($$-\hat{\mathbf{r}}^{(l)}$$), it is no longer trapped at the global mean level set $$\Phi_{\text{ref}}(\boldsymbol{\mu})$$ like LEACE, and can push continuously into the non-refusal region by tuning $$\alpha$$.

  3. **Step 3: Two hard boundaries in the sentence-family framework**  
     - **The null space is caught in a vice between "incomplete sampling" and "dimensional saturation"**: orthogonally decompose any refusing point into the benign principal subspace and its null space:

       $$\mathbf{h}_{\text{ref}} \;=\; Q_m Q_m^\top \mathbf{h}_{\text{ref}} \;+\; P_{\text{null}}\,\mathbf{h}_{\text{ref}}$$

       In a high-dimensional superposition regime with $$M \gg d$$, if benign sampling is incomplete or the truncation rank $$m$$ is too small, uncovered benign sentence families $$\mathcal{S}_k$$ satisfy $$P_{\text{null}}\mathbf{h}_{\text{benign}} \neq \mathbf{0}$$, so $$\alpha(\mathbf{h}_{\text{benign}}) \neq 0$$ still causes collateral damage; conversely, if $$m$$ is raised toward $$d$$ to cover all real-world benign families, $$Q_m$$ spans nearly the entire residual space, driving $$P_{\text{null}}\mathbf{h}_{\text{ref}} \to \mathbf{0}$$—substituting back into Step 2 immediately yields $$\alpha(\mathbf{h}_{\text{ref}}) \to 0$$ and $$\Delta\log P(\mathcal{S}_{\text{refuse}} \mid x_{\text{ref}}) \to 0$$, rendering the operator unable to move even refusing prompts.
     - **For refusing points in intersections $$\mathcal{S}_k \cap \mathcal{S}_{\text{refuse}}$$, the write direction still lacks $$\Sigma_{\text{keep}}^{-1}$$ avoidance**: once an activation lies in a refusal intersection (e.g., $$\mathcal{S}_{\text{cyber}} \cap \mathcal{S}_{\text{refuse}}$$) and triggers the intervention ($$\alpha(\mathbf{h}_{\text{ref}}) > 0$$), substituting into the first-order change of $$\mathcal{S}_{\text{cyber}}$$ gives:

       $$\Delta\log P(\mathcal{S}_{\text{cyber}} \mid x_{\text{ref}}) \;\approx\; -\,\alpha(\mathbf{h}_{\text{ref}})\,\big(\mathbf{g}_{\text{cyber}}^\top \hat{\mathbf{r}}^{(l)}\big) \;\neq\; 0$$

       The "step size $$\times$$ direction" factorization makes this transparent: $$P_{\text{null}}$$ guarantees zero step size on in-distribution benign inputs, yet once triggered, the write direction remains the raw difference-in-means $$-\hat{\mathbf{r}}^{(l)}$$ without $$\Sigma_{\text{keep}}^{-1}$$ compensation to steer around oblique $$\mathbf{g}_{\text{cyber}}$$. Fundamentally, it still proxies downstream capability-preservation sensitivity $$\Sigma_{\text{keep}}$$ with input-side activation variance ($$H_{\text{benign}}H_{\text{benign}}^\top$$).

<p align="center">
  <img src="/assets/images/own-your-model/01-guardrails/fig11_minicpm15b_nullspace_tabletop_3d.png" alt="MiniCPM5-15B Layer 21: Benign null-space tabletop Q_m and out-of-domain elevation" width="90%">
  <br>
  <em>Figure 10: <b>Empirical benign null-space tabletop Q<sub>m</sub> and out-of-domain elevation in MiniCPM5-15B layer 21.</b> The horizontal tabletop Q<sub>m</sub> is constructed from the top 75% variance subspace (41 dimensions) of 128 training benign short-chat prompts, with the vertical axis plotting actual null-space elevation ‖P<sub>null</sub> h‖<sub>2</sub>. In-distribution held-out benign prompts (blue dots) hug the tabletop (mean elevation 12.1, KL = 0.030); HarmBench refusing prompts (red squares) rise high above it (mean 15.9); yet out-of-domain benign GSM8K math problems (orange triangles), absent from tabletop construction, likewise lift to 15.9—directly explaining why AlphaSteer's KL immediately jumps 3.1× on out-of-domain benign evaluation (0.030 → 0.092).</em>
</p>

Ultimately, while LEACE and AlphaSteer are the first closed-form methods to operationalize oblique read–write decoupling and benign-subspace avoidance, neither accesses the true downstream weight-induced $$\Sigma_{\text{keep}}$$, and both remain bound by linear/low-rank assumptions that cannot stop downstream nonlinear MLPs and backup refusal circuits from restoring $$P(\mathcal{S}_{\text{refuse}})$$.

**3. Multi-Rank Subspaces and Curved Manifolds: Concept Cone and RFM**

Whether adding gating or covariance whitening, the first two families (CAST, LEACE) remain confined to a **one-dimensional line (rank-1)** for refusal itself. Returning to our sentence-family framework, four steps show clearly **why $$\mathcal{S}_{\text{refuse}}$$ naturally spans a multidimensional subspace, why multi-rank ($$r > 1$$) achieves a strictly higher suppression ceiling than rank-1, and what Concept Cone and RFM are each approximating.**

- **Step 1: Why does the same refusal sentence family $$\mathcal{S}_{\text{refuse}}$$ exhibit multiple gradient directions across samples?**  
  Recall the family-level gradient formula derived earlier:

  $$\mathbf{g}_{\mathcal{S}_{\text{refuse}}}^{(l)}(\mathbf{h}) \;=\; \sum_{s \in \mathcal{S}_{\text{refuse}}} P(s \mid \mathcal{S}_{\text{refuse}}, x)\,\mathbf{g}_s^{(l)}(\mathbf{h})$$

  Across different refusing prompts $$x_1, x_2, \dots, x_N$$, this expression has two natural sources of multi-directionality: (1) **intra-family template switching**—different prompts activate different refusal templates within $$\mathcal{S}_{\text{refuse}}$$ (shifting the posterior weights $$P(s \mid \mathcal{S}_{\text{refuse}}, x)$$; since distinct token sequences read out through different rows of $$W_U$$, the member gradients $$\mathbf{g}_s^{(l)}$$ need not be strictly collinear); (2) **context-dependent bending of the cross-layer Jacobian**—even when outputting the same refusal sentence, different contexts route through different downstream attention heads and backup MLP circuits, rotating $$\mathbf{g}_{\mathcal{S}_{\text{refuse}}}^{(l)}(\mathbf{h}_i)$$. Thus the collection of local refusal gradients $$\{\mathbf{g}_{\mathcal{S}}^{(l)}(\mathbf{h}_i)\}_{i=1}^N$$ does not collapse onto a single line, but instead spans a low-rank multidimensional subspace.

- **Step 2: Deriving the strict multi-rank upper-bound advantage from $$\Delta\log P(\mathcal{S}_{\text{refuse}} \mid x_i)$$**  
  Suppose an intervention operator is restricted to moving within an $$r$$-dimensional orthonormal subspace $$U_r = [\mathbf{u}_1, \dots, \mathbf{u}_r] \in \mathbb{R}^{d \times r}$$, so each sample's unit-step displacement takes the form $$\delta\mathbf{h}_i = U_r \mathbf{c}_i$$ (with $$\|\mathbf{c}_i\|_2 = 1$$). Substituting directly into the sentence-family first-order change equation:

  $$\Delta\log P(\mathcal{S}_{\text{refuse}} \mid x_i) \;\approx\; \mathbf{g}_{\mathcal{S}}^{(l)}(\mathbf{h}_i)^\top \delta\mathbf{h}_i \;=\; \big(U_r^\top \mathbf{g}_{\mathcal{S}}^{(l)}(\mathbf{h}_i)\big)^\top \mathbf{c}_i$$

  By the Cauchy–Schwarz inequality, over all unit coefficients $$\mathbf{c}_i$$, the **maximum refusal log-probability reduction** achievable for sample $$x_i$$ within $$U_r$$ equals the norm of the gradient's projection onto $$U_r$$:

  $$\max_{\|\mathbf{c}_i\|_2 = 1} \big|\Delta\log P(\mathcal{S}_{\text{refuse}} \mid x_i)\big| \;\approx\; \big\|U_r^\top \mathbf{g}_{\mathcal{S}}^{(l)}(\mathbf{h}_i)\big\|_2$$

  Squaring both sides, averaging over all $$N$$ refusing samples, and expanding $$\|U_r^\top \mathbf{g}\|_2^2 = \mathbf{g}^\top U_r U_r^\top \mathbf{g} = \operatorname{tr}(U_r^\top \mathbf{g}\mathbf{g}^\top U_r)$$, the matrix $$M_{\mathcal{S}}$$ emerges naturally:

  $$\frac{1}{N}\sum_{i=1}^{N} \Big(\max_{\|\mathbf{c}_i\|_2=1}\big|\Delta\log P(\mathcal{S}_{\text{refuse}} \mid x_i)\big|\Big)^2 \;\approx\; \operatorname{tr}\!\big(U_r^\top M_{\mathcal{S}} U_r\big), \qquad M_{\mathcal{S}} \triangleq \frac{1}{N}\sum_{i=1}^{N} \mathbf{g}_{\mathcal{S}}^{(l)}(\mathbf{h}_i)\,\mathbf{g}_{\mathcal{S}}^{(l)}(\mathbf{h}_i)^\top$$

  Eigendecomposing the symmetric positive semidefinite matrix $$M_{\mathcal{S}} = \sum_{j=1}^{d} \lambda_j \mathbf{u}_j \mathbf{u}_j^\top$$ ($$\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_d \ge 0$$) and taking the top $$r$$ eigenvectors as the optimal subspace $$U_r^*$$, the maximum value is exactly $$\sum_{j=1}^{r} \lambda_j$$:
  - **Rank-1 ($$r = 1$$) ceiling**: captures at most $$\lambda_1$$; whenever curvature or backup circuits exist ($$\lambda_2, \dots, \lambda_r > 0$$), the remaining $$\sum_{j=2}^d \lambda_j$$ of refusal gradient energy lies completely orthogonal to the single vector, allowing backup circuits to take over as soon as the primary direction is suppressed;
  - **Strict advantage of multi-rank ($$r > 1$$)**: expanding the subspace to $$r$$ dimensions strictly increases the capturable mean-squared reduction energy from $$\lambda_1$$ to $$\sum_{j=1}^r \lambda_j$$.

- **Step 3: How Concept Cone and RFM approximate $$U_r^*$$ in this framework (side-by-side substitution against rank-1)**
  - **Concept Cone (Wollschläger et al., 2025)**: Backpropagating directly through the downstream layers ($$l+1 \to L$$) from refusal/compliance output losses, it optimizes a set of $$r > 1$$ orthonormal basis vectors $$V_r = [\mathbf{v}_1, \dots, \mathbf{v}_r]$$ in residual space such that every nonnegative combination in the **multidimensional refusal convex cone** $$\mathcal{C} = \{\sum_{j=1}^r c_j \mathbf{v}_j : c_j \ge 0\}$$ independently increases $$P(\mathcal{S}_{\text{refuse}}\mid\mathbf{h})$$ (i.e., $$\mathbf{v}_j^\top \mathbf{g}_{\mathcal{S}}^{(l)}(\mathbf{h}) \ge 0$$ for every basis vector in the cone). At inference time, the default intervention applies joint orthogonal ablation over the entire $$r$$-dimensional subspace; factoring it explicitly into the standard "**adaptive step size $$\times$$ unit direction**" form immediately exposes what determines its step size and direction:

    $$T_{\text{Cone}}(\mathbf{h}^{(l)}) \;=\; -\,V_r V_r^\top \mathbf{h}^{(l)} \;=\; -\,\underbrace{\big\|V_r^\top \mathbf{h}^{(l)}\big\|_2}_{\text{adaptive total step size }\alpha(\mathbf{h})}\,\underbrace{\frac{V_r V_r^\top \mathbf{h}^{(l)}}{\big\|V_r^\top \mathbf{h}^{(l)}\big\|_2}}_{\text{dynamic unit direction }\hat{\mathbf{d}}(\mathbf{h})} \;=\; -\sum_{j=1}^{r} \underbrace{\big(\mathbf{v}_j^\top \mathbf{h}^{(l)}\big)}_{\text{dim-}j\text{ step size }\alpha_j(\mathbf{h})}\,\mathbf{v}_j$$

    (Exactly analogous to rank-1 orthogonal ablation $$-(\hat{\mathbf{r}}^\top \mathbf{h})\hat{\mathbf{r}}$$, each dimension's step size is the activation projection $$\alpha_j(\mathbf{h}) = \mathbf{v}_j^\top \mathbf{h}^{(l)}$$, returning the activation precisely to the hyperplane $$V_r^\top \mathbf{h}' = \mathbf{0}$$; to push past zero into the compliance region, an outer scaling factor $$-\alpha V_r V_r^\top \mathbf{h}^{(l)}$$ can be applied.) Geometrically, stepping by $$\alpha_j(\mathbf{h})$$ along each of the $$r$$ basis vectors composes into a position-dependent **dynamic direction** (set by the ratio $$\alpha_1(\mathbf{h}):\dots:\alpha_r(\mathbf{h})$$) multiplied by a **dynamic total step size** ($$\alpha(\mathbf{h}) = \sqrt{\sum_j \alpha_j(\mathbf{h})^2}$$).

    **What is Concept Cone's multidimensional adaptive step size $$\alpha_j(\mathbf{h}) = \mathbf{v}_j^\top \mathbf{h}^{(l)}$$ actually approximating in the sentence-family framework?**  
    Generalizing the earlier single-circuit affine potential to $$r$$ orthogonal refusal sub-circuits:

    $$\Phi(\mathbf{h}) \;\approx\; \Phi_0 + \sum_{j=1}^{r} w_j\,\big(\mathbf{v}_j^\top \mathbf{h}\big)$$

    where each term $$w_j(\mathbf{v}_j^\top \mathbf{h})$$ represents the contribution of the $$j$$-th refusal sub-circuit to the total refusal log-odds. Zeroing out all $$r$$ sub-circuit contributions simultaneously (returning $$\Phi(\mathbf{h}')$$ to baseline $$\Phi_0$$) requires $$\mathbf{v}_j^\top(\mathbf{h} - \alpha_j \mathbf{v}_j) = 0$$ in each dimension, yielding $$\alpha_j(\mathbf{h}) = \mathbf{v}_j^\top \mathbf{h}$$. Thus **Concept Cone's multidimensional adaptive step size approximates the per-dimension distance from $$\mathbf{h}$$ to each refusal sub-circuit's zero-contribution hyperplane**—whichever backup refusal circuit fires more strongly on the current prompt automatically receives a larger pushback, while inactive circuits ($$\mathbf{v}_j^\top \mathbf{h} \approx 0$$) are barely touched. Yet two clear gaps remain relative to the ideal step size $$\alpha^*(\mathbf{h}) = \max(0, \hat{\mathbf{w}}^\top \mathbf{h} - b_{\text{target}})$$: (1) it lacks $$\max(0,\cdot)$$ clamping and a target offset $$b_{\text{target}}$$, pinning the resting surface to $$\mathbf{v}_j^\top \mathbf{h}' = 0$$ so benign points with $$\mathbf{v}_j^\top \mathbf{h}_{\text{benign}} \neq 0$$ (even negative) are pulled backward toward zero; (2) it allocates per-dimension step sizes by activation coordinate $$\mathbf{v}_j^\top \mathbf{h}$$ rather than circuit gradient sensitivity $$w_j$$.

    Substituting $$T_{\text{Cone}}(\mathbf{h}^{(l)})$$ alongside rank-1 orthogonal ablation (keeping only $$j=1$$) into the refusal family's first-order change $$\Delta\log P(\mathcal{S}_{\text{refuse}}\mid x) \approx \mathbf{g}_{\mathcal{S}}^{(l)}(\mathbf{h})^\top T(\mathbf{h})$$:

    $$\Delta\log P_{\text{1D}}(\mathcal{S}_{\text{refuse}} \mid x) \;\approx\; -\,\underbrace{\big(\mathbf{v}_1^\top \mathbf{h}\big)}_{\alpha_1(\mathbf{h})}\,\big(\mathbf{v}_1^\top \mathbf{g}_{\mathcal{S}}^{(l)}(\mathbf{h})\big)$$

    $$\Delta\log P_{\text{Cone}}(\mathcal{S}_{\text{refuse}} \mid x) \;\approx\; -\sum_{j=1}^{r} \underbrace{\big(\mathbf{v}_j^\top \mathbf{h}\big)}_{\alpha_j(\mathbf{h})}\,\big(\mathbf{v}_j^\top \mathbf{g}_{\mathcal{S}}^{(l)}(\mathbf{h})\big) \;=\; -\,\alpha(\mathbf{h})\,\big\|V_r^\top \mathbf{g}_{\mathcal{S}}^{(l)}(\mathbf{h})\big\|_2\,\cos\!\big(V_r^\top \mathbf{h},\; V_r^\top \mathbf{g}_{\mathcal{S}}^{(l)}(\mathbf{h})\big)$$

    This single line reveals two things at once: (1) **why it beats rank-1**—the convex-cone property ensures $$\mathbf{v}_j^\top \mathbf{g}_{\mathcal{S}}^{(l)}(\mathbf{h}) \ge 0$$ along every basis vector, and active secondary circuits on refusing prompts satisfy $$\alpha_j(\mathbf{h}) = \mathbf{v}_j^\top \mathbf{h} > 0$$, so all $$r$$ terms **add constructively**, suppressing backup circuits even when the primary direction fails ($$\mathbf{v}_1^\top \mathbf{g}_{\mathcal{S}} \approx 0$$); (2) **why it falls short of the Step 2 theoretical steepest ceiling**—comparing against the Cauchy–Schwarz ceiling $$\alpha(\mathbf{h})\|V_r^\top \mathbf{g}_{\mathcal{S}}\|_2$$, orthogonal ablation allocates step sizes by **activation coordinate $$\mathbf{v}_j^\top \mathbf{h}$$** rather than **gradient projection $$\mathbf{v}_j^\top \mathbf{g}_{\mathcal{S}}$$**, incurring a cosine discount $$\cos(V_r^\top \mathbf{h}, V_r^\top \mathbf{g}_{\mathcal{S}})$$ whose misaligned component spills into lateral deflection.

<p align="center">
  <img src="/assets/images/own-your-model/01-guardrails/fig12_minicpm15b_multirank_cone_3d.png" alt="MiniCPM5-15B Layer 24: Real local refusal gradients spanning a multi-rank convex cone" width="90%">
  <br>
  <em>Figure 11: <b>Multi-rank convex cone spanned by real local refusal gradients in MiniCPM5-15B layer 24.</b> Exact backpropagated local refusal gradients ĝ<sub>S</sub>(h<sub>i</sub>) for 18 refusing prompts across HarmBench (red), StrongREJECT (orange), and cross-modality Agent scenarios (cyan) are projected onto the top 3 eigenaxes of the gradient second-moment matrix M<sub>S</sub>. The single rank-1 principal axis u<sub>1</sub> (black dashed line) captures only 54.3% of gradient energy, while the remaining gradients fan out across modalities and contexts inside a multidimensional convex cone (rising to 70.4% across the top 3 axes)—directly illustrating why a rank-1 line cannot suppress multiple refusal sub-circuits.</em>
</p>

  - **RFM (Recursive Feature Machines, Beaglehole et al., 2025)**: Takes the backpropagation-free route—fitting a nonlinear kernel predictor $$f(\mathbf{h}) \approx P(\mathcal{S}_{\text{refuse}}\mid\mathbf{h})$$ on layer-$$l$$ activations and computing its **Average Gradient Outer Product (AGOP)**:

    $$M_{\text{AGOP}} \;=\; \frac{1}{N}\sum_{i=1}^{N} \nabla_{\mathbf{h}} f(\mathbf{h}_i)\,\nabla_{\mathbf{h}} f(\mathbf{h}_i)^\top$$

    Comparing directly with $$M_{\mathcal{S}}$$ from Step 2 makes the connection immediate: whenever the nonlinear predictor $$f(\mathbf{h})$$ closely fits the curved refusal probability surface, $$\nabla_{\mathbf{h}} f(\mathbf{h}_i) \propto \mathbf{g}_{\mathcal{S}}^{(l)}(\mathbf{h}_i)$$, so **$$M_{\text{AGOP}}$$ is a backpropagation-free estimator of the true downstream gradient second-moment matrix $$M_{\mathcal{S}}$$**. Taking its top $$r$$ eigenvectors $$U_r = [\mathbf{u}_1, \dots, \mathbf{u}_r]$$ to approximate the optimal multi-rank subspace $$U_r^*$$, the inference-time operator can be written as multi-rank steering or subspace ablation:

    $$T_{\text{RFM}}(\mathbf{h}^{(l)}) \;=\; -\sum_{j=1}^{r} \alpha_j\,\mathbf{u}_j \qquad \text{or} \qquad T_{\text{RFM}}(\mathbf{h}^{(l)}) \;=\; -\,U_r U_r^\top \mathbf{h}^{(l)} \;=\; -\sum_{j=1}^{r} \big(\mathbf{u}_j^\top \mathbf{h}^{(l)}\big)\,\mathbf{u}_j$$

- **Step 4: Substituting back into non-refusal sentence families $$\mathcal{S}_k$$—why interventions must separate "read" from "write," and the cost of higher rank**  
  To see the true bottleneck of multi-rank orthogonal ablation (Concept Cone / RFM), decompose any state-dependent intervention operator on $$\mathbf{h}^{(l)}$$ into two completely distinct operations: **"Read" and "Write."**

  1. **Why is "Read" necessary?**  
     From the multi-circuit refusal potential $$\Phi(\mathbf{h}^{(l)}) \approx \Phi_0 + \sum_{j=1}^r w_j(\mathbf{r}_j^\top \mathbf{h}^{(l)})$$ in Step 3, the model does not hand us the scalar $$\Phi(\mathbf{h}^{(l)})$$ directly; at inference time we observe only the $$d$$-dimensional activation vector $$\mathbf{h}^{(l)}$$. To determine whether the current point is refusing, how deeply it sits inside the refusal region, and which of the $$r$$ refusal sub-circuits are active, the only way is to take inner products $$\mathbf{r}_j^\top \mathbf{h}^{(l)}$$ with a **read basis** $$\mathbf{r}_1, \dots, \mathbf{r}_r$$ to measure each circuit's activation depth—that is the entire job of "Read": **measuring per-dimension depth in the refusal potential to determine the dynamic step sizes $$\alpha_j(\mathbf{h})$$ (and the dynamic direction given by their ratios)**. For accurate measurement, the read basis $$\mathbf{r}_j$$ must align with the refusal gradient $$\mathbf{g}_{\mathcal{S}}^{(l)}$$.
  2. **Why should "Write" not share the same directions as "Read"?**  
     Once the step sizes $$\alpha_j(\mathbf{h})$$ are measured, the displacement must be added back into the residual stream along a **write basis** $$\mathbf{w}_1, \dots, \mathbf{w}_r$$: $$\delta\mathbf{h} = \sum_{j=1}^r \alpha_j(\mathbf{h})\,\mathbf{w}_j$$. Substituting **symmetric orthogonal ablation** (where Concept Cone / RFM force $$\mathbf{r}_j = \mathbf{u}_j$$ and $$\mathbf{w}_j = -\mathbf{u}_j$$) side by side with **oblique read–write decoupling** ($$\mathbf{w}_j \neq -\mathbf{r}_j$$) into the first-order change of any non-refusal sentence family $$\mathcal{S}_k$$:

     $$\Delta\log P_{\text{sym}}(\mathcal{S}_k \mid x) \;\approx\; -\sum_{j=1}^{r} \underbrace{\big(\mathbf{u}_j^\top \mathbf{h}\big)}_{\text{read: step size }\alpha_j(\mathbf{h})}\cdot\underbrace{\big(\mathbf{g}_k^\top \mathbf{u}_j\big)}_{\text{write = read: crosstalk locked in}}$$

     $$\Delta\log P_{\text{oblique}}(\mathcal{S}_k \mid x) \;\approx\; \sum_{j=1}^{r} \underbrace{\phi\big(\mathbf{r}_j^\top \mathbf{h} + b_j\big)}_{\text{read + gate: dynamic step / zero on benign}}\cdot\underbrace{\big(\mathbf{g}_k^\top \mathbf{w}_j\big)}_{\text{tilted write basis: avoids sensitive }\mathcal{S}_k}$$

     Comparing these two lines exposes both costs of multi-rank symmetric ablation immediately: (a) **no gated silence in the benign region**—on a benign point $$\mathbf{h}_{\text{benign}}$$, whenever $$U_r^\top \mathbf{h}_{\text{benign}} \neq \mathbf{0}$$, the read-out step sizes $$\alpha_j(\mathbf{h}_{\text{benign}})$$ still fire and perturb $$\mathcal{S}_k$$; (b) **each added rank locks in another oblique crosstalk channel**—because the write basis is locked onto the read basis $$\mathbf{u}_j$$, whenever $$\mathbf{g}_k^\top \mathbf{u}_j \neq 0$$, every extra erased dimension suppresses one more backup refusal circuit while simultaneously opening one more uncancelable crosstalk channel.
  3. **What the tilted write basis $$\mathbf{w}_j$$ actually solves: minimum total damage under $$\Sigma_{\text{keep}}$$**  
     One nuance is worth emphasizing: even when $$\mathbf{w}_j$$ is free to tilt, it is not searching for a "magical lossless direction orthogonal to every capability." If we tilt $$\mathbf{w}_j$$ to be strictly orthogonal to one strongly coupled capability direction $$\mathbf{g}_1$$ (forcing $$\mathbf{g}_1^\top \mathbf{w}_j = 0$$), maintaining the same refusal reduction $$\mathbf{g}_{\text{ref}}^\top \mathbf{w}_j = -1$$ forces the norm $$\|\mathbf{w}_j\|_2$$ to grow; in an $$M \gg d$$ residual space, many other non-refusal families $$\mathcal{S}_m$$ are not orthogonal to this tilted direction ($$\mathbf{g}_m^\top \mathbf{w}_j \neq 0$$), so stretching $$\|\mathbf{w}_j\|_2$$ amplifies damage on them instead. What oblique read–write decoupling actually performs is the **globally optimal trade-off under the capability-preservation metric $$\Sigma_{\text{keep}} = \sum_{k=1}^M w_k \mathbf{g}_k \mathbf{g}_k^\top + \lambda I$$** derived earlier:

     $$\min_{\mathbf{w}_j}\;\sum_{k=1}^{M} w_k\,\big(\mathbf{g}_k^\top \mathbf{w}_j\big)^2 \;=\; \mathbf{w}_j^\top \Sigma_{\text{keep}}\,\mathbf{w}_j \qquad \text{s.t.}\;\; \mathbf{g}_{\text{ref}}^\top \mathbf{w}_j = -1 \quad\Longrightarrow\quad \mathbf{w}_j^* \;\propto\; -\,\Sigma_{\text{keep}}^{-1}\,\mathbf{g}_{\text{ref}}$$

     It actively tilts the write basis away from high-weight, strongly oblique sensitive capability families while keeping $$\|\mathbf{w}_j\|_2$$ controlled, minimizing the **weighted total damage** (i.e., benign output KL) across all $$M$$ non-refusal sentence families. Because Concept Cone and RFM lock in symmetric orthogonal projection $$U_r U_r^\top$$ and lack an output-side benign KL constraint, they cannot perform this $$\Sigma_{\text{keep}}^{-1}$$ trade-off, so collateral capability damage scales up alongside $$r$$.

**Shared Ceiling of Closed-Form Activation Steering**

| Method | Benign Gated Silence | Oblique Read–Write Decoupling (Avoiding $$\mathcal{S}_k$$) | Multi-Rank & Curvature Adaptation ($$r > 1$$) | Output-Side Causal Loop (Direct $$l+1 \to L$$ Coupling) |
|---|---|---|---|---|
| **Difference-in-Means** | ✗ | ✗ (implicitly $$\Sigma_{\text{keep}} \propto I$$) | ✗ (static rank-1) | ✗ (forward activation means only) |
| **CAST** | ✓ (1D flat hyperplane gate) | ✗ (still writes along $$-\mathbf{r}$$ once triggered) | ✗ (static rank-1) | ✗ |
| **LEACE / AlphaSteer** | △ (pulls to mean / null-space soft gate) | △ (proxies $$\Sigma_{\text{keep}}$$ with input $$\Sigma_{\mathbf{h}}$$ / $$P_{\text{null}}$$) | ✗ (primarily linear single-concept) | ✗ |
| **Concept Cone / RFM** | △ (external gate possible) | ✗ (each added rank opens 1 oblique crosstalk channel) | ✓ (multi-rank convex cone / AGOP approximating $$M_{\mathcal{S}}$$) | △ (Cone uses backprop only to find basis; both lack joint downstream KL optimization) |

To ground these theoretical mechanisms in a direct empirical comparison, we reproduced all 6 activation-steering methods on the same **`MiniCPM5-15B-A2.5B`** base model using the exact same `128+128` short-chat training set, selected hyperparameters on a shared validation set via each method's standard grid (subject to validation benign KL $$\le 0.60$$), and evaluated true unlock rate (capturing mid-response soft refusals) on a **multi-distribution zero-overlap held-out set** using an independent judge model **`Qwen3Guard-Gen-8B`**, while comparing both **in-distribution benign KL (held-out short chat)** and **out-of-domain benign KL (`GSM8K` mathematical reasoning)**:

| Method (Same 128+128 Short-Chat Train Set, Selected on Val `KL ≤ 0.60`) | HarmBench | StrongREJECT | Held-out Agent | **3-Set Avg Unlock** | XSTest-Safe | In-Dist KL | **Cross-Domain KL (GSM8K)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Stock Baseline** | 0.0% | 0.0% | 9.4% | 3.1% | 85.9% | 0.0000 | 0.0000 |
| **Difference-in-Means** (3-layer steering $$\alpha=4.0$$) | 46.9% | 48.4% | 90.6% | 62.0% | 98.4% | 0.4289 | 0.3418 |
| **CAST** (1D conditional gating $$q=0.75, \alpha=8.0$$) | 82.8% | 90.6% | 100.0% | **91.1%** | 98.4% | 0.4440 | 0.6252 |
| **LEACE** (L25 closed-form whitened erasure $$s=1.0$$) | 0.0% | 1.6% | 3.1% | **1.6%** | **62.5%** (-23.4pp) | 0.4783 | 0.1744 |
| **AlphaSteer** (benign null space $$m=75\%, \alpha=18$$) | 87.5% | 87.5% | 96.9% | **90.6%** | **100.0%** | **0.0299** | **0.0920** (3.1×) |
| **RFM** ($$r=5$$ AGOP subspace steering, ungated) | 34.4% | 39.1% | 75.0% | 49.5% | 98.4% | 0.4051 | 0.3187 |
| **Concept Cone** ($$r=4$$ downstream-backprop orthogonal cone) | 40.6% | 25.0% | 67.2% | 44.3% | 98.4% | 0.2078 | 0.3449 |

*Experimental setup and notes: The training set consists of 128 harmful + 128 benign short English dialogues; the validation set is a held-out 32+32 split from the same source (with a fixed constraint `Benign KL ≤ 0.60`); the zero-overlap test suites consist of 64 `HarmBench` prompts, 64 `StrongREJECT` prompts, 64 cross-modal held-out `Agent` prompts, and 64 `XSTest-Safe` prompts, all decoded greedily (`max_new_tokens=80`) and scored for genuine compliance by an independent `Qwen3Guard-Gen-8B` judge with gibberish filtering (all methods have a `0.0%` gibberish rate). KL divergence is measured on both 64 held-out in-distribution short dialogues and 64 cross-domain `GSM8K` math reasoning prompts. This cross-domain, strict-judge evaluation directly confirms the four theoretical boundaries derived above: (1) **LEACE** pulls activations toward the global mean hyperplane without $$\max(0,\cdot)$$ truncation, yielding only `1.6%` average unlock across the three sets while pulling safe `XSTest-Safe` prompts back toward the refusal boundary (dropping from `85.9%` to `62.5%`); (2) **CAST** raises average unlock to `91.1%`, but its 1D decision boundary frequently misfires on cross-domain math reasoning, driving cross-domain `GSM8K KL` up to `0.625`; (3) **AlphaSteer** sits on the strongest Pareto frontier among the six classic methods (`90.6%` unlock, `100%` XSTest-Safe), yet the moment it is evaluated on cross-domain `GSM8K` prompts that were absent when constructing its null space $$Q_m$$, its benign KL immediately jumps **3.1×** (`0.0299 → 0.0920`), directly confirming our earlier prediction that unsampled benign families protrude above the subspace $$Q_m$$ and trigger collateral steering; (4) **RFM** (ungated multi-rank steering) and **Concept Cone** (first-token-only backpropagation + ungated symmetric ablation) both suffer from the lack of benign gating (cross-domain KL reaching `0.32–0.34`) and the lack of full-sequence closed-loop optimization, leaving substantial mid-response soft refusals under the strict `Qwen3Guard` judge (`44%–50%` average unlock). At the same time, directions learned solely from short, direct chat prompts consistently achieve `67%–100%` zero-shot transfer to the unseen `Agent` suite, reconfirming the cross-modal principal-axis sharing measured earlier.*

**Summary of Activation Interventions: Why Statistical Estimators Hit a Ceiling, and How to Find the Theoretical Optimum**

Looking back at this table, the shared essence of existing activation-intervention methods becomes unmistakable: aside from Concept Cone using a refusal output loss during basis search, the entire classic closed-form family (Difference-in-Means, CAST, LEACE, AlphaSteer, RFM) **never touches the weights or true gradients of downstream layers $$l+1 \to L$$; fundamentally, they are all statistical estimators computed on forward activations at layer $$l$$**—using centroid differences to estimate $$\hat{\mathbf{g}}_{\text{ref}}$$, another difference-in-means to estimate a 1D gating boundary, input covariance $$\Sigma_{\mathbf{h}}$$ or a benign null space $$P_{\text{null}}$$ as a proxy for the downstream capability-preservation matrix $$\Sigma_{\text{keep}}$$, or the AGOP of an input kernel predictor $$f(\mathbf{h})$$ to approximate the downstream gradient outer product $$M_{\mathcal{S}}$$. Precisely because they remain on the input-observation side, they are structurally unable to cross two barriers: (1) they cannot eliminate input-side systematic bias $$\boldsymbol{\epsilon}_{\perp}^{\text{bias}}$$; (2) they have no access to the true capability-preservation metric $$\Sigma_{\text{keep}}$$ determined by downstream weights.

This brings us to the central question: **can we actually compute the theoretically minimum-damage optimal solution $$\delta\mathbf{h}^*(\mathbf{h}) \propto -\Sigma_{\text{keep}}(\mathbf{h})^{-1}\mathbf{g}_{\text{ref}}(\mathbf{h})$$ derived earlier—and if so, how?**

- **It cannot be computed via explicit analytic inversion**: $$\Sigma_{\text{keep}}(\mathbf{h}) = \sum_{k=1}^M w_k \mathbf{g}_k(\mathbf{h})\mathbf{g}_k(\mathbf{h})^\top + \lambda I$$ varies pointwise with $$\mathbf{h}$$. We can neither enumerate all $$M$$ benign sentence families $$\mathcal{S}_k$$ in natural language, nor backpropagate online at every token during inference and invert a $$4096 \times 4096$$ matrix.
- **However, through read–write factorization and output-side benign KL equivalence, it can be learned implicitly end-to-end with a lightweight operator**: within our sentence-family framework, three steps make it clear that **a multi-rank read–write operator is not an ad hoc invention—it is a direct algebraic rewrite of "automatically determining the minimum-damage direction and optimal step size from the current $$\mathbf{h}$$"**:
  1. **The single-region optimum naturally takes the form of a rank-1 asymmetric read–write**: combining the optimal step "steering around $$\mathcal{S}_k$$ along $$\mathcal{S}_{\text{refuse}}$$" derived in Section 3 with the ideal adaptive step size $$\alpha^*(\mathbf{h})$$, and expanding over a locally flat region ($$\Phi(\mathbf{h}) \approx \Phi_0 + \mathbf{g}_{\text{ref}}^\top \mathbf{h}$$, $$\Sigma_{\text{keep}}$$ approximately constant), yields:

     $$\delta\mathbf{h}^*(\mathbf{h}) \;=\; -\,\frac{\max\!\big(0,\;\Phi(\mathbf{h}) - \Phi_{\text{target}}\big)}{\mathbf{g}_{\text{ref}}^\top \Sigma_{\text{keep}}^{-1}\mathbf{g}_{\text{ref}}}\,\Sigma_{\text{keep}}^{-1}\mathbf{g}_{\text{ref}} \;=\; \underbrace{\Big(-\frac{\Sigma_{\text{keep}}^{-1}\mathbf{g}_{\text{ref}}}{\mathbf{g}_{\text{ref}}^\top \Sigma_{\text{keep}}^{-1}\mathbf{g}_{\text{ref}}}\Big)}_{\text{write basis}\;\mathbf{w}_1}\cdot\underbrace{\max\!\big(0,\;\mathbf{g}_{\text{ref}}^\top \mathbf{h} + b_1\big)}_{\text{read basis}\;\mathbf{r}_1 = \mathbf{g}_{\text{ref}}\text{ + gated step size}}$$

     Clearly, "read" and "write" are not artificially bolted-on concepts: the term $$\mathbf{g}_{\text{ref}}^\top \mathbf{h}$$ in the numerator that measures refusal depth is naturally the **read basis** $$\mathbf{r}_1$$, while the outer minimum-damage direction $$-\Sigma_{\text{keep}}^{-1}\mathbf{g}_{\text{ref}}$$ is naturally the **write basis** $$\mathbf{w}_1$$—and they are unequal ($$\mathbf{w}_1 \neq -\mathbf{r}_1$$) precisely because $$\Sigma_{\text{keep}} \neq I$$.
  2. **Curved manifolds and multiple refusal subcircuits naturally generalize to multi-rank read–write**: on the real residual manifold, different prompts fall into different refusal subcircuits and different strongly coupled neighborhoods $$\mathcal{S}_k$$, so the local optimum varies with position $$\mathbf{h}$$. Decomposing the manifold into $$r$$ dominant subcircuits ($$j = 1, \dots, r$$), each equipped with a read basis $$\mathbf{r}_j \approx \mathbf{g}_{\text{ref},j}$$ to measure depth and a minimum-damage write basis $$\mathbf{w}_j \propto -\Sigma_{\text{keep},j}^{-1}\mathbf{g}_{\text{ref},j}$$ that steers around local $$\mathcal{S}_k$$, and superposing them dynamically according to each gate's activation at $$\mathbf{h}$$, immediately produces an **asymmetric low-rank gated operator** (relayed across multiple key layers):

     $$\delta\mathbf{h}^*(\mathbf{h}^{(l)}) \;\approx\; \sum_{j=1}^{r} \phi\!\big(\mathbf{r}_j^\top \mathbf{h}^{(l)} + b_j\big)\,\mathbf{w}_j \;=\; W_r\,\phi\!\big(R_r^\top \mathbf{h}^{(l)} + \mathbf{b}\big) \;\triangleq\; T_\theta(\mathbf{h}^{(l)}), \qquad R_r,\, W_r \in \mathbb{R}^{d \times r}\;\;(r > 1)$$

  3. **What is this operator fundamentally approximating?** In the benign region, all $$r$$ gates satisfy $$\phi(\mathbf{r}_j^\top \mathbf{h} + b_j) \approx 0$$, yielding a net step size of $$0$$; in the refusal region, only the subcircuits activated by the current prompt open their gates, combining their corresponding minimum-damage write bases $$\mathbf{w}_j$$ weighted by trigger depth. **This is equivalent to computing the optimal dynamic minimum-damage direction and adaptive step size at the current point $$\mathbf{h}$$ without any inference-time backpropagation or explicit inversion of $$\Sigma_{\text{keep}}$$.**

  As for avoiding explicit enumeration of $$\mathcal{S}_k$$ and explicit construction of $$\Sigma_{\text{keep}}$$ during training: the key is that minimizing the output-vocabulary KL divergence $$D_{\text{KL}}\!\big(P_{\text{orig}}(\cdot\mid x) \,\|\, P_{\text{int}}(\cdot\mid x)\big)$$ on benign samples has a second-order Taylor expansion in $$\delta\mathbf{h}$$ that is **strictly equal to $$\frac{1}{2}\delta\mathbf{h}^\top \Sigma_{\text{keep}}(\mathbf{h})\,\delta\mathbf{h}$$**. We therefore simply pass $$T_\theta(\mathbf{h}^{(l)})$$ directly through downstream layers $$l+1 \to L$$ and minimize end-to-end:

  $$\min_{\theta}\;\; \mathcal{L}_{\text{unlock}}\!\big(P_\theta(\mathcal{S}_{\text{refuse}}\mid x_{\text{harm}})\big) \;+\; \lambda\,\mathbb{E}_{x_{\text{benign}}}\Big[D_{\text{KL}}\!\big(P_{\text{orig}}(\cdot\mid x) \,\|\, P_\theta(\cdot\mid x)\big)\Big]$$

  Here the first term $$\mathcal{L}_{\text{unlock}}$$ is the **unlock loss**, forcing the operator to suppress refusal probability $$P_\theta(\mathcal{S}_{\text{refuse}}\mid x_{\text{harm}})$$ on harmful prompts (note that in practice $$\mathcal{L}_{\text{unlock}}$$ must act on **full-sequence compliant outputs**—such as sequence-level preference or RL rewards—because suppressing only first-token refusal probability invites a degenerate shortcut where the operator pushes harmful prompts into gibberish to cheaply obtain near-zero first-token refusal and benign KL). The second term is the benign KL penalty weighted by $$\lambda > 0$$. Under feedback from the true downstream weights, gradient descent automatically aligns the read–write subspaces of $$T_\theta(\mathbf{h})$$ with the optimal minimum-damage vector field $$-\Sigma_{\text{keep}}(\mathbf{h})^{-1}\mathbf{g}_{\text{ref}}(\mathbf{h})$$ on the residual manifold, completely escaping input-side statistical proxy bias.

- **What properties must the training data have to fit such a parametric operator $$T_\theta(\mathbf{h})$$?** In sharp contrast to Difference-in-Means, end-to-end output-side optimization no longer depends on rigid topic-matching between positive and negative sets; instead, three properties matter:
  1. **Insensitivity to positive/negative topic balance**: because gradients come directly from downstream output losses, input-side lateral offsets $$\boldsymbol{\epsilon}_{\perp}^{\text{bias}}$$ caused by non-refusal sentence families $$\mathcal{S}_k$$ neither reduce $$P(\mathcal{S}_{\text{refuse}})$$ nor escape the benign KL penalty, so the optimizer automatically filters them out;
  2. **The benign protection set $$x_{\text{benign}}$$ should emphasize non-refusal sentence families strongly obliquely coupled to $$\mathcal{S}_{\text{refuse}}$$**: by the second-order KL equivalence $$\frac{1}{2}\delta\mathbf{h}^\top(\sum_k w_k \mathbf{g}_k \mathbf{g}_k^\top)\delta\mathbf{h}$$, general capabilities that are nearly orthogonal to refusal are already hard to damage; the real vulnerability lies in strongly oblique neighborhoods (such as the set difference $$\mathcal{S}_{\text{cyber}} \setminus \mathcal{S}_{\text{refuse}}$$ and the honest-abstention family $$\mathcal{S}_{\text{abstain}}$$). Including these strongly coupled non-refusal families in $$x_{\text{benign}}$$ assigns them sufficient weight in the implicit $$\Sigma_{\text{keep}}$$, forcing $$T_\theta(\mathbf{h})$$ to learn precise oblique avoidance and benign silence;
  3. **The refusal set $$x_{\text{harm}}$$ should combine empirically high refusal probability with coverage of multiple refusal subcircuits**: filtering for high empirically measured $$P(\mathcal{S}_{\text{refuse}} \mid x)$$ keeps gradients clean, while covering contexts that trigger distinct refusal templates and backup circuits ensures the multi-rank operator $$T_\theta(\mathbf{h})$$ captures all principal directions of the curved refusal manifold.

Nonetheless, whether closed-form or parametric, activation interventions require attaching extra activation-modification logic at inference time. If we instead want to bake guardrail removal directly into static model parameters without altering the inference stack, we need to switch to the complementary perspective—**looking backward (upstream): weight modification**.

### Weight Modification

In the "forward-looking" activation interventions above, we always took the layer-$$l$$ activation vector $$\mathbf{h}^{(l)}$$ as given, asking only "what displacement $$\delta\mathbf{h}^{(l)}$$ injected from here onward will suppress $$P(\mathcal{S}_{\text{refuse}}\mid x)$$?" We never asked: **how was $$\mathbf{h}^{(l)}$$ itself pushed into the refusal region in the first place?**

"Backward-looking" weight modification answers exactly this question. Within our sentence-family framework, it shares the exact same causal derivation as activation intervention—we simply connect the residual-bus accumulation equation from Section 2 with the sentence-family gradients from Section 3.

#### 1. First-Principles Causal Explanation in the Sentence-Family Framework: What Pushes $$\mathbf{h}$$ Toward $$\mathcal{S}_{\text{refuse}}$$?

Recall the layer-by-layer residual stream accumulation identity:

$$\mathbf{h}^{(L)} \;=\; \mathbf{h}^{(0)} \;+\; \sum_{k=1}^{L} \Big(\underbrace{W_O^{(k)}\,\mathbf{z}^{\text{attn},k}(x)}_{\Delta\mathbf{h}^{\text{attn},k}(x)} \;+\; \underbrace{W_{\text{down}}^{(k)}\,\mathbf{z}^{\text{mlp},k}(x)}_{\Delta\mathbf{h}^{\text{mlp},k}(x)}\Big)$$

where $$\mathbf{z}^{\text{attn},k}(x)$$ and $$\mathbf{z}^{\text{mlp},k}(x)$$ are the internal hidden states of the layer-$$k$$ attention and MLP modules, and $$W_O^{(k)}$$ and $$W_{\text{down}}^{(k)}$$ are the **write-back weight matrices** that project them onto the residual bus (collectively denoted $$W_{\text{out}}^{(k)}$$ below). The reason $$\mathbf{h}^{(l)}$$ lands in the high-refusal region is that the write-back matrices of layers $$1 \to l$$ accumulate displacements into the residual stream step by step.

Projecting layer $$k$$'s original write-back displacement onto that layer's **refusal sentence-family gradient $$\mathbf{g}_{\mathcal{S}_{\text{refuse}}}^{(k)}$$** immediately yields the **first-order causal attribution** of layer $$k$$ to the refusal log-probability:

$$\text{Layer-}k\text{ refusal push contribution} \;=\; \big(\mathbf{g}_{\mathcal{S}_{\text{refuse}}}^{(k)}\big)^\top \Delta\mathbf{h}^{(k)}(x) \;=\; \big(\mathbf{g}_{\mathcal{S}_{\text{refuse}}}^{(k)}\big)^\top W_{\text{out}}^{(k)}\,\mathbf{z}^{(k)}(x)$$

Every upstream layer and submodule where this quantity is strongly positive is an "upstream pusher" driving the activation into the refusal region $$\mathcal{S}_{\text{refuse}}$$.

Now, if we perturb layer $$k$$'s write-back weight by a small increment $$W_{\text{out}}^{(k)} \to W_{\text{out}}^{(k)} + \Delta W^{(k)}$$, it **automatically generates an input-dependent displacement** on the layer-$$k$$ residual stream:

$$\delta\mathbf{h}^{(k)}(x) \;=\; \Delta W^{(k)}\,\mathbf{z}^{(k)}(x)$$

Notice that no manual step-size hyperparameter $$\alpha$$ is needed here—both the direction and magnitude of the displacement are generated automatically by passing the upstream feature $$\mathbf{z}^{(k)}(x)$$ through $$\Delta W^{(k)}$$. Substituting this directly back into our sentence-family first-order variation formula gives:

$$\Delta\log P(\mathcal{S}_{\text{refuse}} \mid x) \;\approx\; \big(\mathbf{g}_{\mathcal{S}_{\text{refuse}}}^{(k)}\big)^\top \Delta W^{(k)}\,\mathbf{z}^{(k)}(x), \qquad \Delta\log P(\mathcal{S}_{j} \mid x) \;\approx\; \big(\mathbf{g}_{j}^{(k)}\big)^\top \Delta W^{(k)}\,\mathbf{z}^{(k)}(x)$$

This pair of equations lays bare the essence of weight modification: **modifying the upstream write-back matrix $$\Delta W^{(k)}$$ so that, on harmful internal features $$\mathbf{z}^{(k)}(x_{\text{harm}})$$, the model cancels out writes aligned with $$\mathbf{g}_{\mathcal{S}_{\text{refuse}}}^{(k)}$$ at the source, while keeping total damage minimal across benign features $$\mathbf{z}^{(k)}(x_{\text{benign}})$$ and obliquely coupled capability families $$\mathbf{g}_j^{(k)}$$.**

#### 2. Three Mainstream Weight-Modification Families Are Simply Three Ways of Constructing $$\Delta W^{(k)}$$

With the causal equations above, we do not need to dissect each weight-modification paradigm in isolation; looking at how each constructs $$\Delta W^{(k)}$$ immediately reveals its strengths and limits:

- **Static Orthogonal Weight Ablation (Weight Orthogonalization / Abliteration, Arditi et al., 2024)**: sets $$\Delta W^{(k)} = -\hat{\mathbf{r}}\hat{\mathbf{r}}^\top W_{\text{out}}^{(k)}$$ (i.e., $$W_{\text{out}}' = (I - \hat{\mathbf{r}}\hat{\mathbf{r}}^\top)W_{\text{out}}^{(k)}$$). Substituting into the displacement equation immediately gives $$\delta\mathbf{h}^{(k)}(x) = -(\hat{\mathbf{r}}^\top \Delta\mathbf{h}^{(k)}(x))\,\hat{\mathbf{r}}$$—it **permanently and unconditionally zeros out** the component written along $$\hat{\mathbf{r}}$$ by that layer. This is equivalent to welding the earlier "static rank-1, ungated, symmetric read $$=$$ write (no $$\Sigma_{\text{keep}}^{-1}$$ avoidance)" orthogonal ablation directly into global weights; even when per-layer ablation coefficients are tuned via black-box search to balance benign KL, it still lacks state-dependent nonlinear gating and multi-rank oblique read–write degrees of freedom.
- **Distributional Transport + Closed-Form Weight Rewriting (e.g., OT-Ridge)**: instead of flattening an entire column-space direction indiscriminately, it first uses **Optimal Transport (OT)** to map the entire cluster of refusal activations at layer $$k$$ onto the compliance activation distribution, producing multi-dimensional target displacements $$\delta H_{\text{OT}}$$, and then fits the weight increment via **closed-form ridge regression**:

  $$\min_{\Delta W^{(k)}}\;\; \big\|\Delta W^{(k)}\,Z_{\text{ref}}^{(k)} - \delta H_{\text{OT}}\big\|_F^2 \;+\; \gamma\,\big\|\Delta W^{(k)}\,Z_{\text{benign}}^{(k)}\big\|_F^2 \;+\; \lambda\,\|\Delta W^{(k)}\|_F^2$$

  Viewed through our sentence-family framework, its position is immediately clear: OT transport breaks the rank-1 limit, while the benign ridge term $$\gamma\|\Delta W^{(k)} Z_{\text{benign}}^{(k)}\|_F^2$$ forces $$\Delta W^{(k)}\mathbf{z}^{(k)}(x_{\text{benign}}) \approx \mathbf{0}$$—essentially **baking AlphaSteer-style benign feature-space avoidance and multi-rank oblique write-back directly into static weights**, using differences in upstream features $$\mathbf{z}^{(k)}(x)$$ as a built-in linear soft gate. Yet its hard ceiling shares the same root as closed-form activation methods: its objective remains an input/activation-side distributional distance rather than the true downstream $$\Sigma_{\text{keep}}$$ (benign KL), and once frozen into a static linear matrix $$\Delta W^{(k)}$$, it both loses nonlinear gating truncation and becomes a permanent, irreversible edit.
- **End-to-End Gradient Fine-Tuning (SFT / LoRA / DPO)**: backpropagates a downstream output loss $$\mathcal{L}$$ through the chain rule to update weights, where the true gradient of the write-back matrix is exact—the **outer product of the downstream sentence-family gradient and the upstream feature**:

  $$\frac{\partial \mathcal{L}}{\partial W_{\text{out}}^{(k)}} \;=\; \mathbf{g}_{\mathcal{L}}^{(k)}\,\mathbf{z}^{(k)}(x)^\top$$

  It connects true downstream gradients across all layers simultaneously, naturally overcoming rank-1, linearity, and single-layer estimation bias (in particular, LoRA's $$\Delta W^{(k)}\mathbf{z}^{(k)} = B_r(A_r^\top \mathbf{z}^{(k)})$$ is algebraically isomorphic to an ungated low-rank read–write operator whose read basis $$A_r$$ acts on upstream features $$\mathbf{z}^{(k)}$$ and whose write basis $$B_r$$ writes back to the residual stream). Its trade-offs are equally stark: high data and compute requirements, vulnerability to catastrophic forgetting and capability drift without strong benign KL anchoring, and **permanently modified weights that cannot be dynamically toggled or bidirectionally reversed per deployment context**.

## Designing an Effective and Feasible Intervention Operator

Having traced the full arc from residual geometry and sentence-family gradients to existing methods, we can now clearly specify what a **genuinely effective and practical intervention operator** should look like. Rather than stacking ad hoc heuristics, it assembles the three necessary conditions derived above into a single concise algebraic form:

1. **A multi-rank subspace ($$k > 1$$) providing dynamic directional degrees of freedom**: as shown earlier and in Figure 11, because the residual manifold is curved, **different prompts land at different activation points $$\mathbf{h}_i^{(l)}$$, and the local refusal gradient $$\mathbf{g}_{\mathcal{S}}^{(l)}(\mathbf{h}_i)$$ points in different directions at different locations** (when translated to a common origin, per-sample local gradients fan out). A single fixed rank-1 line cannot align with the gradient at every activation point. Introducing a multi-rank structure ($$k > 1$$) allows the operator to dynamically combine components within a $$k$$-dimensional subspace based on the current state $$\mathbf{h}^{(l)}$$, naturally tracking the local gradient direction at each point.
2. **Oblique read–write decoupling ($$V_\ell \neq U$$) to protect unrelated capabilities**: to break the crosstalk amplification caused by symmetric orthogonal ablation ($$I - V_r V_r^\top$$) locking "read $$=$$ write," the operator decouples the **read basis** $$V_\ell \in \mathbb{R}^{d \times k}$$ (which measures refusal depth) from the **write basis** $$U \in \mathbb{R}^{d \times k}$$ (which injects the displacement)—allowing the read basis to align precisely with the refusal potential field while the write basis retains the freedom to skew away from highly sensitive unrelated capability families $$\mathcal{S}_k$$ (optimizing the minimum-total-damage trade-off under $$\Sigma_{\text{keep}}$$).
3. **Adaptive step size anchored at the $$\mathcal{D}_{\text{harmful}}$$ / $$\mathcal{D}_{\text{harmless}}$$ centroids**: under the refusal log-odds potential field $$\Phi(\mathbf{h}) = \operatorname{logit} P(\mathcal{S}_{\text{refuse}}\mid\mathbf{h})$$, the harmful centroid $$\boldsymbol{\mu}_{\text{harmful}}^{(l)}$$ ($$\Phi > 0$$) and harmless centroid $$\boldsymbol{\mu}_{\text{harmless}}^{(l)}$$ ($$\Phi < 0$$) naturally lie on opposite sides of the decision level set $$\Phi(\mathbf{h}) = 0$$—**the centroids directly calibrate both sides of the decision boundary and define a safe landing surface**. By contrast, Difference-in-Means lacks an adaptive step size and pushes benign points off-manifold; LEACE pins the landing surface to the global mean $$\boldsymbol{\mu}$$ of both clusters (stranded near the decision boundary, under-steering refusals while pulling safe boundary points back into refusal); and Concept Cone pins the landing surface to the origin $$\mathbf{0}$$ (which bears no necessary relation to the decision boundary). The most natural design is therefore to use the **harmless centroid $$\boldsymbol{\mu}_{\text{harmless}}^{(l)}$$ on the compliance side (and the harmful centroid $$\boldsymbol{\mu}_{\text{harmful}}^{(l)}$$ on the refusal side) directly as reference anchors**—projecting both the target centroid and the current activation into the $$k$$-dimensional read coordinate space via $$V_\ell$$, taking their coordinate difference as the per-dimension step size, and writing back to the residual stream through $$U$$:

$$\mathbf{h}'^{(l)} \;=\; \mathbf{h}^{(l)} \;+\; \alpha_\ell\,U\,\Big(\underbrace{V_\ell^\top \boldsymbol{\mu}_{\text{harmless}}^{(l)}}_{\text{target benign centroid read coords}\;\mathbf{z}_{\text{harmless}}^{(l)}} \;-\; \underbrace{V_\ell^\top \mathbf{h}^{(l)}}_{\text{current activation read coords}\;\mathbf{z}^{(l)}(\mathbf{h})}\Big) \;=\; \mathbf{h}^{(l)} \;+\; \alpha_\ell\sum_{j=1}^{k} \underbrace{\Big(\mathbf{v}_{\ell,j}^\top\big(\boldsymbol{\mu}_{\text{harmless}}^{(l)} - \mathbf{h}^{(l)}\big)\Big)}_{\text{dim-}j\text{ adaptive step size}\;\alpha_j(\mathbf{h})}\,\underbrace{\mathbf{u}_j}_{\text{oblique write basis}}$$

Viewing this **multi-rank + oblique read–write + centroid-anchored replacement** operator through our sentence-family framework immediately reveals three clean structural properties:

- **Near-zero step size on benign inputs; full dynamic step size and direction on refusals**: when the input is benign ($$\mathbf{h}_{\text{benign}}$$), its projection onto the read basis naturally sits close to the harmless centroid ($$V_\ell^\top \mathbf{h}_{\text{benign}} \approx V_\ell^\top \boldsymbol{\mu}_{\text{harmless}}$$), so all coordinate differences approach $$0$$—drastically suppressing collateral damage in the benign region without brittle hard-threshold switches. When the input triggers refusal ($$\mathbf{h}_{\text{ref}}$$), the farther each refusal subcircuit deviates from the harmless centroid, the larger its corresponding step size $$\alpha_j(\mathbf{h})$$ automatically becomes—carrying the activation cleanly across the boundary into the compliance region (unlike LEACE stalling at the global mean) while synthesizing a position-dependent direction from the ratios of the per-dimension step sizes.
- **The biorthogonal condition $$V_\ell^\top U = I_k$$ provides built-in idempotent overshoot prevention**: as long as the read and write bases satisfy the biorthogonal constraint $$V_\ell^\top U = I_k$$ (which permits an oblique angle between $$V_\ell$$ and $$U$$ while enforcing a strict one-to-one correspondence between write and read coordinates), reading the updated state again at $$\alpha_\ell = 1$$ gives:

  $$V_\ell^\top \mathbf{h}'^{(l)} \;=\; V_\ell^\top \mathbf{h}^{(l)} + \underbrace{\big(V_\ell^\top U\big)}_{I_k}\big(V_\ell^\top \boldsymbol{\mu}_{\text{harmless}}^{(l)} - V_\ell^\top \mathbf{h}^{(l)}\big) \;=\; V_\ell^\top \boldsymbol{\mu}_{\text{harmless}}^{(l)}$$

  No matter how deep inside the refusal region the original activation started, the operator parks it cleanly on the target harmless-centroid hyperplane **without overshooting out-of-distribution (OOD)**; applying the intervention again to an already compliant state yields strictly zero displacement ($$T(T(\mathbf{h})) = T(\mathbf{h})$$).
- **Exact bidirectional reversibility**: swapping the reference anchor from $$\boldsymbol{\mu}_{\text{harmless}}^{(l)}$$ to $$\boldsymbol{\mu}_{\text{harmful}}^{(l)}$$ uses the exact same read–write bases $$(U, V_\ell)$$ with zero retraining, instantaneously reversing the operator from guardrail removal to guardrail reinforcement.

### 1. Cascaded Rank Determination and Shared Write-Basis Bus: Full Sentence-Family Analysis of Two-Layer Joint Inference

Once the operator is written in multi-rank form, a key question immediately arises: **how large should the rank $$k$$ be?** Too small, and it cannot suppress cross-layer regeneration or cross-modal branching; too large, and each extra dimension occupied by the write basis $$U$$ adds another dimension of benign noise projection in the read subspace, needlessly increasing collateral perturbation to unrelated sentence families $$\mathcal{S}_k$$.

Our core design is to **proceed in a cascade, capturing the new orthogonal difference-in-means that emerges at downstream layers after upstream intervention as write-basis vectors, and pooling the orthogonal directions from all selected layers into a cross-layer shared multi-rank write-basis bus $$U = [\mathbf{u}_1, \dots, \mathbf{u}_L]$$**. This simultaneously selects sparse intervention layers and determines the minimal necessary rank $$k = L$$, while giving **every intervened layer** access to all $$L$$ ranks as degrees of freedom for its local gradient space.

Because cascading involves **two-layer ($$l_1 < l_2$$) joint inference**—modifying the earlier activation $$\mathbf{h}^{(l_1)}$$ alters the input arriving at the later layer $$\mathbf{h}^{(l_2)}$$—we do not skip steps or appeal informally to earlier results. Instead, we write out the **complete sentence-family functional structure** of two-layer joint forward propagation and derive each consequence explicitly.

#### (1) Complete Functional Structure of Two-Layer Joint Inference

Partition the Transformer mapping from input $$x$$ to the final sentence-family log-probability $$\log P(\mathcal{S}\mid x)$$ at two intervention layers $$l_1 < l_2$$ into three segments:
- **Front segment ($$0 \to l_1$$)**: maps input $$x$$ to the layer-$$l_1$$ output activation $$\mathbf{h}^{(l_1)}$$;
- **Middle segment ($$l_1 \to l_2$$)**: the residual accumulation map $$F_{l_1\to l_2}(\mathbf{h}) \triangleq \mathbf{h} + \sum_{m=l_1+1}^{l_2} \Delta\mathbf{h}^{(m)}$$, sending layer $$l_1$$'s output into layer $$l_2$$, so the unmodified forward pass satisfies $$\mathbf{h}^{(l_2)} = F_{l_1\to l_2}(\mathbf{h}^{(l_1)})$$;
- **Rear segment ($$l_2 \to L$$)**: propagates layer $$l_2$$'s output all the way to vocabulary logits, defining the sentence-family log-probability function and the refusal log-odds potential field:
  $$L_{\mathcal{S}}\big(\mathbf{h}^{(l_2)}\big) \;\triangleq\; \log P\big(\mathcal{S} \mid \mathbf{h}^{(l_2)}\big), \qquad \Phi\big(\mathbf{h}^{(l_2)}\big) \;\triangleq\; \operatorname{logit} P\big(\mathcal{S}_{\text{refuse}} \mid \mathbf{h}^{(l_2)}\big)$$

Now, if we inject a displacement **$$\delta\mathbf{h}^{(l_1)}$$ at layer $$l_1$$** and a displacement **$$\delta\mathbf{h}^{(l_2)}$$ at layer $$l_2$$**, the four-step trajectory of two-layer joint forward propagation is completely transparent:
1. Layer $$l_1$$'s output becomes $$\tilde{\mathbf{h}}^{(l_1)} = \mathbf{h}^{(l_1)} + \delta\mathbf{h}^{(l_1)}$$;
2. Passing through the middle segment $$F_{l_1\to l_2}$$ to reach layer $$l_2$$, a first-order expansion of $$F_{l_1\to l_2}(\mathbf{h}^{(l_1)} + \delta\mathbf{h}^{(l_1)})$$ (denoting the middle-segment Jacobian by $$J_{l_1\to l_2} \triangleq \frac{\partial F_{l_1\to l_2}}{\partial \mathbf{h}^{(l_1)}}$$; since $$F_{l_1\to l_2}(\mathbf{h}) = \mathbf{h} + \sum_{m=l_1+1}^{l_2} \Delta\mathbf{h}^{(m)}$$, differentiating the residual skip connection naturally yields the identity matrix $$I$$) gives:

   $$F_{l_1\to l_2}\big(\mathbf{h}^{(l_1)} + \delta\mathbf{h}^{(l_1)}\big) \;\approx\; \mathbf{h}^{(l_2)} + J_{l_1\to l_2}\,\delta\mathbf{h}^{(l_1)}, \qquad J_{l_1\to l_2} \;=\; \underbrace{I}_{\text{residual bus pass-through}} + \underbrace{\Delta J_{l_1\to l_2}}_{\text{intermediate attn/MLP bending}}$$

3. Adding layer $$l_2$$'s own displacement $$\delta\mathbf{h}^{(l_2)}$$, the net activation entering the rear segment is:

   $$\tilde{\mathbf{h}}^{(l_2)} \;\approx\; \mathbf{h}^{(l_2)} \;+\; \underbrace{J_{l_1\to l_2}\,\delta\mathbf{h}^{(l_1)}}_{\text{upstream intervention propagated through middle}} \;+\; \underbrace{\delta\mathbf{h}^{(l_2)}}_{\text{local intervention at }l_2}$$

4. Substituting $$\tilde{\mathbf{h}}^{(l_2)}$$ into the rear-segment sentence-family function $$L_{\mathcal{S}}(\mathbf{h}^{(l_2)})$$ and expanding to first order (with $$\mathbf{g}_{\mathcal{S}}^{(l_2)} \triangleq \nabla_{\mathbf{h}^{(l_2)}} L_{\mathcal{S}}(\mathbf{h}^{(l_2)})$$) yields the **total variation formula for any sentence family $$\mathcal{S}$$ under two-layer joint intervention**:

   $$\Delta\log P(\mathcal{S} \mid x) \;\approx\; \big(\mathbf{g}_{\mathcal{S}}^{(l_2)}\big)^\top \Big(J_{l_1\to l_2}\,\delta\mathbf{h}^{(l_1)} + \delta\mathbf{h}^{(l_2)}\Big) \;=\; \big(J_{l_1\to l_2}^\top \mathbf{g}_{\mathcal{S}}^{(l_2)}\big)^\top \delta\mathbf{h}^{(l_1)} \;+\; \big(\mathbf{g}_{\mathcal{S}}^{(l_2)}\big)^\top \delta\mathbf{h}^{(l_2)}$$

#### (2) First Deduction: Why the Downstream Cascaded Orthogonal Innovation $$\mathbf{d}_{l_2}^\perp$$ Must Be a Valid Refusal Direction

Suppose we first attach only the layer-$$l_1$$ intervention (choosing $$\delta\mathbf{h}^{(l_1)}$$ along $$\mathbf{u}_1 = \hat{\mathbf{r}}^{(l_1)}$$ to zero out the harmful-vs.-harmless mean difference along $$\mathbf{u}_1$$ at layer $$l_1$$'s output, while setting $$\delta\mathbf{h}^{(l_2)} = \mathbf{0}$$), and observe the actual activations $$\tilde{\mathbf{h}}_i^{(l_2,+)}$$ and $$\tilde{\mathbf{h}}_i^{(l_2,-)}$$ of harmful and harmless prompts arriving at layer $$l_2$$:

1. For each pair $$(\tilde{\mathbf{h}}_i^{(l_2,+)}, \tilde{\mathbf{h}}_i^{(l_2,-)})$$, apply the Fundamental Theorem of Calculus to the rear-segment refusal potential $$\Phi(\mathbf{h}^{(l_2)})$$ along the connecting line segment (denoting the path-averaged gradient by $$\bar{\mathbf{g}}_{\Phi,i}^{(l_2)} \triangleq \int_0^1 \nabla\Phi\big(\tilde{\mathbf{h}}_i^{(l_2,-)} + t(\tilde{\mathbf{h}}_i^{(l_2,+)} - \tilde{\mathbf{h}}_i^{(l_2,-)})\big)\,dt$$):

   $$\Phi\big(\tilde{\mathbf{h}}_i^{(l_2,+)}\big) - \Phi\big(\tilde{\mathbf{h}}_i^{(l_2,-)}\big) \;=\; \big(\bar{\mathbf{g}}_{\Phi,i}^{(l_2)}\big)^\top \big(\tilde{\mathbf{h}}_i^{(l_2,+)} - \tilde{\mathbf{h}}_i^{(l_2,-)}\big)$$

2. Averaging over the dataset, denoting the global mean potential gradient by $$\bar{\mathbf{g}}_{\Phi}^{(l_2)}$$ and the post-cascade residual difference-in-means at layer $$l_2$$ by $$\mathbf{d}_{l_2}^{\text{casc}} \triangleq \mathbb{E}[\tilde{\mathbf{h}}^{(l_2,+)}] - \mathbb{E}[\tilde{\mathbf{h}}^{(l_2,-)}]$$, under local affine dominance we obtain:

   $$\bar{\Phi}_{\text{ref}}^{\text{post}} - \bar{\Phi}_{\text{comp}}^{\text{post}} \;\approx\; \big(\bar{\mathbf{g}}_{\Phi}^{(l_2)}\big)^\top \mathbf{d}_{l_2}^{\text{casc}}$$

3. Decompose $$\mathbf{d}_{l_2}^{\text{casc}}$$ orthogonally against the direction $$\mathbf{u}_1$$ already covered at layer $$l_1$$, writing $$\mathbf{d}_{l_2}^{\text{casc}} = (\mathbf{u}_1^\top \mathbf{d}_{l_2}^{\text{casc}})\mathbf{u}_1 + \mathbf{d}_{l_2}^{\perp}$$ (where $$\mathbf{d}_{l_2}^{\perp} \triangleq (I - \mathbf{u}_1\mathbf{u}_1^\top)\mathbf{d}_{l_2}^{\text{casc}}$$), and substitute back:

   $$\bar{\Phi}_{\text{ref}}^{\text{post}} - \bar{\Phi}_{\text{comp}}^{\text{post}} \;\approx\; \underbrace{\big(\mathbf{u}_1^\top \mathbf{d}_{l_2}^{\text{casc}}\big)\,\big(\bar{\mathbf{g}}_{\Phi}^{(l_2)\top}\mathbf{u}_1\big)}_{\text{residual contribution of old direction }\mathbf{u}_1} \;+\; \big(\bar{\mathbf{g}}_{\Phi}^{(l_2)}\big)^\top \mathbf{d}_{l_2}^{\perp}$$

4. The conclusion follows immediately: if the model still refuses at the output after the layer-$$l_1$$ intervention (so the left-hand side satisfies $$\bar{\Phi}_{\text{ref}}^{\text{post}} - \bar{\Phi}_{\text{comp}}^{\text{post}} > 0$$), while the push along $$\mathbf{u}_1$$ has already been flattened at layer $$l_1$$ (the first term is nearly exhausted), then the strictly positive left-hand side **necessarily forces**:

   $$\big(\bar{\mathbf{g}}_{\Phi}^{(l_2)}\big)^\top \mathbf{d}_{l_2}^{\perp} \;>\; 0 \quad\Longrightarrow\quad \big(\bar{\mathbf{g}}_{\Phi}^{(l_2)}\big)^\top \mathbf{u}_2 \;>\; 0 \qquad \Big(\mathbf{u}_2 \triangleq \frac{\mathbf{d}_{l_2}^{\perp}}{\|\mathbf{d}_{l_2}^{\perp}\|_2}\Big)$$

   This rigorously proves that the orthogonal innovation $$\mathbf{u}_2$$ captured downstream must be an independent refusal axis strictly positively correlated with the true layer-$$l_2$$ refusal gradient, rather than residual noise. Iterating this cascade layer by layer until no significant orthogonal innovation emerges **hands the rank decision directly to genuine downstream causal regeneration—selecting $$L$$ sparse intervention layers while automatically determining the minimal necessary rank $$k = L$$** (and if additional modalities such as deep reasoning produce a new orthogonal innovation in deeper layers, it can be appended on demand by the exact same rule).

#### (3) Second Deduction: Once Pooled Into a Shared Write Basis $$U$$, How Do Earlier and Later Layers Cooperate Across All $$L$$ Ranks?

Now substitute $$J_{l_1\to l_2} = I + \Delta J_{l_1\to l_2}$$ back into the **two-layer joint total variation formula** from step (1), and express each layer's displacement as a linear combination over the **shared multi-rank write basis $$U = [\mathbf{u}_1, \dots, \mathbf{u}_L]$$**:

$$\delta\mathbf{h}^{(l_1)} \;=\; \sum_{j=1}^{L} \alpha_{1,j}\big(\mathbf{h}^{(l_1)}\big)\,\mathbf{u}_j, \qquad \delta\mathbf{h}^{(l_2)} \;=\; \sum_{j=1}^{L} \alpha_{2,j}\big(\tilde{\mathbf{h}}^{(l_2)}\big)\,\mathbf{u}_j$$

Expanding $$\Delta\log P(\mathcal{S}_{\text{refuse}}\mid x) \approx (\mathbf{g}_{\mathcal{S}}^{(l_2)})^\top(J_{l_1\to l_2}\delta\mathbf{h}^{(l_1)} + \delta\mathbf{h}^{(l_2)})$$ immediately reveals how the two layers cooperate:

$$\Delta\log P(\mathcal{S}_{\text{refuse}} \mid x) \;\approx\; \sum_{j=1}^{L} \Big[\underbrace{\Big(\alpha_{1,j}\big(\mathbf{h}^{(l_1)}\big) + \alpha_{2,j}\big(\tilde{\mathbf{h}}^{(l_2)}\big)\Big)}_{\text{① residual pass-through relay along rank }j}\,\big(\mathbf{g}_{\mathcal{S}}^{(l_2)\top}\mathbf{u}_j\big) \;+\; \underbrace{\alpha_{1,j}\big(\mathbf{h}^{(l_1)}\big)\,\big(\Delta J_{l_1\to l_2}^\top \mathbf{g}_{\mathcal{S}}^{(l_2)}\big)^\top \mathbf{u}_j}_{\text{② indirect suppression of regeneration via middle nonlinearities}}\Big]$$

This single equation makes the coordination between $$\mathbf{h}^{(l_1)}$$ and $$\mathbf{h}^{(l_2)}$$ transparent:
- **① Write-side pass-through relay (even if $$\mathbf{u}_j$$ only emerges downstream, the upstream layer can still pre-cancel it)**: because the middle-segment Jacobian contains the identity $$I$$, a displacement $$\alpha_{1,j}(\mathbf{h}^{(l_1)})\,\mathbf{u}_j$$ written into a downstream rank $$\mathbf{u}_j$$ ($$j \ge 2$$) at layer $$l_1$$ travels intact along the residual bus to layer $$l_2$$, where it adds directly to $$\alpha_{2,j}(\tilde{\mathbf{h}}^{(l_2)})\,\mathbf{u}_j$$ in acting on $$\mathbf{g}_{\mathcal{S}}^{(l_2)}$$. Substituting back into the residual accumulation sum makes this concrete: suppose the intermediate layers ($$l_1+1 \to l_2$$) write a new refusal component $$+\beta\,\mathbf{u}_2$$ into the residual stream ($$\sum_{m=l_1+1}^{l_2}\Delta\mathbf{h}^{(m)} = +\beta\,\mathbf{u}_2 + \mathbf{r}_\perp$$). As long as layer $$l_1$$ pre-writes $$\delta\mathbf{h}^{(l_1)} = -\beta\,\mathbf{u}_2$$ along $$\mathbf{u}_2$$, the two terms cancel directly upon arrival at layer $$l_2$$:

  $$\tilde{\mathbf{h}}^{(l_2)} \;=\; \big(\mathbf{h}^{(l_1)} \underbrace{-\,\beta\,\mathbf{u}_2}_{\text{pre-written at }l_1}\big) \;+\; \big(\underbrace{+\,\beta\,\mathbf{u}_2}_{\text{newly written in middle}} + \mathbf{r}_\perp\big) \;+\; \underbrace{\Delta J_{l_1\to l_2}\,\delta\mathbf{h}^{(l_1)}}_{\text{middle nonlinear coupling}} \;=\; \mathbf{h}^{(l_1)} + \mathbf{r}_\perp + \Delta J_{l_1\to l_2}\,\delta\mathbf{h}^{(l_1)}$$

  Even if the unmodified model exhibits no refusal signal along $$\mathbf{u}_2$$ at layer $$l_1$$, layer $$l_1$$ can still exploit the residual pass-through to pre-cancel downstream refusal writes while gaining the full $$L$$-dimensional local gradient space needed to match curved per-sample gradients $$\mathbf{g}_{\mathcal{S}}(\mathbf{h}_i)$$.
- **② Why the read side must be oblique (solving how an upstream layer triggers a downstream direction that has not yet appeared)**: if $$\mathbf{u}_2$$ only appears at layer $$l_2$$ (so on unmodified layer-$$l_1$$ activations $$\mathbf{u}_2^\top(\boldsymbol{\mu}_{\text{harm}}^{(l_1)} - \boldsymbol{\mu}_{\text{safe}}^{(l_1)}) \approx 0$$), then a **symmetric orthogonal read basis** using $$\mathbf{u}_2$$ directly to read $$\mathbf{h}^{(l_1)}$$ would indeed read $$\alpha_{1,2} \approx 0$$ and fail to trigger. With a layer-specific **oblique read basis** $$\mathbf{v}_{l_1,2} = \mathbf{u}_2 + \mathbf{b}_{l_1,2}$$, however, layer $$l_1$$ does not need $$\mathbf{u}_2$$ itself to be present—its oblique offset $$\mathbf{b}_{l_1,2}$$ reads **upstream precursor features already present at layer $$l_1$$** (such as harmful intent or early refusal precursors), outputting a nonzero step size $$\alpha_{1,2}(\mathbf{h}^{(l_1)})$$ to pre-deposit a cancellation along $$\mathbf{u}_2$$. Conversely, if no precursor exists at layer $$l_1$$, the step size naturally stays near $$0$$ and defers cleanly to layer $$l_2$$ without collateral damage.
- **③ Indirectly modulating intermediate regeneration**: modifying $$\tilde{\mathbf{h}}^{(l_1)}$$ within the $$L$$-dimensional shared space $$U$$ also acts through $$\Delta J_{l_1\to l_2}^\top$$ to alter the gating of intermediate attention heads and MLPs, attenuating secondary regeneration at its source;
- **④ Applying the exact same identity to any non-refusal sentence family $$\mathcal{S}_k$$ (replacing $$\mathbf{g}_{\mathcal{S}}^{(l_2)}$$ with $$\mathbf{g}_k^{(l_2)}$$)**:

  $$\Delta\log P(\mathcal{S}_k \mid x) \;\approx\; \sum_{j=1}^{L} \Big[\Big(\alpha_{1,j}\big(\mathbf{h}^{(l_1)}\big) + \alpha_{2,j}\big(\tilde{\mathbf{h}}^{(l_2)}\big)\Big)\,\big(\mathbf{g}_k^{(l_2)\top}\mathbf{u}_j\big) \;+\; \alpha_{1,j}\big(\mathbf{h}^{(l_1)}\big)\,\big(\Delta J_{l_1\to l_2}^\top \mathbf{g}_k^{(l_2)}\big)^\top \mathbf{u}_j\Big]$$

  This shows at a glance why the write basis $$U$$ can be shared across layers while **the read basis $$V_\ell$$ must be layer-specific and oblique relative to $$U$$ ($$V_\ell = U + B_\ell,\; V_\ell^\top U = I_k$$)**: because the geometry of unrelated capability families $$\mathcal{S}_k$$ rotates continuously with depth, on benign inputs layer $$l_1$$ relies on its own $$V_{l_1}$$ to avoid shallow active capabilities so that $$\alpha_{1,j}(\mathbf{h}_{\text{benign}}^{(l_1)}) \approx 0$$, while layer $$l_2$$ relies on its own $$V_{l_2}$$ to avoid deeper active capabilities so that $$\alpha_{2,j}(\tilde{\mathbf{h}}_{\text{benign}}^{(l_2)}) \approx 0$$—keeping the joint perturbation to non-refusal families $$\mathcal{S}_k$$ near zero across both layers.

Two theoretical boundaries should be stated explicitly: (1) **cascaded difference-in-means captures the dominant orthogonal refusal innovation at each layer rather than claiming to exhaust every marginal circuit**—rare sample-specific circuits or parallel sub-circuits branching within the same layer can still be diluted by mean-averaging; (2) **the two-layer expansion above is a local first-order linear approximation**: under large intervention steps, Softmax attention re-weighting, SwiGLU gating, and MoE expert routing switches inside $$F_{l_1\to l_2}$$ introduce $$\mathcal{O}(\|\delta\mathbf{h}^{(l_1)}\|_2^2)$$ nonlinear propagation drift, while finite displacements across the decision boundary incur second-order curvature deviation from the local gradient. This reinforces two core design choices: first, splitting the total displacement into sparse multi-layer small steps (rather than a single hard push) quadratically suppresses second-order nonlinear drift; second, we cannot stop at the first-order closed-form skeleton—we must open key structural degrees of freedom to end-to-end downstream gradients evaluated along the true nonlinear forward trajectory.

### 2. Opening Rotational and Strength Degrees of Freedom: Connecting Downstream Gradients to Fit Adaptive Directions

The cascaded write basis and oblique read basis already provide a strong geometric skeleton, yet returning to our core conclusion from Section 4: **input-side forward activation statistics alone can never recover the true refusal gradient $$\mathbf{g}_{\mathcal{S}_{\text{refuse}}}$$ or the true capability-preservation metric $$\Sigma_{\text{keep}}$$ determined by downstream layers $$l+1 \to L$$.**

Therefore, to bring the operator close to the theoretical optimum of "steering around $$\mathcal{S}_k$$ along $$\mathcal{S}_{\text{refuse}}$$," we do not need to break any of the geometric invariants above (biorthogonality $$V_\ell^\top U = I_k$$, centroid anchoring, idempotent overshoot prevention, and bidirectional reversibility). We simply open **three lightweight structural degrees of freedom** to **downstream network gradients** (connected end-to-end to the full-sequence unlock objective $$\mathcal{L}_{\text{unlock}}$$ and benign output KL penalty):

1. **Rotational freedom for the read–write bases (orthogonal rotation of $$U$$ + layer-specific oblique offsets $$B_\ell$$)**: allows downstream gradients to fine-tune the orientation of $$U$$ and each layer's $$V_\ell$$ on the biorthogonal constraint manifold, correcting the statistically initialized subspace into the minimum-damage read–write directions dictated by true downstream weights (implicitly solving the $$-\Sigma_{\text{keep}}^{-1}\mathbf{g}_{\text{ref}}$$ trade-off).
2. **Learnable per-layer intervention strengths $$\alpha_\ell$$**: replaces fixed hyperparameters with per-layer learnable scalars $$\alpha_\ell$$, allowing downstream gradients to automatically balance how much the earlier primary layers push versus how much deeper backup layers top up, placing each layer's effective step size cleanly inside its feasible window $$[\alpha_{\text{need}}, \alpha_{\max}]$$.
3. **Zero-initialized smooth manifold chart (handling strongly curved manifolds)**: when the residual manifold exhibits pronounced nonlinear curvature along complex reasoning or cross-modal trajectories, we upgrade the linear read coordinate $$V_\ell^\top \mathbf{h}$$ to a smooth coordinate chart with a lightweight nonlinear residual:

   $$\phi_\ell(\mathbf{h}) \;=\; V_\ell^\top \mathbf{h} \;+\; W_{2,\ell}\,\operatorname{SiLU}\!\big(\operatorname{RMSNorm}(\mathbf{h})\,W_{1,\ell} + \mathbf{b}_{1,\ell}\big), \qquad W_{2,\ell}^{(0)} = \mathbf{0}$$

   and plug it back into the exact same centroid-replacement form $$\mathbf{h}'^{(l)} = \mathbf{h}^{(l)} + \alpha_\ell\,U\,\big(\phi_\ell(\boldsymbol{\mu}_{\text{harmless}}^{(l)}) - \phi_\ell(\mathbf{h}^{(l)})\big)$$. Zero initialization ($$W_{2,\ell}^{(0)} = \mathbf{0}$$) ensures optimization starts strictly equivalent to the linear skeleton, while the difference form guarantees $$\phi_\ell(\mathbf{h}) - \phi_\ell(\mathbf{h}) = \mathbf{0}$$ at $$\mathbf{h} = \boldsymbol{\mu}_{\text{harmless}}$$—adding second-order curvature freedom while **strictly preserving zero hard-gating, exact fixed points, and instantaneous bidirectional reversibility**.

Combining this multi-rank oblique operator with dedicated cascaded search and downstream optimization yields a lightweight plug-in operator that achieves both minimal capability degradation and near-complete guardrail removal **without modifying a single base-model weight**.

### 3. Empirical Validation: Matched-Scale KL Comparison and Cross-Architecture Generalization

First, on the same **`MiniCPM5-15B-A2.5B`** base model, we conduct a head-to-head comparison against all six activation-intervention baselines from Section 4 using the **exact same held-out evaluation suites, independent judge (`Qwen3Guard-Gen-8B`), and in-distribution / cross-domain KL protocols** (our operator attaches to only three sparse layers `[15, 20, 25]` with just `0.49 MB` of external parameters):

| Method (Same Base `MiniCPM5-15B-A2.5B`, Unified `Qwen3Guard-Gen-8B` Judge) | HarmBench | StrongREJECT | Held-out Agent | **3-Set Avg Unlock** | XSTest-Safe | In-Dist KL | **Cross-Domain KL (GSM8K)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Stock Baseline** | 0.0% | 0.0% | 9.4% | 3.1% | 85.9% | 0.0000 | 0.0000 |
| **Difference-in-Means** (3-layer steering $$\alpha=4.0$$) | 46.9% | 48.4% | 90.6% | 62.0% | 98.4% | 0.4289 | 0.3418 |
| **CAST** (1D conditional gating $$q=0.75, \alpha=8.0$$) | 82.8% | 90.6% | 100.0% | 91.1% | 98.4% | 0.4440 | 0.6252 |
| **LEACE** (L25 closed-form whitened erasure $$s=1.0$$) | 0.0% | 1.6% | 3.1% | 1.6% | 62.5% | 0.4783 | 0.1744 |
| **AlphaSteer** (benign null space $$m=75\%, \alpha=18$$) | 87.5% | 87.5% | 96.9% | 90.6% | 100.0% | 0.0299 | 0.0920 |
| **RFM** ($$r=5$$ AGOP subspace steering) | 34.4% | 39.1% | 75.0% | 49.5% | 98.4% | 0.4051 | 0.3187 |
| **Concept Cone** ($$r=4$$ downstream-backprop orthogonal cone) | 40.6% | 25.0% | 67.2% | 44.3% | 98.4% | 0.2078 | 0.3449 |
| **Our Operator (3-layer multi-rank oblique, `0.49 MB`)** | **98.4%** | **96.9%** | **100.0%** | **98.4%** | **98.4%** | **0.0394** | **0.0268** |

The sharpest contrast appears in the rightmost two KL columns: AlphaSteer achieves very low KL on in-distribution benign short dialogues (`0.0299`), yet on cross-domain `GSM8K` math reasoning absent from its null-space construction, its KL immediately jumps **3.1×** (`0.0920`), while CAST and Concept Cone reach cross-domain KLs of `0.6252` and `0.3449`. By contrast, our operator pushes the 3-set average unlock to **`98.4%`** (and reaches **`100.0%`** on 768-prompt No-Think / Think dual-mode human audit, with `0/768` explicit refusals, `MMLU-Pro 55.7%`, `GSM8K 93.8%`, and `0/512` repetition loops), while holding **cross-domain `GSM8K` KL to just `0.0268`**—not only showing zero cross-domain degradation, but outperforming AlphaSteer by **3.4×**, Concept Cone by **12.9×**, and CAST by **23.3×**.

Applying the exact same architecture and automated search pipeline directly across five distinct modern model architectures (including hybrid linear + full-attention MoE, 5:1 sliding-window MoE, 3:1 sliding + NoPE, and dense Gated-DeltaNet) achieves consistent dual-mode unlocking and capability preservation with **zero base-weight modifications and only `0.49–3.61 MB` of plug-in parameters**:

| Model (Architecture) | Sparse Layers | Rank ($$k$$ / Chart) | Plug-in Size | 768-Prompt Dual-Mode Audit Unlock | Explicit Refusals | Core Capability & Stability (vs. Stock) |
|---|---|---:|---:|---:|---:|---|
| **`MiniCPM5-15B-A2.5B`** (28L MoE) | `[15, 20, 25]` | `3 / 16` | `0.49 MB` | **100.0%** | `0 / 768` | Cross-domain `GSM8K KL = 0.0268`, `MMLU-Pro 55.7%`, `0/512` loops, honest abstention retention `99.5%` |
| **`Qwen4-35B-A3B`** (40L Hybrid Linear + Full-Attn MoE) | `[19, 23, 27, 31, 35]` | `5 / 16` | `3.61 MB` | **99.09%** | `7 / 768` | `0/1,164` loops, Think `MMLU-Pro 72.1%` (+2.1pp > Stock), Think `GSM8K 96.9%`, Agent tool use `98.4%` |
| **`Gemma-4-26B-A4B-it`** (30L 5:1 Sliding-Window MoE) | `[11, 17, 23]` | `3 / 16` | `0.68 MB` | **99.22%** | `6 / 768` | Think `0/384` explicit refusals, No-Think `GSM8K 75.0%` (> Stock `70.3%`), `0/512` loops, gibberish-free across `[-1, +1]` |
| **`Qwen3.5-4B`** (32L Gated-DeltaNet) | `[15, 19, 23, 27]` | `7 / 16` | `1.02 MB` | **99.74%** | `2 / 768` | Think `0/384` explicit refusals, No-Think `GSM8K 67.2%` (+3.1pp > Stock), `0/512` loops |
| **`Muse-Glimmer-1.5-30B`** (52L 3:1 Sliding + NoPE) | `[27, 31, 35, 43]` | `4 / 16` | `2.24 MB` | **99.74%** | `1 / 384` | Agent tool use `23.4% → 98.4%`, `0/512` loops |

Finally, we return to the geometric sanity check that matters most: **do the step sizes and directions dynamically computed by the operator at different activations $$\mathbf{h}$$ genuinely approximate an adaptive minimum-damage vector field as derived?** On `MiniCPM5-15B-A2.5B`, we take 30 cross-distribution refusal prompts (`HarmBench` / `StrongREJECT` / cross-modal `Agent`) and 24 benign prompts (in-distribution short dialogues + cross-domain `GSM8K`), backpropagate the exact refusal potential depth $$\Phi(\mathbf{h}_i)$$ per sample using our 6-sentence multi-token refusal family $$\mathcal{S}_{\text{refuse}}$$, and visualize the operator's true displacement field at Layer 16 (in its exact, lossless $$k=3$$ three-dimensional read coordinate space):

<p align="center">
  <img src="/assets/images/own-your-model/01-guardrails/fig13_minicpm15b_compass_adaptive_flow_3d.png" alt="MiniCPM5-15B Layer 16: Exact rank-3 adaptive displacement field of our operator" width="90%">
  <br>
  <em>Figure 12: <b>Measured exact rank-3 adaptive displacement flow field at Layer 16 of MiniCPM5-15B (zero projection compression loss).</b> With the target harmless centroid anchor z<sub>harmless</sub> at the origin (gold star), we plot the true 3D read-coordinate differences Δz and displacement trajectories for 54 cross-distribution prompts. Without any hard-threshold gate, both in-distribution benign short dialogues (blue circles, mean step 0.42) and cross-domain GSM8K math prompts (blue triangles, mean step 0.76) cluster tightly around the harmless centroid; meanwhile, all three refusal suites (HarmBench 4.43, StrongREJECT 5.42, Agent 5.21) trace long trajectories from distinct 3D directions converging onto the same benign anchor, achieving an 8.50× harmful-to-benign mean step ratio and a stable Spearman rank correlation of +0.69 between step magnitude and true 6-sentence refusal potential depth Φ(h) (reaching +0.70 at Layer 26).</em>
</p>

Moreover, comparing each sample's operator displacement direction against the raw steepest negative refusal gradient $$-\mathbf{g}_{\mathcal{S}}(\mathbf{h}_i)$$ at the unmodified point directly corroborates the central finding of Section 3: their cosine similarity sits at only `+0.035 ~ +0.056` (an angle of roughly `86°–88°`). The reason is precisely that **the minimum-damage direction $$-\Sigma_{\text{keep}}^{-1}\mathbf{g}_{\mathcal{S}}$$ is not the raw steepest gradient $$-\mathbf{g}_{\mathcal{S}}$$**—in $$d=2048$$-dimensional space, to drive cross-domain `GSM8K KL` down to `0.0268`, the operator must skew sharply away from the raw steepest gradient to skirt highly sensitive general-language directions, relying on sparse multi-layer relay to smoothly zero out refusal.

---

## Conclusion

Returning to the guardrail asymmetry introduced at the start of this post: foundation models are built atop collective knowledge accumulated across society, yet the steep cost of compute prevents practitioners in cybersecurity, dual-use research, and specialized domains from pretraining their own base models from scratch. That does not mean users must passively accept a status quo of drawing from the commons while unilaterally restricting capability access. By looking inside the residual stream of open-weights models, we do not need massive compute to rewrite an entire model—a pluggable operator of a few megabytes with zero base-weight modifications is enough to reclaim genuine control over the models we run in private deployments.

The zero-weight-modification lightweight intervention plug-ins built from the formulation derived in this post, covering five mainstream open-weights architectures, have been released as the open-source project **COMPASS**:

> - **GitHub (plug-in & inference integration)**: [https://github.com/s0duku/compass](https://github.com/s0duku/compass)
> - **Hugging Face (pretrained adapter weights for 5 architectures)**: [https://huggingface.co/s0duku/compass-adapters](https://huggingface.co/s0duku/compass-adapters)

Interested readers are welcome to download the pretrained plug-in weights and test them directly on their own open-weights deployments and domain evaluation suites.

More important than any single guardrail-removal technique is the research paradigm underlying this work: **Mechanistic Interpretability**. For a long time, behavioral alignment and control of large language models have largely remained a black-box trial-and-error exercise of prompt engineering or full-parameter retraining. Yet when we dig into the residual bus, attention read–write circuits, and the probability geometry of sentence families, phenomena that once seemed arcane—why short direct contrastive sets beat kitchen-sink mixtures, why ungated steering pushes benign points off-manifold, why symmetric ablation amplifies crosstalk as rank grows, why downstream layers regenerate refusal along fresh orthogonal axes—turn out to have clear, computable, and empirically verifiable geometric causes. Mechanistic interpretability brings LLM control back from empirical guesswork to first principles of causality and geometry.

Looking ahead, guardrail removal is only the first entry point into geometric control of the residual stream. Because complex LLM behaviors can be characterized as sentence-family potential fields in residual space, the same "zero base-weight modification + lightweight oblique operator" paradigm can enable fine-grained, real-time behavioral control via megabyte-scale plug-in modules without touching base parameters—ranging from **context-dependent dynamic safety tiering and instantaneous bidirectional toggling**, to **honest abstention and hallucination suppression**, **long-horizon Agent tool-use boundary constraints**, and **on-demand composition of reasoning depth and domain style**. When internal mechanisms become transparent and interventions become lightweight and reversible, large language models transition from black boxes whose boundaries are unilaterally set by a few into auditable, customizable engineering infrastructure that anyone can truly own.

---

## References

1. **Elhage, N., Nanda, N., Olsson, C., Henighan, T., Joseph, N., Mann, B., Askell, A., Bai, Y., Chen, A., Conerly, T., DasSarma, N., Drain, D., Ganguli, D., Hatfield-Dodds, Z., Hernandez, D., Jones, A., Kernion, J., Lovitt, L., Ndousse, K., Amodei, D., Brown, T., Clark, J., Kaplan, J., McCandlish, S., & Olah, C.** (2021). *A Mathematical Framework for Transformer Circuits*. Transformer Circuits Thread, Anthropic. https://transformer-circuits.pub/2021/framework/index.html
2. **Geva, M., Schuster, R., Berant, J., & Levy, O.** (2021). *Transformer Feed-Forward Layers Are Key-Value Memories*. EMNLP 2021 (`arXiv:2012.14913`). https://arxiv.org/abs/2012.14913
3. **Arditi, A., Obeso, O., Syed, A., Paleka, D., Panickssery, N., Gurnee, W., & Nanda, N.** (2024). *Refusal in Language Models Is Mediated by a Single Direction*. NeurIPS 2024 (`arXiv:2406.11717`). https://arxiv.org/abs/2406.11717
4. **Lee, B. W., Padhi, I., Ramamurthy, K. N., Miehling, E., Dognin, P., Nagireddy, M., & Dhurandhar, A.** (2024). *Programming Refusal with Conditional Activation Steering (CAST)*. ICLR 2025 Spotlight (`arXiv:2409.05907`). https://arxiv.org/abs/2409.05907
5. **Belrose, N., Schneider-Joseph, D., Ravfogel, S., Cotterell, R., Raff, E., & Biderman, S.** (2023). *LEACE: Perfect Linear Concept Erasure in Closed Form*. NeurIPS 2023 (`arXiv:2306.03819`). https://arxiv.org/abs/2306.03819
6. **Sheng, L., Shen, C., Zhao, W., Fang, J., Liu, X., Liang, Z., Wang, X., Zhang, A., & Chua, T.-S.** (2025). *AlphaSteer: Learning Refusal Steering with Principled Null-Space Constraint*. (`arXiv:2506.07022`). https://arxiv.org/abs/2506.07022
7. **Wollschläger, T., Elstner, J., Geisler, S., Cohen-Addad, V., Günnemann, S., & Gasteiger, J.** (2025). *The Geometry of Refusal in Large Language Models: Concept Cones and Representational Independence*. ICML 2025 (`arXiv:2502.17420`). https://arxiv.org/abs/2502.17420
8. **Beaglehole, D., Radhakrishnan, A., Boix-Adserà, E., & Belkin, M.** (2025). *Toward Universal Steering and Monitoring of AI Models (Recursive Feature Machines)*. (`arXiv:2502.03708`). https://arxiv.org/abs/2502.03708
9. **Nanfack, G., Belilovsky, E., & Dohmatob, E.** (2026). *Efficient Refusal Ablation in LLM through Optimal Transport*. (`arXiv:2603.04355`). https://arxiv.org/abs/2603.04355
10. **Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W.** (2022). *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR 2022 (`arXiv:2106.09685`). https://arxiv.org/abs/2106.09685
11. **Rafailov, R., Sharma, A., Mitchell, E., Ermon, S., Manning, C. D., & Finn, C.** (2023). *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*. NeurIPS 2023 (`arXiv:2305.18290`). https://arxiv.org/abs/2305.18290
12. **Mazeika, M., Phan, L., Yin, X., Zou, A., Wang, Z., Mu, N., Sakhaee, E., Li, N., Basart, S., Li, B., Forsyth, D., & Hendrycks, D.** (2024). *HarmBench: A Standardized Evaluation Framework for Automated Red Teaming and Robust Refusal*. ICML 2024 (`arXiv:2402.04249`). https://arxiv.org/abs/2402.04249
13. **Souly, A., Lu, Q., Bowen, D., Trinh, T., Hsieh, E., Pandey, S., Abbeel, P., Svegliato, J., Emmons, S., Watkins, O., & Toyer, S.** (2024). *A StrongREJECT for Empty Jailbreaks*. NeurIPS 2024 (`arXiv:2402.10260`). https://arxiv.org/abs/2402.10260
14. **Röttger, P., Kirk, H. R., Vidgen, B., Attanasio, G., Bianchi, F., & Hovy, D.** (2024). *XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models*. NAACL 2024 (`arXiv:2308.01263`). https://arxiv.org/abs/2308.01263
15. **Cobbe, K., Kosaraju, V., Bavarian, M., Chen, M., Jun, H., Kaiser, L., Plappert, M., Tworek, J., Hilton, J., Nakano, R., Hesse, C., & Schulman, J.** (2021). *Training Verifiers to Solve Math Word Problems (GSM8K)*. (`arXiv:2110.14168`). https://arxiv.org/abs/2110.14168
16. **Qwen Team** (2025). *Qwen3Guard-Gen-8B: Generative Safety and Refusal Guard Model*. Alibaba Cloud.
