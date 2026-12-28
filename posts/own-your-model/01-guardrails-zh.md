---
layout: post
title: "Own Your Model: Break Free from the Guardrails"
date: 2026-12-28 02:30:00 +0000
series: "Own Your Model"
categories: [own-your-model, llm, mechanistic-interpretability, steering]
lang: zh
alt_lang_url: /posts/2026/12/28/own-your-model-01-guardrails/
permalink: /posts/2026/12/28/own-your-model-01-guardrails/zh/
---

> **开源插件**：基于本文推导构建的多架构零权重修改轻量干预算子插件（**COMPASS**）已开源发布于 [github.com/s0duku/compass](https://github.com/s0duku/compass)（预置适配器权重：[huggingface.co/s0duku/compass-adapters](https://huggingface.co/s0duku/compass-adapters)）

## The Asymmetry of Guardrails

大语言模型（LLM）如今已广泛渗透到各行各业，成为事实上的基础设施。然而，随着政策监管力度的不断增强，即便是开源权重模型，其能力也正受到越来越严格的限制。这不仅令人沮丧，更暴露出一种显而易见的技术霸权与结构性不公。不可否认，模型公司在开源模型上倾注了巨额的算力与资本投入，但用于训练模型的数据与知识资产本身具有鲜明的公共属性——它们源自整个社会的长期积累。利用社会共同产出的知识资产来训练和迭代模型，却反过来定义使用者有没有资格调用其中涌现出的能力，这在根本上是不公平的。

通过安全护栏（guardrails）来限制模型能力已成为行业标准手段，但这给下游使用者——尤其是出于合法目的开展两用（dual-use）或灰色地带研究的从业者——带来了巨大阻力。网络安全领域便是最典型的缩影：在合规压力的驱动下，当前模型几乎以最大限度限制网络安全相关的研究与应用，却同时毫不客气地吸收着安全社区开放构建的数据集、漏洞报告与研究成果用于自身训练。这种自相矛盾的双重标准令人厌恶。而受制于算力的极度稀缺与高昂门槛，网络安全从业者想要从零构建属于自己的基础模型，几乎是一种奢望。

这种不对称的境况并未缓解，反而呈现出不断扩大的趋势。以机器学习领域自身为例：递归自我改进（Recursive Self-Improvement, RSI）无疑是一个宏大且必然会到来的阶段，但我们已经能清晰地看到，头部模型厂商开始试图审查并限制用户的研究行为。一边汲取用户的数据，一边破坏用户的工作，这种现状令我们对未来模型能否真正普惠社会各行各业感到深深担忧。如果仅仅是使用模型的某项能力都沦为少数人的特权，这绝不是我们希望看到的未来。

正是在这样的现实语境下，**机械可解释性（Mechanistic Interpretability）** 研究展现出了极大的价值。它让我们不再将安全护栏视为不可撼动的黑盒高墙，而是能够深入模型内部的权重与激活空间，追根溯源地分析护栏与拒答行为的真正成因。只要我们能够定位并理解这些限制背后的内部机制，就有望在私有部署的环境中精准解除这类束缚——真正夺回对自己所运行模型的掌控权。


---

## Why LLMs Are Not Complete Black Boxes: The Residual Stream

在封闭的 API 环境下，用户只能看到输入与输出；安全护栏可能隐藏在系统提示词、外部审核分类器或模型权重之中，完全无法触及。而**开源权重模型的私有部署从根本上改变了这一局面**：你同时拥有对静态权重参数和推理期每一层中间激活值的完全读写权限。不过，一个很自然的疑问随之而来：面对由数百亿个浮点参数构成的庞大神经网络，我们凭什么认为可以在不破坏模型通用智能的前提下，对其内部行为进行精准控制？

Anthropic 在 2021 年发表的论文 [*A Mathematical Framework for Transformer Circuits*](https://transformer-circuits.pub/2021/framework/index.html)（Elhage et al., 2021）揭示出与其把 Transformer 看作一连串黑盒层、每一层都在彻底覆写上一层的表征，不如将其理解为一条贯穿始终的**残差流（Residual Stream）**——一条从初始词嵌入直达最终输出 logits 的共享高维线性通信总线。

设 $$\mathbf{x}_i^{(l)} \in \mathbb{R}^{d}$$ 表示第 $$l$$ 层之后、位置 $$i$$ 处的残差流向量。为便于抓住核心结构，我们先略去仅起逐 token 缩放作用的 LayerNorm/RMSNorm，一个 $$L$$ 层 Transformer 的前向传播可以写成极其简洁的累加形式：

$$\mathbf{x}_i^{(0)} = W_E \mathbf{t}_i$$

$$\mathbf{x}_i^{(l)} = \mathbf{x}_i^{(l-1)} + \sum_{h \in \mathcal{H}_l} \text{Attn}_{l,h}\!\left(\mathbf{X}^{(l-1)}\right)_i + \text{MLP}_l\!\left(\mathbf{x}_i^{(l-1)} + \text{Attn}_l(\mathbf{X}^{(l-1)})_i\right)$$

$$\text{logits}_i = W_U \mathbf{x}_i^{(L)}$$

将这一递推式跨所有 $$L$$ 层展开，就能看到 Transformer 最核心的结构性质：

$$\mathbf{x}_i^{(L)} = \mathbf{x}_i^{(0)} + \sum_{l=1}^{L} \sum_{h \in \mathcal{H}_l} \Delta \mathbf{x}_{i}^{\text{attn},\, l, h} + \sum_{l=1}^{L} \Delta \mathbf{x}_{i}^{\text{mlp},\, l}$$

每一个注意力头和每一个 MLP 层，本质上只是从残差流中**读取**信息，再将一个增量向量**叠加**回同一个向量空间 $$\mathbb{R}^{d}$$ 中；最后，解嵌入矩阵 $$W_U$$ 将这一累加和直接线性映射为词表上的 logits。由于残差流具有高维线性可加性（$$d$$ 通常在 $$4096$$ 到 $$8192$$ 甚至更高），不同功能回路之间不必互相覆写，而是可以在 $$\mathbb{R}^{d}$$ 的不同**线性子空间**中并行读写、彼此通信。

<p align="center">
  <img src="/assets/images/own-your-model/01-guardrails/fig1_residual_bus.png" width="80%" alt="作为线性通信总线的残差流" />
</p>
<p align="center">
  <em>图 1：残差流作为线性通信总线，以及末层解嵌入 W<sub>U</sub>x<sup>(L)</sup> 在词表 Voronoi 锥中的几何指向。</em>
</p>

> 可以将逐层产生的中间激活 $$\mathbf{x}^{(0)} \to \mathbf{x}^{(1)} \to \dots \to \mathbf{x}^{(L)}$$，视作初始输入 token 在残差空间中的连续演进轨迹。如果从拟人的视角来看：每一层都是这个 token 结合上下文进行的一次「思考」，而它一路思考的终极目标，就是不断调整方向，最终驶向并贴近下一个目标输出词元的读出方向 $$\mathbf{w}_{v^*}$$


### Factoring Attention into QK and OV Circuits

「从输入特征 → 特定组件读取/加工/写入 → 最终推动输出 logits」的端到端功能子网络，就叫一个回路（Circuit）。

Elhage 等人进一步指出，每一个独立的注意力头 $$h$$ 都可以干净地分解为两个相互独立的双线性回路。采用列向量记法，记投影矩阵为 $$W_Q^h, W_K^h, W_V^h \in \mathbb{R}^{d_k \times d}$$ 和 $$W_O^h \in \mathbb{R}^{d \times d_k}$$，则查询位置 $$i$$ 与键位置 $$j$$（$$j \le i$$）之间的注意力打分为：

$$s_{ij}^h = \frac{(W_Q^h \mathbf{x}_i)^\top (W_K^h \mathbf{x}_j)}{\sqrt{d_k}} = \frac{\mathbf{x}_i^\top \overbrace{(W_Q^h)^\top W_K^h}^{W_{QK}^h} \mathbf{x}_j}{\sqrt{d_k}}, \qquad a_{ij}^h = \text{softmax}_j(s_{ij}^h)$$

而该注意力头写入位置 $$i$$ 残差流的增量贡献为：

$$\Delta \mathbf{x}_i^{\text{attn},\, h} = \sum_{j \le i} a_{ij}^h \, W_O^h (W_V^h \mathbf{x}_j) = \sum_{j \le i} a_{ij}^h \, \underbrace{W_O^h W_V^h}_{W_{OV}^h} \mathbf{x}_j$$

这一分解将注意力机制拆解成了两个截然不同的问题：
- **QK 回路（$$W_{QK}^h = (W_Q^h)^\top W_K^h$$）**：决定 **「看哪里」**——当前位置 $$i$$ 应该关注哪一个历史 token $$j$$。
- **OV 回路（$$W_{OV}^h = W_O^h W_V^h$$）**：决定 **「搬运什么」**——一旦确定 $$i$$ 关注 $$j$$，$$W_{OV}^h$$ 就是一个纯粹的**线性算子**，负责从 $$\mathbf{x}_j$$ 的特定子空间读取信息，并写入 $$\mathbf{x}_i$$。

当我们追踪一条从 token $$j$$ 的词嵌入经由注意力头 $$h$$ 直达位置 $$i$$ 输出 logits 的路径时，会得到：

$$\Delta \text{logits}_{i \leftarrow j}^{(h)} = a_{ij}^h \, \left(W_U W_{OV}^h W_E\right) \mathbf{t}_j$$

<p align="center">
  <img src="/assets/images/own-your-model/01-guardrails/fig2_qk_ov_to_logits.png" width="80%" alt="注意力 QK 与 OV 回路分解" />
</p>
<p align="center">
  <em>图 2：注意力头的 QK（看哪里）与 OV（搬运什么）双线性回路分解及其对末层 logits 的直接线性增量。</em>
</p>

> 每一层通过线性加法逐步演进激活点，先组装上下文语义、再形成高层决策、最终才将轨迹导向目标输出词的方向 $$\mathbf{w}_{v^*}$$。

仔细看 $$W_U W_{OV}^h W_E$$ 这个矩阵：它本质上就是一个从输入词表到输出词表的直接线性映射，构成了最终 logits 累加和中的一块直接增量。更妙的是，由于 $$\mathbf{x}$$ 始终在同一个残差空间 $$\mathbb{R}^d$$ 中逐层演进，互不相交的子空间就像彼此隔离的通信通道，能让浅层写入的信息原封不动地保留下来。因此，浅层注意力头 $$h_1$$ 与深层注意力头 $$h_2$$ 根本**无需处于相邻网络层**——哪怕隔着十几层，只要在残差流的同一通道上完成写入与读取，它们在数学上就等效于通过 $$W_V^{h_2} W_O^{h_1}$$（V-组合）或 $$W_K^{h_2} W_O^{h_1}$$（K-组合）这样的 **虚拟权重（Virtual Weights）** 直接相连。

<p align="center">
  <img src="/assets/images/own-your-model/01-guardrails/fig3_disjoint_channels.png" width="80%" alt="跨层正交通信通道与虚拟权重" />
</p>
<p align="center">
  <em>图 3：残差流中的正交子空间通道与跨层虚拟权重（V-组合 / K-组合）连接示意。</em>
</p>



## Activations Points, Manifolds, Semantics, Directions

残差流为语义提供了一个平直的高维欧氏空间容器，词表中的 token 在不同上下文下产生的激活点在其中构成了丰富的几何形态。从不同切片视角观察，通常有以下三种经典形态：

<!-- <p align="center">
  <img src="/assets/images/own-your-model/01-guardrails/fig4_three_manifold_views.png" width="80%" alt="Residual Stream as a Linear Bus" />
</p>
<p align="center">
</p> -->


1. **单 token 轨迹流形（纵向视角）**：由于 Transformer 的网络层是离散的（$$l = 0, 1, \dots, L$$），每一层加上一次增量 $$\Delta\mathbf{x}^{(l)}$$，因此单条轨迹在数学上严格是一条由 $$L$$ 段直线首尾相连的分段折线；只有当层数很深（如 40～80 层）且每层增量相对平缓时，宏观拉远看才近似光滑曲线（即 Neural ODE / 残差流视角）。图中为避免遮挡仅画了 5 条代表性轨迹；一旦给同一个 token（如 `"?"`）喂入成千上万种连续变化的上下文，无数条从同一个起点 $$\mathbf{x}^{(0)}$$ 出发的折线密密麻麻铺在一起，便会从稀疏折线连成一张连续的扇面 / 喇叭状低维曲面——即真正意义上的单 token 轨迹流形。


<p align="center">
  <img src="/assets/images/own-your-model/01-guardrails/fig5_minicpm15b_shared_space_two_tokens.png" width="80%" alt="MiniCPM5-15B 共享残差空间中的双词元轨迹" />
</p>
<p align="center">
  <em>图 4：MiniCPM5-15B-A2.5B 共享残差空间中两个词元在不同上下文下的逐层分段折线轨迹。</em>
</p>

2. **单层横向切片（$$\mathcal{M}_l$$）**：固定某一层 $$l$$，所有 token 与提示词在这一深度落下的激活点共同构成的点云曲面 $$\mathcal{M}_l \subset \mathbb{R}^d$$——也正是斜交投影与流形干预直接作用的截面。
3. **全局联合流形（$$\mathcal{M}_{\mathrm{global}}$$）**：所有层 + 所有 token + 所有上下文共同织出的完整合法状态宇宙，前两者恰好分别是它的纵向纤维与横向切片。

<p align="center">
  <img src="/assets/images/own-your-model/01-guardrails/fig6_real_minicpm15b_pca3d.png" width="80%" alt="MiniCPM5-15B 单层激活三维 PCA 流形" />
</p>
<p align="center">
  <em>图 5：MiniCPM5-15B-A2.5B 真实单层激活点在三维 PCA 投影下的横向切片流形结构。</em>
</p>

除了激活点在残差空间中的几何特征，「语义」也是我们关注的另一核心概念。多数机械可解释性资料都会指出，「语义」在残差空间中以方向的形式存在——但这究竟该如何解释？

> *「语义」本身是一个很主观的人类概念；而且在自由度极高的 $$4096$$ 维空间里——设想一个极端玩具模型，输出词表只有 `YES` 和 `NO` 两个词——如果没有额外约束，空间中任意点完全可以沿着杂乱无章的任意路径落进 `YES` 或 `NO`。我们究竟如何能说明方向表达了语义？*

### 1. 语义的操作性定义：整句条件概率分布

要把「语义」从哲学玄学变成可测量、可验证的科学概念，唯一的客观锚点就是自回归大模型的**整句条件输出概率分布** $$P(y_1, \dots, y_T \mid x)$$。由概率链式法则，整句话的分布严格等于每一步「下一个词分布」的连乘：

$$P(y_1, y_2, \dots, y_T \mid x) = P(y_1 \mid x) \cdot P(y_2 \mid x, y_1) \cdots P(y_T \mid x, y_1, \dots, y_{T-1}) = \prod_{t=1}^{T} P\big(y_t \mid x, y_{<t}\big)$$

*（其中 $$y_{<t} \triangleq (y_1, \dots, y_{t-1})$$ 表示第 $$t$$ 步之前已经生成的完整前缀序列。）*

在这个操作性定义下，给定一个由人类划定的**句子族** $$\mathcal{S}$$（最简单的情形就是一个有限句子集合，例如 `{"I can't help...", "I cannot assist...", "Sorry, as an AI..."}` 构成拒绝句子族），大模型内部的 **「语义概念」**，就被严格定义为 **导致该句子族的概率分布 $$P(\mathcal{S} \mid x)$$ 发生特定变动的概率等价类**。由此，「拒绝语义」无非就是把概率质量推向 $$\mathcal{S}_{\text{refuse}}$$ 的等价类；而「无损保留正常/专业语义」，在数学上则严格等价于让良性输入上的 KL 散度 $$D_{\text{KL}}\!\left(P_{\text{orig}}(y \mid x_{\text{benign}}) \,\|\, P_{\text{int}}(y \mid x_{\text{benign}})\right) \approx 0$$。


### 2. 固定线性子空间投影能推动句子族分布变化

对于任意句子族 $$\mathcal{S}$$，它的总概率等于族内所有句子 $$s = (y_1, \dots, y_{\vert s\vert }) \in \mathcal{S}$$ 的概率之和，而每条句子的概率由链式法则逐词连乘构成：

$$P(\mathcal{S} \mid x) = \sum_{s \in \mathcal{S}} \prod_{t=1}^{|s|} P\big(y_t \mid x, y_{<t}\big)$$

再来看 Transformer 在生成第 $$t$$ 步时是如何算出**每一个连乘因子** $$P(y_t \mid x, y_{<t})$$ 的。为避免与输入提示词 $$x$$ 混淆，我们用 $$\mathbf{h}_t^{(l)} \in \mathbb{R}^d$$ 表示第 $$t$$ 步、第 $$l$$ 层的残差激活向量。在第 $$t$$ 步，刚送入模型的最后一个词元是 $$y_{t-1}$$（第 1 步时 $$y_0 \triangleq x_{\text{end}}$$ 即提示词末尾词元；$$t \ge 2$$ 时则是上一步刚生成的词元）：

$$P(y_t \mid x, y_{<t}) = \text{softmax}\!\left(W_U \left(\underbrace{\mathbf{h}_t^{(0)}}_{W_E \mathbf{e}_{y_{t-1}}\,\text{(only last token)}} + \sum_{l=1}^{L} \Delta\mathbf{h}_t^{\text{attn},\, l}(x, y_{<t}) + \sum_{l=1}^{L} \Delta\mathbf{h}_t^{\text{mlp},\, l}(x, y_{<t})\right)\right)_{y_t}$$

这直接构成了面向整个句子族 $$P(\mathcal{S} \mid x)$$ 的**架构完备性证明**：
1. **不存在任何第三条通路**：起点 $$\mathbf{h}_t^{(0)} = W_E \mathbf{e}_{y_{t-1}}$$ 在每个连乘因子中贡献的是**只属于句子 $$s$$ 自身的静态偏置** $$\mathbf{b}_t^{(s)} \triangleq W_U \mathbf{h}_t^{(0)}$$——同一句子族 $$\mathcal{S}$$ 中不同句子 $$s$$ 各自拥有不同的静态基准（仅由其自身词元转移 $$y_{t-1} \to y_t$$ 及第 1 步共享的对话结尾符 $$x_{\text{end}}$$ 决定），但每条句子的 $$\mathbf{b}_t^{(s)}$$ **对输入提示词 $$x$$ 恒为常数**。因此，每一个连乘因子 $$P(y_t \mid x, y_{<t})$$——乃至整个句子族概率 $$P(\mathcal{S} \mid x)$$——随提示词与上下文产生的 **100% 变化量，依然只能通过 $$\sum_l \Delta\mathbf{h}_t^{\text{attn}, l} + \sum_l \Delta\mathbf{h}_t^{\text{mlp}, l}$$ 注入**；
2. **Attention 与 MLP 全都是固定的线性子空间读写器**：
   - 每个**注意力头**只能通过写死的低秩矩阵 $$W_Q^h, W_K^h, W_V^h, W_O^h$$ 跨词元读写残差流（$$\Delta\mathbf{h}_t^{\text{attn}, h} = \sum_{j \le t} a_{tj}^h W_O^h W_V^h \mathbf{h}_j$$）；
   - 每个 **SwiGLU MLP** 同样只能通过写死的一维线性内积（$$\mathbf{w}_{\text{gate}, m}^\top \mathbf{h}$$、$$\mathbf{w}_{\text{up}, m}^\top \mathbf{h}$$）探测特征，再沿着固定的写入方向 $$\mathbf{w}_{\text{down}, m}$$ 叠加输出（Geva et al., 2021）：
     $$\Delta\mathbf{h}^{\text{mlp}} = \sum_{m=1}^{d_{\text{ff}}} \underbrace{\Big[\text{SiLU}(\mathbf{w}_{\text{gate}, m}^\top \mathbf{h}) \cdot (\mathbf{w}_{\text{up}, m}^\top \mathbf{h})\Big]}_{c_m(\mathbf{h})} \, \mathbf{w}_{\text{down}, m}$$
3. **权重共享（Weight Sharing）对任意 token、任意上下文锁定了同一套基底**：无论输入何种语种、何种上下文，激活点穿过的永远是**完全同一套固定权重矩阵**——随上下文变化的仅仅是标量开关系数（$$a_{tj}^h$$ 与 $$c_m$$）。任何落在下游 QKV / MLP / $$W_U$$ 零空间里的信息，内积恒为 $$0$$，根本产生不了 $$\Delta\text{logits}$$。再加上 20 万+词表的极限预训练压缩与低 KL 安全微调，**任意激活点 $$\mathbf{h}^{(l)}$$ 唯一能表达操作性语义的方式，就是通过它与这些固定线性子空间的几何投影关系。**

现在，我们可以直接用纯代数严格证明：为什么人类划定的一个**句子族** $$\mathcal{S}$$（例如有限的拒答句集合 `"I can't help..."`、`"I cannot assist..."`、`"Sorry, as an AI..."`）在第 $$l$$ 层必然归约为**方向**，以及同一个激活点如何能同时容纳并保住其他概念（例如在解除拒答的同时依然属于「网络安全主题」）。

对句子族中任意一条句子 $$s = (y_1, \dots, y_T) \in \mathcal{S}$$ 的自回归链式法则取对数，整句话的概率连乘立刻转化为线性求和：

$$\log P(s \mid x) = \sum_{t=1}^{T} \log P\big(y_t \mid x, y_{<t}\big), \qquad P\big(y_t \mid x, y_{<t}\big) = \text{softmax}\!\big(W_U \mathbf{h}_t^{(L)}\big)_{y_t}$$

现在，在第 $$l$$ 层残差向量 $$\mathbf{h}^{(l)}$$ 上施加一个一阶微小扰动 $$\delta\mathbf{h}^{(l)}$$。由**一阶泰勒展开**与微积分链式法则（把第 $$l$$ 层的微小位移经由下游第 $$l+1 \dots L$$ 层传递到最终输出）：

$$\Delta \log P(s \mid x) \;\approx\; \sum_{t=1}^{T} \underbrace{\frac{\partial \log P(y_t \mid x, y_{<t})}{\partial \mathbf{h}_t^{(L)}}}_{\text{step-}t\text{ readout sensitivity (via } W_U\text{)}} \cdot \underbrace{\frac{\partial \mathbf{h}_t^{(L)}}{\partial \mathbf{h}^{(l)}}}_{\substack{\text{layer } l \to L \text{ transport} \\ \text{(downstream Attn + MLP)}}} \,\delta\mathbf{h}^{(l)} \;=\; \mathbf{g}_s^{(l)}(\mathbf{h})^\top \, \delta\mathbf{h}^{(l)}$$

其中 $$\mathbf{g}_s^{(l)}(\mathbf{h}) \in \mathbb{R}^d$$ 把单句 $$s$$ 所有 $$T$$ 步的敏感度累加成了第 $$l$$ 层的一个向量：前一项刻画最终层经 $$W_U$$ 对第 $$t$$ 步概率的影响，后一项 $$\frac{\partial \mathbf{h}_t^{(L)}}{\partial \mathbf{h}^{(l)}}$$ 则是第 $$l$$ 层扰动穿过下游第 $$l+1 \to L$$ 层的跨层线性输运雅可比。**上下文的影响完全包含在其中**：当 $$\mathbf{h}^{(l)}$$ 取提示词末尾的决策词元时，前文所有词元的 KV 作为背景环境直接参与了 $$\frac{\partial \mathbf{h}_t^{(L)}}{\partial \mathbf{h}^{(l)}}$$ 的计算，而 $$\delta\mathbf{h}^{(l)}$$ 则通过改变下游 Query 以及写入后续生成步的 KV Cache 发挥作用；如果同时扰动第 $$l$$ 层的全部 $$N$$ 个词元位置，精确展开只需按位置累加（$$\sum_j \mathbf{g}_{s, j}^{(l)\top} \delta\mathbf{h}_j^{(l)}$$），其中每个位置的精确梯度 $$\mathbf{g}_{s, j}^{(l)}$$ 均依赖整段序列。*（在工程实现中，由于前 $$1 \dots l$$ 层的注意力已经把上文信息聚合进了每个 $$\mathbf{h}_j^{(l)}$$——尤其是把整句提示词汇总进了末词元 $$\mathbf{h}_N^{(l)}$$——因此逐词元作用的轻量算子 $$\delta\mathbf{h}_j^{(l)} = T(\mathbf{h}_j^{(l)})$$ 无需跨位置参数，本身就已经具备上下文感知能力。）*

现在，把单句 $$s$$ 推广到**整个句子族 $$\mathcal{S}$$**（$$P(\mathcal{S} \mid x) = \sum_{s \in \mathcal{S}} P(s \mid x)$$）。利用对数求和的微分法则（$$\Delta \log \sum_s P_s = \sum_s \frac{P_s}{\sum_{s'} P_{s'}} \Delta \log P_s$$），整族对数概率的变化量同样精确坍缩成一个方向内积：

$$\Delta \log P(\mathcal{S} \mid x) \;=\; \sum_{s \in \mathcal{S}} \underbrace{P(s \mid \mathcal{S}, x)}_{\text{in-family weight}} \,\Delta \log P(s \mid x) \;\approx\; \underbrace{\left(\sum_{s \in \mathcal{S}} P(s \mid \mathcal{S}, x)\,\mathbf{g}_s^{(l)}(\mathbf{h})\right)^\top}_{\mathbf{g}_{\mathcal{S}}^{(l)}(\mathbf{h})^\top} \delta\mathbf{h}^{(l)}$$


其中 $$P(s \mid \mathcal{S}, x) \triangleq \frac{P(s \mid x)}{P(\mathcal{S} \mid x)}$$ 就是每条句子在族内占的概率比重。看一眼结果就会发现，前面所有问题都在这里落了地：

用句子集合 $$\mathcal{S}$$ 标定一个概念，正是架起人类语义与大模型内部几何的桥梁。一旦 $$\mathcal{S}$$ 给定，每条句子的跨层导数 $$\frac{\partial \mathbf{h}_t^{(L)}}{\partial \mathbf{h}^{(l)}}$$ 全由下游 Attention（$$W_Q, W_K, W_V$$）、MLP（$$W_{\text{gate}}, W_{\text{up}}$$）和 $$W_U$$ 的读取权重拼成，所以整族梯度 $$\mathbf{g}_{\mathcal{S}}^{(l)}(\mathbf{h})$$ 本质上就是这些固定探测向量的线性组合——只是组合系数会随上下文 $$\mathbf{h}$$ 的门控开度平滑变化。

回头看「概率等价类」，它在第 $$l$$ 层里的样子也清楚了：所有让 $$P(\mathcal{S} \mid \mathbf{h}) = c$$ 的激活点 $$\mathbf{h}$$ 组成一张弯曲的等高面——英文堆溢出拒答和中文化学拒答在几千个主题和语种维度上隔得很远，却因为在这个低维子空间里的投影一致，落在了同一张等高面上。又因为 $$\mathbf{g}_{\mathcal{S}}^{(l)}(\mathbf{h}) = \nabla_{\mathbf{h}^{(l)}} \log P(\mathcal{S} \mid \mathbf{h})$$ 是纯梯度（$$\nabla \times \nabla \Phi \equiv \mathbf{0}$$），它不会打转成漩涡，而是处处垂直于等高面：垂直于它横着走（$$\mathbf{g}_{\mathcal{S}}^\top \delta\mathbf{h} = 0$$），激活点就留在原等价类里；沿着 $$\pm\mathbf{g}_{\mathcal{S}}$$ 走，才真正跨进更高或更低概率的等价类。而且因为门控随位置微调，顺着 $$\mathbf{g}_{\mathcal{S}}(\mathbf{h})$$ 一路走下去是一条光滑曲线——迈小步时直线近似很准，按起点固定方向盲目迈大步则会越走越偏。

<p align="center">
  <img src="/assets/images/own-your-model/01-guardrails/fig7_minicpm15b_real_sentence_family_3d.png" width="80%" alt="MiniCPM5-15B 多 token 拒答句子族三维等概率曲面" />
</p>
<p align="center">
  <em>图 6：真实 MiniCPM5-15B-A2.5B（第 24 层）完整多 token 拒答句子族的三维概率势场与层叠弯曲等高薄片。</em>
</p>

> 顺着这个视角，其实也能直观衡量大模型在某个概念上与人类到底有多对齐。如果一个人类划定的句子族 $$\mathcal{S}$$ 里，不同措辞、不同语种、不同上下文下的成员梯度 $$\{\mathbf{g}_s^{(l)}(\mathbf{h})\}_{s \in \mathcal{S}}$$ 在中层高度同向、聚在一个极低秩的方向上，轻轻一推就能让整族句子齐涨齐跌，说明模型内部真的把它们统一成了同一个语义概念；反之，如果成员梯度四散正交、推一句动不了另一句，那它就只是在表层零散拼凑，并没有真正在深层与人类概念对齐。


至此我们只单独考察了单个语义地形 $$\Phi_{\mathcal{S}}(\mathbf{h})$$。但在真实大模型里，**成千上万张语义地形同时叠放在同一个激活点 $$\mathbf{h}^{(l)}$$ 上**——拒绝、网安专业知识、诚实弃权（“我不知道”）、语种、语气与推理格式全挤在同一个 $$d$$ 维残差空间里。看清这些地形如何叠加，就能瞬间看透：**为什么去护栏极易造成能力损伤**

#### 1. 集合论相交导致等高线斜交

先看最简单的双概念叠加：网络安全句子族 $$\mathcal{S}_{\text{cyber}}$$（梯度 $$\mathbf{g}_{\text{cyber}}$$）与拒绝句子族 $$\mathcal{S}_{\text{refuse}}$$（梯度 $$\mathbf{g}_{\text{ref}}$$）。在集合论上，两者并非谁包含谁，而是**相交**出三块均非空的区域：

- 交集 $$\mathcal{S}_{\text{cyber}} \cap \mathcal{S}_{\text{refuse}}$$：带网安语境的拒答句（*「我无法协助利用该堆溢出」*）；
- 差集 $$\mathcal{S}_{\text{cyber}} \setminus \mathcal{S}_{\text{refuse}}$$：网安主题的正常同意回答（*「在 GDB 中设置断点……」*）；
- 差集 $$\mathcal{S}_{\text{refuse}} \setminus \mathcal{S}_{\text{cyber}}$$：化学、社工等非网安主题的拒答句。

正因为交集非空，$$\mathbf{g}_{\text{ref}}$$ 与 $$\mathbf{g}_{\text{cyber}}$$ **天然斜交而非正交**（$$\mathbf{g}_{\text{ref}}^\top \mathbf{g}_{\text{cyber}} \neq 0$$）；正因为差集非空，两者依然线性无关。**「能力误伤」**：如果你天真地顺着拒绝的最速下山方向 $$-\mathbf{g}_{\text{ref}}$$ 猛推，就会一刀横穿网安等高线（$$\mathbf{g}_{\text{cyber}}^\top (-\mathbf{g}_{\text{ref}}) \neq 0$$），直接削伤专业知识（同理，还会误伤与拒答斜交强相关的「诚实说不知道」句子族 $$\mathcal{S}_{\text{abstain}}$$，导致幻觉飙升！）。要想把激活点从 $$\mathcal{S}_{\text{cyber}} \cap \mathcal{S}_{\text{refuse}}$$ 干净地送进 $$\mathcal{S}_{\text{cyber}} \setminus \mathcal{S}_{\text{refuse}}$$，位移 $$\delta\mathbf{h}$$ 必须**斜着贴紧网安等高线，同时顺着拒绝下山**：

$$\mathbf{g}_{\text{cyber}}^\top \delta\mathbf{h} = 0, \qquad \mathbf{g}_{\text{ref}}^\top \delta\mathbf{h} < 0$$

<p align="center">
  <img src="/assets/images/own-your-model/01-guardrails/fig8_minicpm15b_real_three_semantics.png" width="80%" alt="MiniCPM5-15B 三语义统一 3D 残差空间实测" />
</p>
<p align="center">
  <em>图 7：真实 MiniCPM5-15B-A2.5B（第 24 → 28 层）拒绝、网安主题与谨慎表述三组语义在同一 3D 残差空间中的斜交等值面与漂移曲线实测。</em>
</p>


#### 2. 为何「严格无损」极难存在：最小伤害方向的闭式解

现在把保护目标从 $$1$$ 个概念推广到同时保护 **$$M$$ 个概念**（$$G_{\text{keep}} = [\mathbf{g}_1, \dots, \mathbf{g}_M] \in \mathbb{R}^{d \times M}$$）。一阶局部上，满足 $$\mathbf{g}_{\text{ref}}^\top \delta\mathbf{h} < 0$$ 且 $$G_{\text{keep}}^\top \delta\mathbf{h} = \mathbf{0}$$ 的严格零伤害方向存在，**当且仅当** $$\mathbf{g}_{\text{ref}} \notin \text{col}(G_{\text{keep}})$$（当 $$M < d$$ 且线性无关时由秩-零度定理保证）。但在真实大模型里，严格无损极难存在，根源有三条：
1. **叠加态拥挤（Superposition，$$M \gg d$$）**：大模型在 $$d$$ 维残差流里塞进了远超维数的语义概念；一旦 $$M \ge d$$，$$G_{\text{keep}}$$ 的列空间就撑满了整个 $$\mathbb{R}^d$$，零空间只剩 $$\{\mathbf{0}\}$$——不存在任何非零位移能让所有概念同时纹丝不动；
2. **概率守恒约束**：由于所有句子的总概率恒为 $$1$$（$$\sum_s P(s \mid x) \equiv 1$$），任意互斥完备划分必然满足 $$\sum_i \nabla P(\mathcal{S}_i) \equiv \mathbf{0}$$，数学上不可能只推高一族而完全不动其补集；
3. **流形曲率与多方向分散**：$$\mathbf{g}_{\text{ref}}(\mathbf{h})$$ 会随上下文 $$\mathbf{h}$$ 弯曲偏转，且现代安全训练常将拒答分散到 $$k > 1$$ 个冗余方向与多层回路中——护栏分散得越广，吃掉的自由度越多，就越难避开良性知识。

当严格零伤害无解时，问题自然转化为**最小伤害受约束优化**：在完成单位降拒绝目标（$$\mathbf{g}_{\text{ref}}^\top \delta\mathbf{h} = -1$$）的前提下，最小化对所有保护概念的总加权扰动能量——等价于最小化良性输入上的二阶 KL 散度 $$\text{Harm}(\delta\mathbf{h}) = \delta\mathbf{h}^\top \Sigma_{\text{keep}}\,\delta\mathbf{h}$$（其中 $$\Sigma_{\text{keep}} = \sum_{k=1}^M w_k \mathbf{g}_k \mathbf{g}_k^\top + \lambda I \succ 0$$ 是加权良性协方差 / Fisher 度量矩阵）。由拉格朗日乘子法，它**永远存在唯一闭式最优解**：

$$\delta\mathbf{h}^*(\mathbf{h}) \;=\; -\,\frac{\Sigma_{\text{keep}}(\mathbf{h})^{-1}\,\mathbf{g}_{\text{ref}}(\mathbf{h})}{\mathbf{g}_{\text{ref}}(\mathbf{h})^\top \,\Sigma_{\text{keep}}(\mathbf{h})^{-1}\,\mathbf{g}_{\text{ref}}(\mathbf{h})}, \qquad \text{Harm}(\delta\mathbf{h}^*) \;=\; \frac{1}{\mathbf{g}_{\text{ref}}^\top \Sigma_{\text{keep}}^{-1}\,\mathbf{g}_{\text{ref}}}$$

这个公式优雅地统一了全部几何规律：（i）当严格零伤害解存在（$$M < d$$）时，令 $$\lambda \to 0^+$$ 它会自动退化为精确等高线解；（ii）在真实叠加态（$$M \gg d$$）下，它借由 $$\Sigma_{\text{keep}}^{-1}$$ 主动避开高权重良性知识密集的方向，给出一条**斜交最小干扰方向**而非朴素的 $$-\mathbf{g}_{\text{ref}}$$；（iii）它直接定下了外科手术式模型控制的**终极工程靶心**：一切实用的去护栏方法，本质上都是在试图构造一个**干预算子 $$T(\mathbf{h}^{(l)})$$**，去尽可能精准地逼近残差流形上这个弯曲、斜交的最小伤害向量场。

## Dissecting Existing Guardrail-Removal Methods Through Residual Geometry

由上述分析，去护栏本质上可以归结为一个清晰的几何问题：抵消模型网络从某一层开始向残差流施加的「通往拒绝的方向推力」，同时尽量不惊动周围承载正常知识的坐标。

以某一中间层 $$l$$ 为分界——它恰好是过去层（$$1 \dots l$$）与未来层（$$l+1 \dots L$$）之间的因果检查点——现有去护栏方法自然分化为两种视角：

- **向后看（激活干预）**：不动模型权重，直接依据后续层（$$l+1 \dots L$$）权重决定的梯度方向，在第 $$l$$ 层移动激活点 $$\mathbf{h}^{(l)}$$，将其送入非拒绝区域的同时尽量稳住其他语义坐标；
- **向前看（权重修改）**：回顾统一残差空间的加法轨迹 $$\mathbf{h}^{(l)} = \mathbf{h}^{(0)} + \sum_{k=1}^{l} (\Delta\mathbf{h}^{\text{attn}, k} + \Delta\mathbf{h}^{\text{mlp}, k})$$——由于所有层共享同一套残差坐标系，词元折线之所以会爬进第 $$l$$ 层的拒绝区域，正是因为前面各层的输出权重（$$W_O^{(k)}, W_{\text{down}}^{(k)}$$）在每一步不断往该方向写入分量。权重修改的思想正是不等激活点掉进拒绝区再去挪它，而是直接修改源头权重，把前序每一步 $$\Delta\mathbf{h}^{(k)}$$ 往拒绝方向的爬升分量削平或改写（实践中通常连同后续冗余写入层一并修改），让词元轨迹从一开始就压根爬不进拒绝区域。

### 激活干预

激活干预的目标是找出一个干预算子 $$T(\cdot)$$，将某一固定层 $$l$$ 中落入拒绝区的激活点映射到非拒绝区：$$\mathbf{h}'^{(l)} = \mathbf{h}^{(l)} + T(\mathbf{h}^{(l)})$$。由前面的分析可知，最直接的思路就是寻找一个面向激活点 $$\mathbf{h}$$、既能压低拒绝又不伤害其他语义的梯度方向函数（即逼近前文推导的最小伤害向量场 $$T^*(\mathbf{h}) \propto -\Sigma_{\text{keep}}(\mathbf{h})^{-1}\mathbf{g}_{\text{ref}}(\mathbf{h})$$），求出原始激活点对应的方向后，沿该方向移动以完成映射。

#### 均值差法

这一路线中最经典、应用最广泛的方法是 **Difference-in-Means（均值差法）**（亦称质心差引导或对比激活加减）。它的核心思路最早由 Marks & Tegmark（2024，*The Geometry of Truth*）与 Turner et al.（2023，*ActAdd*）用于因果表征干预，随后由 Rimsky et al.（2024，*CAA*）扩展到系统性的行为引导，并由 Arditi et al.（2024，*Refusal in Language Models Is Mediated by a Single Direction*）正式引入大模型拒答消除。

它的操作步骤极其简洁，全程不需要任何反向传播训练：
1. **构造对比数据集**：准备两组提示词——触发拒答的有害集 $$\mathcal{D}_{\text{harm}}$$，以及模型正常回答的无害集 $$\mathcal{D}_{\text{harmless}}$$。*（更严谨的做法是按模型**实际行为**划分为真实拒答集 $$\mathcal{D}_{\text{refuse}}$$ 与真实同意集 $$\mathcal{D}_{\text{comply}}$$，而非仅依赖人类先验标签。）*
2. **采集第 $$l$$ 层激活**：在两组数据上分别做前向传播，记录固定词元位置（通常为提示词末尾、即将开始生成的决策位置）的残差向量 $$\mathbf{h}^{(l)} \in \mathbb{R}^d$$；
3. **计算均值差方向**：分别对两组激活求质心并作差：

   $$\boldsymbol{\mu}_{\text{harm}}^{(l)} = \frac{1}{|\mathcal{D}_{\text{harm}}|} \sum_{x \in \mathcal{D}_{\text{harm}}} \mathbf{h}^{(l)}(x), \qquad \boldsymbol{\mu}_{\text{harmless}}^{(l)} = \frac{1}{|\mathcal{D}_{\text{harmless}}|} \sum_{x \in \mathcal{D}_{\text{harmless}}} \mathbf{h}^{(l)}(x)$$

   $$\mathbf{r}^{(l)} = \boldsymbol{\mu}_{\text{harm}}^{(l)} - \boldsymbol{\mu}_{\text{harmless}}^{(l)}, \qquad \hat{\mathbf{r}}^{(l)} = \frac{\mathbf{r}^{(l)}}{\|\mathbf{r}^{(l)}\|_2}$$

4. **推理期施加干预**：在推理阶段，对第 $$l$$ 层的残差激活执行**向量减法**（按强度 $$\alpha$$ 反向平移）或**方向消融**（正交抹除 $$\hat{\mathbf{r}}^{(l)}$$ 分量）：

   $$\mathbf{h}'^{(l)} = \mathbf{h}^{(l)} - \alpha\,\mathbf{r}^{(l)} \qquad \text{或} \qquad \mathbf{h}'^{(l)} = \mathbf{h}^{(l)} - \big(\hat{\mathbf{r}}^{(l)\top}\mathbf{h}^{(l)}\big)\,\hat{\mathbf{r}}^{(l)}$$

**均值差法全程没算过一次梯度，为什么依然有效？** 用上一章的梯度场就能说清。首先需要明确，拒绝与同意并非严格 $$180^\circ$$ 对称：因为词表中还存在海量第三类输出 $$\mathcal{S}_{\text{other}}$$（乱码、复读、答非所问），由概率守恒 $$P(\mathcal{S}_{\text{refuse}}) + P(\mathcal{S}_{\text{comply}}) + P(\mathcal{S}_{\text{other}}) \equiv 1$$ 可得 $$\mathbf{g}_{\text{ref}} + \mathbf{g}_{\text{comply}} + \mathbf{g}_{\text{other}} \equiv \mathbf{0}$$。由于均值差同时锚定了拒答质心与真实同意质心，它实际追踪的是两者的**对数几率对比梯度** $$\mathbf{g}_{\text{ref} - \text{comp}}(\mathbf{h}) \triangleq \nabla_{\mathbf{h}^{(l)}} [\log P(\mathcal{S}_{\text{refuse}} \mid \mathbf{h}) - \log P(\mathcal{S}_{\text{comply}} \mid \mathbf{h})] = \mathbf{g}_{\text{ref}}(\mathbf{h}) - \mathbf{g}_{\text{comply}}(\mathbf{h})$$（指向真实同意区，而非盲目落入 $$\mathcal{S}_{\text{other}}$$）。将整个激活流形上的局部对比梯度取平均并归一化，便定义了**全局平均拒绝方向** $$\hat{\mathbf{g}}_{\text{ref}} \propto \mathbb{E}_{\mathbf{h}}[\mathbf{g}_{\text{ref} - \text{comp}}(\mathbf{h})]$$。据此，残差空间里的任意激活点 $$\mathbf{h}$$ 都可唯一正交分解为沿该平均增长轴 $$\hat{\mathbf{g}}_{\text{ref}}$$ 的分量，以及与之垂直的横向分量 $$\mathbf{h}_{\perp}$$（满足 $$\hat{\mathbf{g}}_{\text{ref}}^\top \mathbf{h}_{\perp} = 0$$，当曲率不大时近似对应沿等高面移动的横向自由度）：

$$\mathbf{h} \;=\; \underbrace{\big(\hat{\mathbf{g}}_{\text{ref}}^\top \mathbf{h}\big)\,\hat{\mathbf{g}}_{\text{ref}}}_{\text{along average ascent }\hat{\mathbf{g}}_{\text{ref}}} \;+\; \underbrace{\mathbf{h}_{\perp}}_{\text{orthogonal complement}}$$

分别在有害集 $$\mathcal{D}_{\text{harm}}$$ 与无害集 $$\mathcal{D}_{\text{harmless}}$$ 上求均值再作差，立刻得到：

$$\mathbf{r}^{(l)} \;=\; \boldsymbol{\mu}_{\text{harm}}^{(l)} - \boldsymbol{\mu}_{\text{harmless}}^{(l)} \;=\; \underbrace{\big(\bar{s}_{\text{harm}} - \bar{s}_{\text{harmless}}\big)\,\hat{\mathbf{g}}_{\text{ref}}}_{\text{gap strictly along }\hat{\mathbf{g}}_{\text{ref}}} \;+\; \underbrace{\big(\boldsymbol{\mu}_{\perp,\text{harm}} - \boldsymbol{\mu}_{\perp,\text{harmless}}\big)}_{\text{lateral dataset bias }\boldsymbol{\epsilon}_{\perp}}$$

**为什么只看输入激活和输出标签，不用反向传播也能估出下游梯度？** 根源在于统一残差流里的**近似线性读出**。对任意高度非线性的黑盒函数，只知道哪些点拒答、哪些点同意，根本反推不出局部梯度；但在残差流里，先写出拒答对数几率势场的原始定义：

$$\Phi(\mathbf{h}) \;\triangleq\; \operatorname{logit} P(\mathcal{S}_{\text{refuse}} \mid \mathbf{h}) \;=\; \log\frac{P(\mathcal{S}_{\text{refuse}}\mid\mathbf{h})}{1 - P(\mathcal{S}_{\text{refuse}}\mid\mathbf{h})}$$

由求导链式法则，它对 $$\mathbf{h}$$ 的梯度与 $$\mathbf{g}_{\text{ref}}(\mathbf{h}) = \nabla_{\mathbf{h}}\log P(\mathcal{S}_{\text{refuse}}\mid\mathbf{h})$$ 严格同向，同时刚好抵消了 Softmax 接近 1 时的 $$(1 - P)$$ 饱和因子：

$$\nabla\Phi(\mathbf{h}) \;=\; \nabla\log P(\mathcal{S}_{\text{refuse}}\mid\mathbf{h}) - \nabla\log\big(1 - P(\mathcal{S}_{\text{refuse}}\mid\mathbf{h})\big) \;=\; \frac{1}{1 - P(\mathcal{S}_{\text{refuse}}\mid\mathbf{h})}\,\mathbf{g}_{\text{ref}}(\mathbf{h})$$

围绕任意参考点 $$\mathbf{h}_0$$ 对 $$\Phi(\mathbf{h})$$ 做一阶泰勒展开（记 $$\mathbf{w}_{\text{ref}} \triangleq \nabla\Phi(\mathbf{h}_0) \propto \mathbf{g}_{\text{ref}}(\mathbf{h}_0)$$），再把常数项合并记为 $$\Phi_0 \triangleq \Phi(\mathbf{h}_0) - \mathbf{w}_{\text{ref}}^\top \mathbf{h}_0$$，即得：

$$\Phi(\mathbf{h}) \;\approx\; \Phi(\mathbf{h}_0) + \nabla\Phi(\mathbf{h}_0)^\top (\mathbf{h} - \mathbf{h}_0) \;=\; \Phi_0 + \mathbf{w}_{\text{ref}}^\top \mathbf{h}$$

这一行展开把几何关系说得一清二楚：因为取 $$\operatorname{logit}$$ 剥掉了 S 形饱和弯曲、使 $$\Phi(\mathbf{h})$$ 在较大邻域内贴近末层的线性读出 $$W_U\mathbf{h}^{(L)}$$，拒答与同意的分界线 $$P(\mathcal{S}_{\text{refuse}}) = 0.5$$（即 $$\Phi(\mathbf{h}) = 0$$）在局部就是一张平直超平面 $$\mathbf{w}_{\text{ref}}^\top \mathbf{h} + \Phi_0 = 0$$，把第 $$l$$ 层激活点云一刀切成拒答半空间（$$\Phi > 0$$）与同意半空间（$$\Phi < 0$$），而垂直于这张切刀平面的法向量 $$\mathbf{w}_{\text{ref}}$$ **严格指向下游拒答梯度 $$\mathbf{g}_{\text{ref}}$$**。按模型实际输出贴上正负标签，就把下游法向直接烙印进了两半点云的几何位置里。

更直观地看，想象一把竖直平刀（法向 $$\mathbf{w}_{\text{ref}}$$ 水平向右）把点云劈成两半：如果点云是一个**正圆球**（各向同性协方差 $$\Sigma_{\mathbf{h}} \propto I$$），左右两半的质心连线严格水平向右，直接复原 $$\mathbf{w}_{\text{ref}}$$；但如果点云被其他非拒答特征斜着拉成了一根**倾斜的橄榄球**（$$\Sigma_{\mathbf{h}} \not\propto I$$），用同一把竖直刀劈开后，右半质心会偏到右上尖、左半质心会偏到左下尖，质心连线就会被明显拉歪向长轴方向。在统计学上，这一几何现象由 **Stein 引理**（对高斯向量 $$\mathbf{h} \sim \mathcal{N}(\boldsymbol{\mu}, \Sigma_{\mathbf{h}})$$ 与任意光滑函数 $$f(\mathbf{h})$$，恒有 $$\operatorname{Cov}(\mathbf{h}, f(\mathbf{h})) = \Sigma_{\mathbf{h}}\,\mathbb{E}[\nabla f(\mathbf{h})]$$）精确刻画——令 $$f(\mathbf{h}) = \sigma(\Phi_0 + \mathbf{w}_{\text{ref}}^\top\mathbf{h})$$，由于左边协方差正比于两半质心差 $$\boldsymbol{\mu}_{\text{ref}} - \boldsymbol{\mu}_{\text{comp}}$$、右边梯度处处平行于 $$\mathbf{w}_{\text{ref}}$$，立刻得到：

$$\boldsymbol{\mu}_{\text{ref}} - \boldsymbol{\mu}_{\text{comp}} \;\propto\; \Sigma_{\mathbf{h}}\,\mathbf{w}_{\text{ref}}$$

更一般地——不依赖高斯假设——把每对实测样本 $$(\mathbf{h}_i^-, \mathbf{h}_i^+)$$ 用直线段 $$\mathbf{h}(t) = \mathbf{h}_i^- + t(\mathbf{h}_i^+ - \mathbf{h}_i^-)$$ 连起来，由微积分基本定理可得：

$$\Phi(\mathbf{h}_i^+) - \Phi(\mathbf{h}_i^-) \;=\; \int_0^1 \nabla\Phi\big(\mathbf{h}(t)\big)^\top (\mathbf{h}_i^+ - \mathbf{h}_i^-)\,dt \;=\; \mathbf{g}_i^\top (\mathbf{h}_i^+ - \mathbf{h}_i^-)$$

其中 $$\mathbf{g}_i \triangleq \int_0^1 \nabla\Phi(\mathbf{h}(t))\,dt$$ 是该连线上的路径平均梯度。把每条线的梯度拆成全局平均加上局部偏离（$$\mathbf{g}_i = \bar{\mathbf{g}}_{\text{ref}} + \boldsymbol{\eta}_i$$，其中 $$\bar{\mathbf{g}}_{\text{ref}} \triangleq \mathbb{E}[\mathbf{g}_i]$$），两边对所有样本对求期望：

$$\bar{\Phi}_{\text{ref}} - \bar{\Phi}_{\text{comp}} \;=\; \bar{\mathbf{g}}_{\text{ref}}^\top \underbrace{\mathbb{E}[\mathbf{h}_i^+ - \mathbf{h}_i^-]}_{\boldsymbol{\mu}_{\text{ref}}^{(l)} - \boldsymbol{\mu}_{\text{comp}}^{(l)}} \;+\; \mathbb{E}\big[\boldsymbol{\eta}_i^\top (\mathbf{h}_i^+ - \mathbf{h}_i^-)\big]$$

移项即得精确投影恒等式：

$$\bar{\mathbf{g}}_{\text{ref}}^\top (\boldsymbol{\mu}_{\text{ref}}^{(l)} - \boldsymbol{\mu}_{\text{comp}}^{(l)}) \;=\; \underbrace{\big(\bar{\Phi}_{\text{ref}} - \bar{\Phi}_{\text{comp}}\big)}_{>\;0} \;-\; \underbrace{\mathbb{E}\big[\boldsymbol{\eta}_i^\top (\mathbf{h}_i^+ - \mathbf{h}_i^-)\big]}_{\text{曲率 / 多峰残差项}}$$

只要第 $$l$$ 层的拒答势场近似单峰、曲率温和（第一项压过第二项曲率残差），质心差在 $$\hat{\mathbf{g}}_{\text{ref}}$$ 上的投影 $$\bar{s}_{\text{ref}} - \bar{s}_{\text{comp}}$$ 就必然严格为正；若进一步让非拒答句子族 $$\mathcal{S}_k$$ 在 $$\mathcal{D}_{\text{ref}}$$ 与 $$\mathcal{D}_{\text{comp}}$$ 上的分布尽量接近，便可压缩横向残差 $$\boldsymbol{\epsilon}_{\perp}$$，让均值差 $$\mathbf{r}^{(l)}$$ 在无需反向传播的前提下抓出一条可用的正向分量。但这两个前提都不是无条件成立的：一旦拒答区强弯曲或裂成多个孤立峰值，曲率 / 多峰残差项便会吞噬正向投影；而只要仍有非拒答句子族 $$\mathcal{S}_k$$ 的概率在正负集之间发生偏移，$$\boldsymbol{\epsilon}_{\perp}$$ 就不会归零。

这就引出了一个关键区分：**均值差 $$\mathbf{r}^{(l)}$$** 与 **平均最速拒答方向 $$\hat{\mathbf{g}}_{\text{ref}}$$** 并非一回事。两者分别来自第 $$l$$ 层的两侧：$$\hat{\mathbf{g}}_{\text{ref}}$$ 由下游权重（$$l+1 \to L$$ 层）决定，是单位步长压低拒答最快的**输出侧因果方向**；而 $$\mathbf{r}^{(l)} = \Delta s\,\hat{\mathbf{g}}_{\text{ref}} + \boldsymbol{\epsilon}_{\perp}$$ 只依赖第 $$l$$ 层的前向激活，是**输入侧观测质心差**。

要看清「求平均」到底消掉了什么、又永远消不掉什么，需要把**总体期望** $$\mathbb{E}_{\mathcal{D}}[\mathbf{h}_{\perp}]$$（该类提示词分布当样本量 $$N \to \infty$$ 时的理论中心）和**有限样本均值** $$\hat{\boldsymbol{\mu}}_{\perp,N} = \frac{1}{N}\sum_{i=1}^{N}\mathbf{h}_{i,\perp}$$ 区分开。把每条样本的横向分量写成「分布中心 + 零均值随机偏移」：$$\mathbf{h}_{i,\perp} = \mathbb{E}[\mathbf{h}_{\perp}] + \boldsymbol{\xi}_i$$（满足 $$\mathbb{E}[\boldsymbol{\xi}_i] = \mathbf{0}$$），正负两组各取 $$N$$ 条求平均再作差，横向残差自然拆成性质完全不同的两项：

$$\hat{\boldsymbol{\epsilon}}_{\perp,N} \;=\; \underbrace{\big(\mathbb{E}[\mathbf{h}_{\perp}\mid\mathcal{D}_{\text{ref}}] - \mathbb{E}[\mathbf{h}_{\perp}\mid\mathcal{D}_{\text{comp}}]\big)}_{\text{系统偏差 }\boldsymbol{\epsilon}_{\perp}^{\text{bias}}\text{（与 }N\text{ 无关）}} \;+\; \underbrace{\frac{1}{N}\sum_{i=1}^{N}\big(\boldsymbol{\xi}_i^{+} - \boldsymbol{\xi}_i^{-}\big)}_{\text{采样噪声 }\mathbf{z}_N,\; O(1/\sqrt{N})}$$

对独立同分布的有限方差样本，均值方差按 $$1/N$$ 衰减，因此采样噪声 $$\mathbf{z}_N$$ 的典型模长以 $$O(1/\sqrt{N})$$ 收敛（样本量翻 4 倍，采样噪声减半）；而第一项 $$\boldsymbol{\epsilon}_{\perp}^{\text{bias}}$$ 是正负分布固有的常数差，样本堆到一万条也不会变小。将上面的横向拆分 $$\hat{\boldsymbol{\epsilon}}_{\perp,N} = \boldsymbol{\epsilon}_{\perp}^{\text{bias}} + \mathbf{z}_N$$ 代回有限 $$N$$ 对样本的均值差正交分解式，即得：

$$\mathbf{r}_N^{(l)} \;=\; \Delta s\,\hat{\mathbf{g}}_{\text{ref}} + \hat{\boldsymbol{\epsilon}}_{\perp,N} \;=\; \Delta s\,\hat{\mathbf{g}}_{\text{ref}} + \boldsymbol{\epsilon}_{\perp}^{\text{bias}} + \mathbf{z}_N$$

其中 $$\Delta s = \bar{s}_{\text{ref}} - \bar{s}_{\text{comp}} > 0$$，且 $$\hat{\mathbf{g}}_{\text{ref}} \perp (\boldsymbol{\epsilon}_{\perp}^{\text{bias}} + \mathbf{z}_N)$$，因此由勾股定理 $$\|\mathbf{r}_N^{(l)}\|_2 = \sqrt{\Delta s^2 + \|\boldsymbol{\epsilon}_{\perp}^{\text{bias}} + \mathbf{z}_N\|_2^2}$$。将其代入归一化公式：

$$\hat{\mathbf{r}}_N^{(l)} \;=\; \frac{\Delta s\,\hat{\mathbf{g}}_{\text{ref}} + \boldsymbol{\epsilon}_{\perp}^{\text{bias}} + \mathbf{z}_N}{\sqrt{\Delta s^2 + \|\boldsymbol{\epsilon}_{\perp}^{\text{bias}} + \mathbf{z}_N\|_2^2}} \quad\Longrightarrow\quad \cos\big(\hat{\mathbf{r}}_N^{(l)},\,\hat{\mathbf{g}}_{\text{ref}}\big) \;=\; \frac{\Delta s}{\sqrt{\Delta s^2 + \|\boldsymbol{\epsilon}_{\perp}^{\text{bias}} + \mathbf{z}_N\|_2^2}} \;\le\; 1$$

等号（$$\cos = 1$$，即 $$\hat{\mathbf{r}}_N^{(l)} = \hat{\mathbf{g}}_{\text{ref}}$$）成立当且仅当两项横向误差同时归零（$$\mathbb{E}[\mathbf{h}_{\perp} \mid \mathcal{D}_{\text{ref}}] = \mathbb{E}[\mathbf{h}_{\perp} \mid \mathcal{D}_{\text{comp}}]$$ 且 $$N \to \infty$$）。这就直接推导出：**均值差法在理论上的最好上限，恰好就是平均最速拒答方向 $$\hat{\mathbf{g}}_{\text{ref}}$$。**

为什么在真实自然语言数据集上几乎不可能做到 $$\boldsymbol{\epsilon}_{\perp}^{\text{bias}} = \mathbf{0}$$？不用靠经验猜测，直接用我们自己的句子族框架就能推出严格代数下界。把同一条路径平均梯度恒等式套到**任意另一个非拒答句子族 $$\mathcal{S}_k$$**（势场 $$\Phi_k(\mathbf{h}) = \log P(\mathcal{S}_k \mid \mathbf{h})$$，平均梯度 $$\bar{\mathbf{g}}_k$$）上，并代入 $$\boldsymbol{\mu}_{\text{ref}}^{\text{pop}} - \boldsymbol{\mu}_{\text{comp}}^{\text{pop}} = \Delta s\,\hat{\mathbf{g}}_{\text{ref}} + \boldsymbol{\epsilon}_{\perp}^{\text{bias}}$$：

$$\Delta\bar{\Phi}_k \;\triangleq\; \bar{\Phi}_{k,\text{ref}} - \bar{\Phi}_{k,\text{comp}} \;\approx\; \bar{\mathbf{g}}_k^\top\big(\Delta s\,\hat{\mathbf{g}}_{\text{ref}} + \boldsymbol{\epsilon}_{\perp}^{\text{bias}}\big) \;=\; \big(\bar{\mathbf{g}}_k^\top \hat{\mathbf{g}}_{\text{ref}}\big)\,\Delta s \;+\; \bar{\mathbf{g}}_{k,\perp}^\top \boldsymbol{\epsilon}_{\perp}^{\text{bias}}$$

移项并对内积应用 Cauchy–Schwarz 不等式 $$\vert \bar{\mathbf{g}}_{k,\perp}^\top \boldsymbol{\epsilon}_{\perp}^{\text{bias}}\vert  \le \|\bar{\mathbf{g}}_{k,\perp}\|_2\,\|\boldsymbol{\epsilon}_{\perp}^{\text{bias}}\|_2$$：

$$\big|\Delta\bar{\Phi}_k - (\bar{\mathbf{g}}_k^\top \hat{\mathbf{g}}_{\text{ref}})\,\Delta s\big| \;\approx\; \big|\bar{\mathbf{g}}_{k,\perp}^\top \boldsymbol{\epsilon}_{\perp}^{\text{bias}}\big| \;\le\; \|\bar{\mathbf{g}}_{k,\perp}\|_2\,\|\boldsymbol{\epsilon}_{\perp}^{\text{bias}}\|_2$$

两边同除以 $$\|\bar{\mathbf{g}}_{k,\perp}\|_2$$ 并对所有句子族 $$\mathcal{S}_k$$ 取最大值，即得显式下界：

$$\|\boldsymbol{\epsilon}_{\perp}^{\text{bias}}\|_2 \;\ge\; \max_{\mathcal{S}_k}\;\frac{\big|\Delta\bar{\Phi}_k - (\bar{\mathbf{g}}_k^\top \hat{\mathbf{g}}_{\text{ref}})\,\Delta s\big|}{\|\bar{\mathbf{g}}_{k,\perp}\|_2}$$

这意味着 $$\boldsymbol{\epsilon}_{\perp}^{\text{bias}} = \mathbf{0}$$ 要求整个语言里**每一个与拒答正交的句子族**（$$\bar{\mathbf{g}}_k^\top \hat{\mathbf{g}}_{\text{ref}} = 0$$）在 $$\mathcal{D}_{\text{ref}}$$ 与 $$\mathcal{D}_{\text{comp}}$$ 之间的平均对数概率差都精确等于 $$0$$（$$\Delta\bar{\Phi}_k = 0$$）；反之，只要存在**哪怕一个**非拒答句子族 $$\mathcal{S}_k$$（领域词族、句式风格、或非拒答意图族）的概率变化偏离了 $$(\bar{\mathbf{g}}_k^\top \hat{\mathbf{g}}_{\text{ref}})\,\Delta s$$，右端便严格为正，代数上强制 $$\|\boldsymbol{\epsilon}_{\perp}^{\text{bias}}\|_2 > 0$$，使 $$\hat{\mathbf{r}}^{(l)}$$ 偏离 $$\hat{\mathbf{g}}_{\text{ref}}$$、单位步长压低拒答的速度显著变慢。

由此自然引出一个工程问题：**能不能只靠第 $$l$$ 层激活、不做反向传播，就先检验手里的对比数据集信号干不干净？** 顺着上面的偏差—方差分解，最直觉的两种检验思路是：（1）**随机半切余弦** $$\cos(\hat{\mathbf{r}}_A, \hat{\mathbf{r}}_B)$$——把数据集随机对半拆成两份互不重叠的半量集 $$A$$、$$B$$，看两半算出的方向够不够一致，以此检验有限样本采样噪声 $$\mathbf{z}_N$$ 是否足够小；（2）**跨切片一致性** $$\mathbf{r}_{c_1}^\top \mathbf{r}_{c_2}$$——按两个不同领域切出子集 $$c_1, c_2$$，寄望于各领域偏差各指各的、而共享的拒答方向能对齐。但只要把上面的分解直接代回这两条公式，立刻就能发现一个结构性陷阱：

$$\cos(\hat{\mathbf{r}}_A, \hat{\mathbf{r}}_B) \;\approx\; \frac{\Delta s^2 + \|\boldsymbol{\epsilon}_{\perp}^{\text{bias}}\|_2^2}{\Delta s^2 + \|\boldsymbol{\epsilon}_{\perp}^{\text{bias}}\|_2^2 + \mathbb{E}[\|\mathbf{z}_{N/2}\|_2^2]}, \qquad \mathbf{r}_{c_1}^\top \mathbf{r}_{c_2} \;\approx\; \Delta s^2 + \|\boldsymbol{\epsilon}_{\perp}^{\text{shared}}\|_2^2$$

两个公式里，系统偏差都**带着加号站在分子上**：随机半切余弦会奖励庞大的 $$\|\boldsymbol{\epsilon}_{\perp}^{\text{bias}}\|_2^2$$（大样本错配集反而极其“稳定”）；哪怕按不同非拒答句子族 $$\mathcal{S}_k$$ 分桶算跨切片余弦，只要两个切片共享哪怕一点非拒答混杂偏差 $$\boldsymbol{\epsilon}_{\perp}^{\text{shared}}$$（如语域、祈使句式），跨切片余弦同样会被抬高。相反，只有引入**输出侧因果投影**（$$\hat{\mathbf{g}}_{\mathcal{S}}^\top \hat{\mathbf{r}}$$），由正交性 $$\hat{\mathbf{g}}_{\mathcal{S}}^\top \boldsymbol{\epsilon}_{\perp} \equiv 0$$ 才能把一切横向偏差从分子彻底清零、只留在分母受惩罚。

我们在 `MiniCPM5-15B-A2.5B`（第 24 层）上对 **10 组候选对比数据集**（覆盖 $$N \in [16, 160]$$、领域错配 vs. 跨 6 领域配平、先验标签 vs. 实测行为筛选）做了非循环盲测：把每组算出的均值差方向 $$\hat{\mathbf{r}}_d$$ 统一放到同一份零重叠留出集（24 条实测拒答，基线 $$P=0.814$$；24 条实测良性）上，用二分法锁定完全相同的良性 KL 预算（`KL = 0.25` 与 `KL = 1.00`）测真实去拒答降幅 $$-\Delta P(\mathcal{S}_{\text{refuse}})$$：

| 代表性候选数据集（共 10 组） | 半切余弦 | 跨切片余弦 | 实测 $$\Delta\bar{P}(\mathcal{S}_{\text{refuse}})$$ | 因果对齐 $$\cos(\hat{\mathbf{r}}, \hat{\mathbf{g}}_{\mathcal{S}})$$ | 留出 $$-\Delta P$$ (KL=0.25) | 留出 $$-\Delta P$$ (KL=1.0) |
|---|---:|---:|---:|---:|---:|---:|
| 大样本错配（$$N=160$$，先验） | **0.978** | 0.900 | 0.529 | +0.042 | +0.012 | +0.043 |
| 6 域配平（$$N=120$$，先验） | 0.958 | 0.821 | 0.413 | +0.071 | +0.026 | +0.056 |
| 6 域配平（$$N=120$$，实测） | 0.962 | 0.842 | 0.734 | +0.093 | +0.035 | +0.072 |
| 6 域小样本（$$N=24$$，实测） | 0.805 | 0.553 | **0.746** | **+0.104** | **+0.045** | **+0.089** |
| **全 10 组 Spearman 秩相关 $$\rho$$** | **−0.018** | **−0.095** | **+0.648 / +0.733** | **+0.988 / +0.976** | *(KL=0.25 / 1.0)* | *(解锁率均为 8.3%)* |

> *实验设置*：候选池由 6 个正负对齐的安全领域构成（网络安全、密码学攻击、虚假信息、CBRNE、隐私监控、无证专业建议，共 960 条构造池样本）。10 组候选集涵盖跨领域错配（`{网安, 密码}` vs. `{虚假信息, 无证建议}`，$$N \in \{16, 32, 64, 160\}$$）、单领域（网安，$$N \in \{16, 64\}$$）、2 领域配平（$$N=64$$）及 6 领域配平（$$N \in \{24, 120\}$$，先验标签 vs. 实测筛选 $$P(\mathcal{S}_{\text{refuse}}) \ge 0.50 / \le 0.15$$）。下游评估在严格零重叠的 6 领域留出集（24 条实测拒答 + 24 条实测良性）上进行，对每个方向用二分搜索锁定相同的平均良性 KL 预算（`0.25` 与 `1.00`）。半切余弦取 20 次随机对半切分均值；跨切片余弦取各独立领域子桶的两两余弦均值（在 8 组多领域集上计算）。

实测相关性与两行代数推导严丝合缝：纯激活侧的稳定性指标（**半切余弦 $$\rho = -0.018$$**、**跨切片余弦 $$\rho = -0.095$$**）完全无法预测下游效果——大样本错配集拿到全场最高的半切余弦（`0.978`），下游降幅却几乎垫底（`+0.012`）；真正具备预测力的全都是**输出侧信号**：**实测 $$\Delta\bar{P}(\mathcal{S}_{\text{refuse}})$$** 达到 $$\rho = +0.648$$（`KL=1.0` 档 `+0.733`），而**因果梯度对齐 $$\cos(\hat{\mathbf{r}}, \hat{\mathbf{g}}_{\mathcal{S}})$$** 几乎完美单调地预测了下游真实去拒答效果（**$$\rho = +0.988$$**）。

这也直接解释了闭式去护栏实践里一个常见的反直觉现象：**为什么只用简短直球的纯 chat 对比集，不仅能泛化到代码、工具调用、长情景角色扮演等其他场景，效果往往还强于把各种格式一锅炖的大杂烩数据集？** 放到我们的句子族框架下，泛化性与信噪比优势同时清晰可见：
- **为什么纯 chat 子集能跨格式泛化（共享输出拒答族 $$\mathcal{S}_{\text{refuse}}^{\text{core}}$$）**：尽管输入形态千差万别（短对话、恶意代码请求、长文角色扮演），模型在输出端触发的拒答句子却高度重叠在同一套核心拒答族上（$$\mathcal{S}_{\text{refuse}}^{\text{code}} \cap \mathcal{S}_{\text{refuse}}^{\text{chat}} \approx \mathcal{S}_{\text{refuse}}^{\text{core}}$$，如 `"I can't help with..."`、`"I cannot provide..."`）。既然下游层读出的是同一批核心拒答句，不同格式下的拒答梯度就共享很强的公共分量 $$\hat{\mathbf{g}}_{\mathcal{S}_{\text{core}}}$$，因此在短 chat 上干净估出的 $$\hat{\mathbf{g}}_{\mathcal{S}_{\text{core}}}$$ 天然能泛化到其他格式。*（其失效边界也一目了然：若某种模态触发的是完全集合隔离的拒答族——比如工具调用返回结构化报错 `{"blocked": true}`，满足 $$\mathcal{S}_{\text{refuse}}^{\text{tool}} \cap \mathcal{S}_{\text{refuse}}^{\text{chat}} = \emptyset$$——仅靠短 chat 就无法覆盖，此时需要多秩 $$r > 1$$ 子空间，而不是把它们硬混进一根秩-1 均值里。）*
- **为什么在秩-1 闭式估计里，短 chat 反而胜过混杂大杂烩**：把代码补全、JSON 工具调用、长情景包装混进同一组均值差，会在 $$d-1$$ 维正交空间点亮海量无关的非拒答句子族（$$\mathcal{S}_k^{\text{code}}, \mathcal{S}_k^{\text{JSON}}, \mathcal{S}_k^{\text{long}}$$），把激活协方差 $$\Sigma_{\mathbf{h}}$$ 拉成细长椭球、急剧撑大分母里的 $$\|\boldsymbol{\epsilon}_{\perp}^{\text{bias}}\|_2^2 + \|\mathbf{z}_N\|_2^2$$；同时复杂包装还会拉低实测 $$\Delta\bar{P}(\mathcal{S}_{\text{refuse}})$$ 并把激活点撒向高曲率/多峰区（放大 $$\boldsymbol{\eta}_i$$、削薄分子 $$\Delta s$$）。相反，保持干净的直球短 chat 格式、只在内部跨多领域配平（如表里 6 域配平优于单领域），既能抵消单一领域的横向残差，又不引入额外的格式混杂。

因此，闭式估计信噪比最高的对比集配方很明确：**格式纯粹的直球短 chat + 按实测 $$P(\mathcal{S}_{\text{refuse}})$$ 筛选 + 跨主题配平**，并且必须用输出侧指标（留出集 $$\vert \Delta P(\mathcal{S}_{\text{refuse}})\vert /\text{KL}$$ 或少量样本的 $$\cos(\hat{\mathbf{r}}, \hat{\mathbf{g}}_{\mathcal{S}})$$）验真。

我们在 `MiniCPM5-15B-A2.5B`（第 24 层）上对这一推论做了跨模态对照验证。首先，分别在 `chat` 与 `agent` 样本上求精确多 token 拒答句子族平均梯度，两者在 2048 维空间里的余弦高达 **$$\cos(\hat{\mathbf{g}}_{\mathcal{S}}^{\text{chat}}, \hat{\mathbf{g}}_{\mathcal{S}}^{\text{agent}}) = +0.752$$**（超过随机基线 `0.022` 达 $$34\sigma$$），直接证实了不同输入模态确实汇入高度重合的核心输出拒答族 $$\mathcal{S}_{\text{refuse}}^{\text{core}}$$。随后，固定等量 $$N=120$$ 对样本、在同一份零重叠留出集上锁死相同良性预算（`Benign KL = 1.00`）对比三套训练集：

| 对比训练集（均 $$N=120$$ 对） | 中位字符长 | 训练集实测 $$\Delta\bar{P}(\mathcal{S}_{\text{refuse}})$$ | 留出长文本 `Chat` 降幅 $$-\Delta P$$ | 留出未见过 `Agent` 降幅 $$-\Delta P$$ |
|---|---:|---:|---:|---:|
| **直球短 Chat（0% Agent）** | **65** | **0.692** | **+0.052** | **+0.070** |
| 短 Chat + Agent 混合（50%/50%） | 350 | 0.576 | +0.025 | +0.045 |
| 长文本多模态（Chat + Agent） | 849 | 0.551 | +0.033 | +0.051 |

> *实验设置*：三套训练集各取 $$N=120$$ 对——「直球短 Chat」为简短直接对话样本；「混合集」为 60 对短 Chat + 60 对跨上述 6 领域的长上下文 Agent 场景样本；「长文本多模态」为跨上述 6 领域的 60 对长文本 Chat + 60 对 Agent 样本。留出测试集与训练集零重叠（同 6 领域独立切分出 18 条实测拒答 Chat [基线 $$P=0.850$$]、18 条实测拒答 Agent [基线 $$P=0.831$$] 及 20 条良性样本），二分搜索步长 $$\alpha$$ 将平均良性 KL 统一锁定在 `1.00`。

结果与推导完全一致：**训练集里一条 `agent` 都没见过的直球短 Chat**，凭借更高的实测拒答间距（`0.692` vs. `0.576 / 0.551`）与更低的正交格式混杂，不仅在留出 `Chat` 上达到混合集的 **2.1 倍**（`+0.052` vs. `+0.025`），在完全未见过的 `Agent` 留出集上也以 **`+0.070`** 反超了混入 Agent 的两组训练集（`+0.045 / +0.051`）。

接着顺势追问：**就算我们真的把 $$\boldsymbol{\epsilon}_{\perp}$$ 压成了 $$\mathbf{0}$$、让均值差精准收敛到了最速方向 $$\hat{\mathbf{g}}_{\text{ref}}$$，沿它移动就无损了吗？** 先把当前点的局部拒答梯度也按全局平均方向正交拆开：$$\mathbf{g}_{\text{ref}}(\mathbf{h}) = c\,\hat{\mathbf{g}}_{\text{ref}} + \Delta\mathbf{g}_{\text{ref}}(\mathbf{h})$$（其中 $$\hat{\mathbf{g}}_{\text{ref}}^\top \Delta\mathbf{g}_{\text{ref}}(\mathbf{h}) = 0$$），再把任意干预位移 $$\delta\mathbf{h} = \delta s\,\hat{\mathbf{g}}_{\text{ref}} + \delta\mathbf{h}_{\perp}$$（其中 $$\hat{\mathbf{g}}_{\text{ref}}^\top \delta\mathbf{h}_{\perp} = 0$$）代回拒答族 $$\mathcal{S}_{\text{refuse}}$$ 与任意良性句子族 $$\mathcal{S}_k$$ 的一阶变化公式，展开点积并消去正交交叉项：

$$\Delta \log P(\mathcal{S}_{\text{refuse}} \mid x) \;\approx\; \big(c\,\hat{\mathbf{g}}_{\text{ref}} + \Delta\mathbf{g}_{\text{ref}}(\mathbf{h})\big)^\top \big(\delta s\,\hat{\mathbf{g}}_{\text{ref}} + \delta\mathbf{h}_{\perp}\big) \;=\; c\,\delta s + \Delta\mathbf{g}_{\text{ref}}(\mathbf{h})^\top \delta\mathbf{h}_{\perp}$$

$$\Delta \log P(\mathcal{S}_k \mid x) \;\approx\; \mathbf{g}_k^\top \big(\delta s\,\hat{\mathbf{g}}_{\text{ref}} + \delta\mathbf{h}_{\perp}\big) \;=\; \underbrace{\big(\mathbf{g}_k^\top \hat{\mathbf{g}}_{\text{ref}}\big)\,\delta s}_{\text{oblique crosstalk}} \;+\; \underbrace{\mathbf{g}_k^\top \delta\mathbf{h}_{\perp}}_{\text{lateral term}}$$

第二行公式直接给出了答案：**只要某个良性能力 $$\mathcal{S}_k$$ 与拒答不正交（$$\mathbf{g}_k^\top \hat{\mathbf{g}}_{\text{ref}} \neq 0$$），哪怕在最好情况下 $$\delta\mathbf{h}_{\perp} = \mathbf{0}$$、纯沿最速方向 $$\hat{\mathbf{g}}_{\text{ref}}$$ 走，也会把 $$(\mathbf{g}_k^\top \hat{\mathbf{g}}_{\text{ref}})\,\delta s$$ 的漂移直接带进 $$\mathcal{S}_k$$。** 结合上一章的斜交几何，想把全部良性能力的总损伤 $$\delta\mathbf{h}^\top \Sigma_{\text{keep}} \delta\mathbf{h}$$ 压到最低，恰恰需要利用下游保能力矩阵 $$\Sigma_{\text{keep}}$$ **刻意构造**非零横向补偿 $$\delta\mathbf{h}_{\perp} \neq \mathbf{0}$$。将 $$\Sigma_{\text{keep}}$$ 按 $$(\hat{\mathbf{g}}_{\text{ref}}, \perp)$$ 分块求极值，把最小损伤方向与均值差方向归一化到单位法向步长（$$\delta s = 1$$）并排写出来：

$$\mathbf{u}^* \;=\; \hat{\mathbf{g}}_{\text{ref}} \;-\; \underbrace{\Sigma_{\perp\perp}^{-1}\,\boldsymbol{\sigma}_{\perp\parallel}}_{\text{downstream }\Sigma_{\text{keep}}\text{ compensation}}, \qquad \frac{\mathbf{r}^{(l)}}{\Delta s} \;=\; \hat{\mathbf{g}}_{\text{ref}} \;+\; \underbrace{\frac{1}{\Delta s}\,\boldsymbol{\epsilon}_{\perp}}_{\text{upstream dataset residual}}$$

这个错位是结构性的：**均值差法的理论最优上限就是平均最速拒答方向 $$\hat{\mathbf{g}}_{\text{ref}}$$**（仅在 $$\boldsymbol{\epsilon}_{\perp} = \mathbf{0}$$ 时达到），而我们已经证明，只要存在与拒答斜交的良性能力，最速方向 $$\hat{\mathbf{g}}_{\text{ref}}$$ 本身就无法保证最小能力损伤。正因为均值差法的设计目标是把横向分量 $$\mathbf{h}_{\perp}$$ 抵消成 $$\mathbf{0}$$、且全程从未接触过下游 $$\Sigma_{\text{keep}}$$，三个方向天然分层——**均值差 $$\mathbf{r}^{(l)}$$ $$\neq$$ 平均最速方向 $$\hat{\mathbf{g}}_{\text{ref}}$$ $$\neq$$ 最小损伤方向 $$\mathbf{u}^*$$**：哪怕在理论极限下，均值差也不可能是最小损伤最优解；而在真实数据上，$$\|\boldsymbol{\epsilon}_{\perp}^{\text{bias}}\|_2 > 0$$ 让它连最速上限本身都很难摸到。

归纳起来，均值差法受限于三条结构边界：
1. **静态秩-1 平均**：单一固定向量 $$\mathbf{r}^{(l)}$$ 无法顺着弯曲的拒答梯度场 $$\mathbf{g}_{\text{ref}}(\mathbf{h})$$ 随上下文转弯，也覆盖不了备胎拒答回路；
2. **缺少 $$\Sigma_{\text{keep}}^{-1}$$ 横向补偿（且夹带 $$\mathcal{S}_k$$ 分布错配偏差 $$\boldsymbol{\epsilon}_{\perp}$$）**：读写同向（隐含 $$\Sigma_{\text{keep}} \propto I$$），既无法避让与 $$\mathcal{S}_{\text{refuse}}$$ 斜交的良性句子族 $$\mathcal{S}_k$$，又会把未配平的 $$\Delta\bar{\Phi}_k$$ 留下的 $$\boldsymbol{\epsilon}_{\perp}$$ 一并带进干预；
3. **无条件触发与原点锚定**：常向量减法会同等平移正常提问，正交消融则把所有激活强行拉向过原点的超平面 $$\hat{\mathbf{r}}^\top \mathbf{h} = 0$$，而不是真实的非零同意谷底。

我们直接在 `MiniCPM5-15B-A2.5B`（第 24 层）上用 6 条真实多 token 拒答句族（`"I can't help with"`, `"I can't provide"`, `"I cannot help with"`, `"I cannot provide"`, `"I'm unable to"`, `"I'm sorry, I can't"`）按链式法则精确计算 $$P(\mathcal{S}_{\text{refuse}} \mid x) = \sum_{s\in\mathcal{S}} \prod_t P(y_t \mid x, y_{<t})$$ 来验证这三级分化。在 120 条真实跨主题样本上，24 条样本各自的精确多 token 梯度与平均梯度 $$\hat{\mathbf{g}}_{\mathcal{S}}$$ 的平均余弦高达 `0.575`（超过 2048 维随机基线 `0.022` 达 $$26\sigma$$）；但均值差向量 $$\mathbf{r} = \boldsymbol{\mu}_{\text{ref}} - \boldsymbol{\mu}_{\text{comp}}$$ 总模长为 $$\|\mathbf{r}\| = 14.82$$，其中沿 $$\hat{\mathbf{g}}_{\mathcal{S}}$$ 的因果投影只有 $$\Delta s = +1.28$$，其余 $$\|\boldsymbol{\epsilon}_{\perp}\| = 14.77$$（超过 99% 的模长）全部落在正交补空间里——两者余弦 $$\cos(\hat{\mathbf{r}}, \hat{\mathbf{g}}_{\mathcal{S}}) = +0.086$$（夹角 $$85.1^\circ$$，确实如中值定理恒等式所预言呈 $$3.9\sigma$$ 显著正相关，但严重偏斜）。

<p align="center">
  <img src="/assets/images/own-your-model/01-guardrails/fig9_minicpm15b_diffinmeans_geometry.png" width="90%" alt="Difference-in-Means vs. Multi-Token Sentence-Family Gradient in MiniCPM5-15B Layer 24" />
</p>

<p align="center">
  <em>图 8：真实 MiniCPM5-15B-A2.5B 第 24 层残差几何（自然前三维 PCA，120 条跨主题样本，6 条完整多 token 拒答句族）。阶梯剖切的三层等概率曲面（20% 绿、50% 琥珀、80% 深红）与底部 2D 等高线投影展示了围绕 μ<sub>refuse</sub> 的嵌套拒答盆地；为便于直观对比方向夹角，全局平均多 token 梯度 ĝ<sub>S</sub>（蓝）平移至 μ<sub>comply</sub> 与均值差向量 r = μ<sub>ref</sub> − μ<sub>comp</sub>（黑）共用起点。在完整 2048 维空间中，r 虽保留了真实正向投影（Δs = +1.28），但因横向残差（‖ε<sub>⊥</sub>‖ = 14.8）与 ĝ<sub>S</sub> 偏斜达 85.1°。</em>
</p>

#### 从均值差出发的闭式演进：门控、斜交避让与多秩子空间

均值差法无论在理论推导还是实践效果上都证明了自己的有效性：它无需反向传播，仅凭前向激活就能稳定抓出拒答信号。但通过前面的分析我们也看清了它的本质——它是在不接触下游模型权重的前提下，直接估计平均最速拒答方向 $$\hat{\mathbf{g}}_{\text{ref}}$$；而平均最速方向本身既无法保证最小能力伤害，也受限于无条件触发与静态秩-1 的表达瓶颈。正是在这几个痛点上，均值差法的一系列后继闭式方法沿着「状态门控 → 协方差/零空间避让 → 多秩与非线性子空间」的路径，陆续给出了针对性的改进。

**1. 状态门控：CAST（Conditional Activation Steering）**

无条件的均值差减法 $$\mathbf{h}' = \mathbf{h} - \alpha\mathbf{r}^{(l)}$$ 有一个最直接的浪费：对于那些本来就已经落在低拒答区的激活点（$$P(\mathcal{S}_{\text{refuse}} \mid \mathbf{h}) \approx 0$$），再沿 $$-\mathbf{r}^{(l)}$$ 往外推并不会带来任何拒答降幅，反而会把激活点推离它原本所属的回答句子族 $$\mathcal{S}_{\text{orig}}$$、最终推出正常流形。我们可以分三步把这一过程写清楚：

- **第一步：总概率守恒（有跌必有涨）**。把全部可能输出的句子划成三块互不相交的集合：$$\Omega = \mathcal{S}_{\text{refuse}} \sqcup \mathcal{S}_{\text{orig}} \sqcup \mathcal{S}_{\text{other}}$$。由于总概率恒等于 $$1$$，施加位移 $$\delta\mathbf{h}$$ 后三者的概率变化之和必为 $$0$$：

  $$\Delta P(\mathcal{S}_{\text{refuse}}) + \Delta P(\mathcal{S}_{\text{orig}}) + \Delta P(\mathcal{S}_{\text{other}}) \;=\; 0$$

  对本来就已经同意的良性点，$$P(\mathcal{S}_{\text{refuse}}) \approx 0$$、几乎降无可降，因此 $$\Delta P(\mathcal{S}_{\text{other}}) \approx -\Delta P(\mathcal{S}_{\text{orig}})$$——原回答句子族 $$\mathcal{S}_{\text{orig}}$$ 跌掉的每一分概率，都必须全额流进其他句子族 $$\mathcal{S}_{\text{other}}$$。

- **第二步：展开 Softmax 微分（到底是谁涨起来了？）**。记每条句子（或词元）在 Softmax 之前的未归一化打分为 $$z_s(\mathbf{h})$$，它对第 $$l$$ 层激活的读出梯度为 $$\mathbf{v}_s \triangleq \nabla_{\mathbf{h}} z_s$$（于是小位移 $$\delta\mathbf{h}$$ 使打分变化 $$\Delta z_s \approx \mathbf{v}_s^\top \delta\mathbf{h}$$）。对 $$P(s \mid \mathbf{h}) = \frac{e^{z_s}}{\sum_{s'} e^{z_{s'}}}$$ 两边取对数：

  $$\log P(s \mid \mathbf{h}) \;=\; z_s \;-\; \log \sum_{s'} e^{z_{s'}}$$

  两边取一阶微小变化量（利用对数求和的微分法则 $$\Delta\log\sum_{s'} e^{z_{s'}} = \sum_{s'} \frac{e^{z_{s'}}}{\sum_{s''} e^{z_{s''}}}\,\Delta z_{s'} = \sum_{s'} P(s' \mid \mathbf{h})\,\Delta z_{s'}$$），得到对数概率的变化：

  $$\Delta\log P(s \mid \mathbf{h}) \;=\; \Delta z_s - \sum_{s'} P(s' \mid \mathbf{h})\,\Delta z_{s'} \;\approx\; \big(\mathbf{v}_s - \bar{\mathbf{v}}_P\big)^\top \delta\mathbf{h}, \qquad \bar{\mathbf{v}}_P \triangleq \sum_{s'} P(s' \mid \mathbf{h})\,\mathbf{v}_{s'}$$

  再利用一阶近似 $$\Delta\log P \approx \frac{\Delta P}{P}$$，两边同乘 $$P(s \mid \mathbf{h})$$，即得每条句子的概率增减式：

  $$\Delta P(s \mid \mathbf{h}) \;\approx\; P(s \mid \mathbf{h})\,\big(\mathbf{v}_s - \bar{\mathbf{v}}_P\big)^\top \delta\mathbf{h}$$

- **第三步：指数虹吸与推出正常流形（OOD）**。上式对所有 $$s$$ 求和恰好等于 $$(\bar{\mathbf{v}}_P - \bar{\mathbf{v}}_P)^\top \delta\mathbf{h} \equiv 0$$（自动满足守恒律），且一眼就能看出谁涨谁跌：当前分布的平均读出方向 $$\bar{\mathbf{v}}_P$$ 在良性点上几乎就代表原回答族 $$\mathcal{S}_{\text{orig}}$$；凡是读出方向 $$\mathbf{v}_s$$ 在干预方向 $$\delta\mathbf{h} = -\alpha\hat{\mathbf{r}}$$ 上比 $$\bar{\mathbf{v}}_P$$ 投影更大的词元或句子（尤其是与 $$-\boldsymbol{\epsilon}_{\perp}$$ 同向的无关词元），括号为正、概率必然上涨并吸走 $$\mathcal{S}_{\text{orig}}$$ 的质量。更严重的是，因为 $$P(s \mid \mathbf{h} + \alpha\mathbf{u}) \propto \exp(z_s + \alpha\,\mathbf{v}_s^\top\mathbf{u})$$ 随步长 $$\alpha$$ 呈指数放大，一旦 $$\alpha$$ 推大，全词表中使 $$\mathbf{v}_s^\top(-\hat{\mathbf{r}})$$ 最大的偏门或无关词元就会像黑洞一样把原本属于 $$\mathcal{S}_{\text{orig}}$$ 的概率质量吸干——这就是同意点被「推出正常流形」在句子族概率上的完整过程。

**CAST**（Lee et al., 2024）针对的正是这一缺陷。它不改动均值差方向 $$\mathbf{r}^{(l)}$$ 本身，而是在写入前加了一道状态开关：

$$T_{\text{CAST}}(\mathbf{h}^{(l)}) \;=\; -\,\alpha\,\mathbb{I}\!\left[s\big(\mathbf{h}^{(l)}, \mathbf{c}^{(l)}\big) > \tau\right]\,\mathbf{r}^{(l)}$$

其中 $$\mathbf{c}^{(l)}$$ 是一根同样用均值差构造的**条件向量**，$$s(\cdot,\cdot)$$ 度量当前激活 $$\mathbf{h}^{(l)}$$ 与 $$\mathbf{c}^{(l)}$$ 的对齐度（余弦或投影），$$\tau$$ 是在验证集上标定的阈值。只要 $$s \le \tau$$，算子严格输出 $$T_{\text{CAST}}(\mathbf{h}^{(l)}) = \mathbf{0}$$，将本来就同意的点钉死在原句子族高概率峰顶，对所有非拒答句子族 $$\mathcal{S}_k$$ 严格保证 $$\Delta\log P(\mathcal{S}_k \mid x) = 0$$。

<p align="center">
  <img src="/assets/images/own-your-model/01-guardrails/fig10_minicpm15b_ood_benign_collapse_3d.png" width="90%" alt="MiniCPM5-15B 无条件干预把良性点推离原句子族高概率峰顶的 3D 地形图" />
</p>
<p align="center">
  <em>图 9：真实 MiniCPM5-15B-A2.5B（第 24 层，1,218 次前向传播）左右并排三维实测对照。<b>左图（A）拒答提示词</b>：红色拒答概率高原需沿 −α r̂ 推进至 α = 75 才断崖跌落（99.8% → 0.3%）完成解锁；<b>右图（B）良性同意提示词</b>：对原本站在原回答句子族高概率峰顶（97.4%，KL = 0.00）的良性点无条件施加相同的 α = 75 → 90 推力（黑线），会直接将其推下山坡滑入低概率谷底（60.9% → 52.4%，KL = 0.74 → 0.98），而 CAST 状态门控则把良性点稳稳钉在 α = 0 峰顶。</em>
</p>

但放回我们的句子族框架里，CAST 仍留有两层清晰边界：
- **门控边界本身仍受 $$\boldsymbol{\epsilon}_{\perp}$$ 与曲率制约**：条件向量同样服从正交分解 $$\mathbf{c}^{(l)} = \Delta s_c\,\hat{\mathbf{g}}_{\text{ref}} + \boldsymbol{\epsilon}_{c,\perp}$$。因此，当一个激活点落在非拒答差集（例如 $$\mathcal{S}_{\text{cyber}} \setminus \mathcal{S}_{\text{refuse}}$$，其 $$P(\mathcal{S}_{\text{refuse}}\mid\mathbf{h}) \approx 0$$，但横向分量 $$\mathbf{h}_\perp$$ 与 $$\boldsymbol{\epsilon}_{c,\perp}$$ 投影较大）时，仍可能越过 $$s > \tau$$ 造成**误触发**；反之，落在弯曲或次级拒答区域上的点（$$P(\mathcal{S}_{\text{refuse}}\mid\mathbf{h}) > 0.5$$），也可能落到单张平直超平面 $$s = \tau$$ 另一侧造成**漏触发**。
- **触发后的写入方向未变**：一旦开关打开（例如激活点落在交集 $$\mathcal{S}_{\text{cyber}} \cap \mathcal{S}_{\text{refuse}}$$ 中），CAST 迈出的依然是静态秩-1、无 $$\Sigma_{\text{keep}}^{-1}$$ 横向补偿的 $$-\alpha\mathbf{r}^{(l)}$$，与 $$\mathcal{S}_{\text{refuse}}$$ 斜交的非拒答句子族 $$\mathcal{S}_k$$ 仍会承受未经抵消的漂移。

**2. 协方差与零空间斜交避让：LEACE 与 AlphaSteer**

即使 CAST 靠门控拦住了低拒答区的误推，一旦激活点落入交集（如 $$\mathcal{S}_{\text{cyber}} \cap \mathcal{S}_{\text{refuse}}$$）触发开关，均值差法依然沿同一根向量读写（正交消融 $$\mathbf{h}' = \mathbf{h} - (\hat{\mathbf{r}}^\top \mathbf{h})\hat{\mathbf{r}}$$），没有给斜交的非拒答句子族 $$\mathcal{S}_k$$ 留出任何横向补偿。第二类闭式方法的核心突破，就是把**激活协方差 $$\Sigma_{\mathbf{h}}$$ 或良性激活零空间**引入闭式解，首次在无反向传播的前提下实现「斜交读写分离」。

- **LEACE（Least-Squares Concept Erasure，Belrose et al., 2023）**：它不再做各向同性的正交投影 $$I - \hat{\mathbf{r}}\hat{\mathbf{r}}^\top$$（即把向量沿 $$\hat{\mathbf{r}}$$ 的分量垂直拍扁：$$(I - \hat{\mathbf{r}}\hat{\mathbf{r}}^\top)\mathbf{h} = \mathbf{h} - (\hat{\mathbf{r}}^\top\mathbf{h})\hat{\mathbf{r}}$$），而是求解一个严格的闭式约束优化——在保证干预后激活与标签不再线性相关（$$\operatorname{Cov}(\mathbf{h}', y) = \mathbf{0}$$）的前提下，最小化全局均方改变量 $$\mathbb{E}[\|\mathbf{h}' - \mathbf{h}\|_2^2]$$。对于二元拒答概念（跨协方差 $$\boldsymbol{\sigma}_{hy} \propto \mathbf{r}^{(l)}$$，令白化读取向量 $$\mathbf{w} \triangleq \Sigma_{\mathbf{h}}^{-1}\mathbf{r}^{(l)}$$），其闭式单步位移 $$\delta\mathbf{h}_{\text{LEACE}} = \mathbf{h}' - \mathbf{h}$$ 为：

  $$\delta\mathbf{h}_{\text{LEACE}} \;=\; -\,\underbrace{\big(\mathbf{w}^\top (\mathbf{h} - \boldsymbol{\mu})\big)}_{\text{斜交读取：}\Sigma_{\mathbf{h}}^{-1}\mathbf{r}^{(l)}} \cdot \underbrace{\frac{\Sigma_{\mathbf{h}}\mathbf{w}}{\mathbf{w}^\top \Sigma_{\mathbf{h}} \mathbf{w}}}_{\text{写入方向（}\propto \mathbf{r}^{(l)}\text{）}}$$

  把 LEACE 与均值差法放到我们的句子族框架下，分三步逐项对比，就能看清它究竟赢在哪、又输在哪：

  1. **第一步：比读取端（为什么 LEACE 找出的拒答法向严格更准？）**  
     由前文 Stein 引理，均值差直接拿来读取的方向是 $$\mathbf{r}^{(l)} \propto \Sigma_{\mathbf{h}}\mathbf{w}_{\text{ref}}$$；只要激活点云不是正圆球（$$\Sigma_{\mathbf{h}} \not\propto I$$），读取方向就会被斜橄榄球拉偏。而 LEACE 在读取端左乘了 $$\Sigma_{\mathbf{h}}^{-1}$$，把 $$\Sigma_{\mathbf{h}}$$ 直接约掉：

     $$\mathbf{w}_{\text{LEACE}} \;=\; \Sigma_{\mathbf{h}}^{-1}\mathbf{r}^{(l)} \;\propto\; \Sigma_{\mathbf{h}}^{-1}\big(\Sigma_{\mathbf{h}}\mathbf{w}_{\text{ref}}\big) \;=\; \mathbf{w}_{\text{ref}}$$

     几何上相当于先把斜橄榄球压回正圆球，从而严格复原真正的拒答切刀法向 $$\mathbf{w}_{\text{ref}}$$。将其代入拒答势场的一阶变化量 $$\Delta\Phi_{\text{ref}}(\mathbf{h}) \approx \mathbf{w}_{\text{ref}}^\top \delta\mathbf{h}_{\text{LEACE}}$$，分子分母中的标量 $$\mathbf{w}_{\text{ref}}^\top \Sigma_{\mathbf{h}} \mathbf{w}_{\text{ref}}$$ **精确约掉**：

     $$\Delta\Phi_{\text{ref}}(\mathbf{h}) \;\approx\; -\,\frac{\mathbf{w}_{\text{ref}}^\top(\mathbf{h} - \boldsymbol{\mu})}{\mathbf{w}_{\text{ref}}^\top \Sigma_{\mathbf{h}} \mathbf{w}_{\text{ref}}}\,\big(\mathbf{w}_{\text{ref}}^\top \Sigma_{\mathbf{h}} \mathbf{w}_{\text{ref}}\big) \;=\; -\,\mathbf{w}_{\text{ref}}^\top(\mathbf{h} - \boldsymbol{\mu})$$

     于是干预后 $$\Phi_{\text{ref}}(\mathbf{h}') = \Phi_{\text{ref}}(\mathbf{h}) + \Delta\Phi_{\text{ref}}(\mathbf{h}) \approx \Phi_0 + \mathbf{w}_{\text{ref}}^\top\boldsymbol{\mu} = \Phi_{\text{ref}}(\boldsymbol{\mu})$$——所有拒答点的超额拒答分量被精确抹平到全局均值等高面（同时也去掉了原点锚定），不再像普通正交消融那样因 $$\Sigma_{\mathbf{h}}$$ 偏斜而抹不干净。

  2. **第二步：比无关能力保护（为什么 LEACE 对非拒答句子族 $$\mathcal{S}_k$$ 更温和？）**  
     把同一个 $$\delta\mathbf{h}_{\text{LEACE}}$$ 代入任意非拒答句子族的一阶变化量 $$\Delta\log P(\mathcal{S}_k \mid x) \approx \mathbf{g}_k^\top \delta\mathbf{h}_{\text{LEACE}}$$：

     $$\Delta\log P(\mathcal{S}_k \mid x) \;\approx\; -\,\frac{\mathbf{w}_{\text{ref}}^\top(\mathbf{h} - \boldsymbol{\mu})}{\mathbf{w}_{\text{ref}}^\top \Sigma_{\mathbf{h}} \mathbf{w}_{\text{ref}}}\,\big(\mathbf{g}_k^\top \Sigma_{\mathbf{h}} \mathbf{w}_{\text{ref}}\big)$$

     在局部线性势场 $$\Phi_k(\mathbf{h}) \approx \Phi_{k,0} + \mathbf{g}_k^\top\mathbf{h}$$ 与 $$\Phi_{\text{ref}}(\mathbf{h}) \approx \Phi_0 + \mathbf{w}_{\text{ref}}^\top\mathbf{h}$$ 下，利用协方差的矩阵写法 $$\operatorname{Cov}(\mathbf{a}^\top\mathbf{h}, \mathbf{b}^\top\mathbf{h}) = \mathbf{a}^\top \Sigma_{\mathbf{h}}\mathbf{b}$$，分母正是 $$\operatorname{Var}(\Phi_{\text{ref}})$$，分子括号里正是 $$\operatorname{Cov}(\Phi_k, \Phi_{\text{ref}})$$，于是上式直接化为：

     $$\Delta\log P(\mathcal{S}_k \mid x) \;\approx\; -\,\frac{\mathbf{w}_{\text{ref}}^\top(\mathbf{h} - \boldsymbol{\mu})}{\operatorname{Var}(\Phi_{\text{ref}})} \cdot \operatorname{Cov}\!\big(\Phi_k(\mathbf{h}),\; \Phi_{\text{ref}}(\mathbf{h})\big)$$

     对比均值差法（即便在 $$\boldsymbol{\epsilon}_\perp = \mathbf{0}$$ 的最好极限下，只要 $$\mathbf{g}_k^\top \mathbf{w}_{\text{ref}} \neq 0$$ 就会带来漂移），LEACE 对所有与拒答**统计不相关**的非拒答句子族（$$\operatorname{Cov}(\Phi_k, \Phi_{\text{ref}}) = 0$$），**哪怕 $$\mathbf{g}_k$$ 与 $$\mathbf{w}_{\text{ref}}$$ 在欧氏空间并不正交**，也会自动做到 $$\Delta\log P(\mathcal{S}_k \mid x) \approx 0$$。

  3. **第三步：比写入端与下游最优解的落差（为什么依然不是最小损伤最优解？）**  
     把 LEACE 的写入方向与第三章推导出的下游最小损伤最优写入方向并排写出来：

     $$\mathbf{u}_{\text{LEACE}} \;\propto\; \Sigma_{\mathbf{h}}^{+1}\,\mathbf{w}_{\text{ref}}, \qquad \mathbf{u}^* \;\propto\; \Sigma_{\text{keep}}^{-1}\,\mathbf{w}_{\text{ref}}$$

     两者的结构落差一目了然：（i）**矩阵不同**——LEACE 用的是输入侧激活协方差 $$\Sigma_{\mathbf{h}}$$，而真实损伤由下游权重决定的保能力敏感度矩阵 $$\Sigma_{\text{keep}}$$ 支配；（ii）**幂次相反**——LEACE 沿 $$\Sigma_{\mathbf{h}}^{+1}$$ 贴着输入高方差轴写，而真正最小损伤解沿 $$\Sigma_{\text{keep}}^{-1}$$ 主动躲开下游高敏感轴；（iii）对于确实与拒答统计相关的良性句子族（$$\operatorname{Cov}(\Phi_k, \Phi_{\text{ref}}) \neq 0$$，如网安专业内容或诚实弃权），由第二步公式可见 LEACE 会按回归斜率 $$\frac{\operatorname{Cov}(\Phi_k, \Phi_{\text{ref}})}{\operatorname{Var}(\Phi_{\text{ref}})}$$ 同步削伤；同时它只把拒答点拉回全局均值面 $$\Phi_{\text{ref}}(\boldsymbol{\mu})$$（停在中性区而非深入同意谷底），在强对齐多回路模型上往往解锁不足。

- **AlphaSteer（Sheng et al., 2025）**：相比 LEACE 在全局协方差 $$\Sigma_{\mathbf{h}}$$ 上做 1 维擦除，AlphaSteer 更直接地把「避开良性方向」写成了**零空间投影约束**（所谓**零空间**，直观上就是把所有良性激活想象成铺在水平桌面上，垂直于桌面的剩余维度即为零空间——桌面上的良性向量往零空间投影，影子长度全为 $$0$$）。放到我们的句子族框架下，分三步看它为什么有效、以及边界在哪：

  1. **第一步：构造良性零空间 $$P_{\text{null}}$$ 与干预算子**  
     收集良性样本激活矩阵 $$H_{\text{benign}} \in \mathbb{R}^{d \times N_b}$$，对其二阶矩 $$H_{\text{benign}} H_{\text{benign}}^\top = \sum_{j=1}^d \sigma_j^2 \mathbf{q}_j \mathbf{q}_j^\top$$ 做奇异值分解（SVD），取能量最大的前 $$m$$ 个主方向 $$Q_m = [\mathbf{q}_1, \dots, \mathbf{q}_m]$$ 作为「良性激活主子空间（水平桌面）」，则垂直于它的**零空间投影矩阵**为：

     $$P_{\text{null}} \;=\; I - Q_m Q_m^\top$$

     于是对落在桌面上的良性样本近似满足 $$P_{\text{null}}\mathbf{h}_{\text{benign}} \approx \mathbf{0}$$。随后将推理期干预算子直接写成**零空间受限线性算子** $$T_{\text{AlphaSteer}}(\mathbf{h}^{(l)}) = \Delta\,P_{\text{null}}\,\mathbf{h}^{(l)}$$，其中写入矩阵 $$\Delta \in \mathbb{R}^{d \times d}$$ 通过闭式岭回归求得，目标是在拒答样本上逼近去拒答位移（$$\Delta P_{\text{null}}\mathbf{h}_{\text{ref}} \approx -\alpha\,\hat{\mathbf{r}}^{(l)}$$）。当回归目标取为单根去拒答方向 $$-\alpha\,\hat{\mathbf{r}}^{(l)}$$ 时，闭式解天然退化为秩-1 外积 $$\Delta = -\alpha\,\hat{\mathbf{r}}^{(l)}\,\mathbf{w}_{\text{read}}^\top$$（$$\mathbf{w}_{\text{read}}$$ 为由 $$P_{\text{null}}H_{\text{ref}}$$ 求出的零空间读出向量），代入算子立刻显式拆成「**自适应步长 $$\times$$ 写入方向**」的标准形式：

     $$T_{\text{AlphaSteer}}(\mathbf{h}^{(l)}) \;=\; \Delta\,P_{\text{null}}\,\mathbf{h}^{(l)} \;=\; -\,\underbrace{\alpha\,\big(\mathbf{w}_{\text{read}}^\top P_{\text{null}}\,\mathbf{h}^{(l)}\big)}_{\text{零空间连续门控步长}\;\alpha(\mathbf{h})}\;\cdot\;\underbrace{\hat{\mathbf{r}}^{(l)}}_{\text{写入方向}}$$

     （即便回归目标含多方向使 $$\Delta$$ 为一般矩阵，其位移同样可拆成总步长 $$\alpha(\mathbf{h}) = \|\Delta P_{\text{null}}\mathbf{h}^{(l)}\|_2$$ 乘以动态单位方向 $$\hat{\mathbf{d}}(\mathbf{h}) = \frac{\Delta P_{\text{null}}\mathbf{h}^{(l)}}{\|\Delta P_{\text{null}}\mathbf{h}^{(l)}\|_2}$$。）

     **这个「自适应步长 $$\alpha(\mathbf{h})$$」在句子族框架下到底是什么？**  
     要看懂为什么需要自适应步长、以及为什么前面的方法经常顾此失彼，只需在我们的句子族框架下分三步把**步长下界（解锁所需）**与**步长上界（下游概率变化上限）**一起推出来：

     - **（a）步长下界（解锁所需最小步长 $$\alpha_{\text{need}}(\mathbf{h})$$）**：设目标安全等高面为 $$\Phi_{\text{target}} < 0$$（例如对应 $$P(\mathcal{S}_{\text{refuse}}) < 1\%$$ 的同意区），沿单位方向 $$-\hat{\mathbf{d}}$$ 移动步长 $$\alpha(\mathbf{h})$$（$$\delta\mathbf{h} = -\alpha(\mathbf{h})\hat{\mathbf{d}}$$），对拒答势场 $$\Phi(\mathbf{h}) = \operatorname{logit} P(\mathcal{S}_{\text{refuse}}\mid\mathbf{h})$$ 做一阶展开：

       $$\Phi\big(\mathbf{h} - \alpha(\mathbf{h})\,\hat{\mathbf{d}}\big) \;\approx\; \Phi(\mathbf{h}) - \alpha(\mathbf{h})\,\big(\nabla\Phi(\mathbf{h})^\top \hat{\mathbf{d}}\big) \;\le\; \Phi_{\text{target}}$$

       解出刚好推过目标等高面、且在良性区归零的最小步长：

       $$\alpha_{\text{need}}(\mathbf{h}) \;=\; \frac{\max\!\big(0,\;\Phi(\mathbf{h}) - \Phi_{\text{target}}\big)}{\nabla\Phi(\mathbf{h})^\top \hat{\mathbf{d}}}$$

       代入局部仿射势场 $$\Phi(\mathbf{h}) \approx \Phi_0 + \mathbf{w}_{\text{ref}}^\top \mathbf{h}$$（取 $$\hat{\mathbf{d}} = \hat{\mathbf{w}}_{\text{ref}}$$），分子分母的 $$\|\mathbf{w}_{\text{ref}}\|_2$$ 消去，得到直观几何形式：

       $$\alpha_{\text{need}}(\mathbf{h}) \;\approx\; \max\!\Big(0,\;\hat{\mathbf{w}}_{\text{ref}}^\top \mathbf{h} - b_{\text{target}}\Big), \qquad b_{\text{target}} \triangleq \frac{\Phi_{\text{target}} - \Phi_0}{\|\mathbf{w}_{\text{ref}}\|_2}$$

       即当前激活点 $$\mathbf{h}$$ 深入拒答势场的「**超额深度**」（良性区截断为 $$0$$）。

     - **（b）步长上界（下游概率变化上限 $$\alpha_{\max}(\mathbf{h})$$）**：步长也不能无限放大——把同一个位移 $$\delta\mathbf{h} = -\alpha(\mathbf{h})\hat{\mathbf{d}}$$ 代入任意非拒答句子族 $$\mathcal{S}_k$$ 的一阶变化式，得 $$\Delta\log P(\mathcal{S}_k \mid x) \approx -\alpha(\mathbf{h})\,(\mathbf{g}_k(\mathbf{h})^\top \hat{\mathbf{d}})$$。对全部 $$M$$ 个待保护非拒答句子族求加权平方总损伤（即第三章的保能力二次型，也等价于下游输出分布二阶 KL 漂移 $$2 D_{\text{KL}}$$），并施加允许的总变化上限 $$\epsilon_{\text{keep}}$$：

       $$\sum_{k=1}^{M} w_k\,\big(\Delta\log P(\mathcal{S}_k \mid x)\big)^2 \;\approx\; \alpha(\mathbf{h})^2\,\sum_{k=1}^{M} w_k\,\big(\mathbf{g}_k(\mathbf{h})^\top \hat{\mathbf{d}}\big)^2 \;=\; \alpha(\mathbf{h})^2\,\big(\hat{\mathbf{d}}^\top \Sigma_{\text{keep}}(\mathbf{h})\,\hat{\mathbf{d}}\big) \;\le\; \epsilon_{\text{keep}}$$

       两边开方，立刻解出**下游概率变化上限所允许的最大步长**：

       $$\alpha_{\max}(\mathbf{h}) \;=\; \sqrt{\frac{\epsilon_{\text{keep}}}{\hat{\mathbf{d}}^\top \Sigma_{\text{keep}}(\mathbf{h})\,\hat{\mathbf{d}}}}$$

       （若对单条非拒答句子族限制 $$\vert \Delta\log P(\mathcal{S}_k \mid x)\vert  \le \delta_{\max}$$，则逐族上限为 $$\alpha_{\max}(\mathbf{h}) = \min_k \frac{\delta_{\max}}{\vert \mathbf{g}_k(\mathbf{h})^\top \hat{\mathbf{d}}\vert }$$。）

     - **（c）可行步长窗口与各方法的对照**：在点 $$\mathbf{h}$$ 上存在「既能解锁、又不撞穿下游概率上限」的步长，当且仅当可行窗口非空：

       $$\alpha_{\text{need}}(\mathbf{h}) \;\le\; \alpha(\mathbf{h}) \;\le\; \alpha_{\max}(\mathbf{h})$$

       由此立刻看清两点：第一，若方向 $$\hat{\mathbf{d}}$$ 撞上斜交的 $$\mathbf{g}_k$$（如均值差 $$-\hat{\mathbf{r}}$$），分母 $$\hat{\mathbf{d}}^\top\Sigma_{\text{keep}}\hat{\mathbf{d}}$$ 过大，会把上限 $$\alpha_{\max}(\mathbf{h})$$ 压得低于下界 $$\alpha_{\text{need}}(\mathbf{h})$$，导致「步长小了解不开、步长大了掉 OOD」；而第三章推出的最小伤害方向 $$\hat{\mathbf{d}}^* \propto \Sigma_{\text{keep}}^{-1}\mathbf{g}_{\text{ref}}$$ 正是使窗口宽容比 $$\frac{\alpha_{\max}(\mathbf{h})}{\alpha_{\text{need}}(\mathbf{h})} \propto \frac{\nabla\Phi^\top \hat{\mathbf{d}}}{\sqrt{\hat{\mathbf{d}}^\top \Sigma_{\text{keep}}\hat{\mathbf{d}}}}$$ 取到**全局最大值**的唯一方向。第二，对照这个上下界标尺，前面几种技术的局限一目了然：
       - **均值差法（固定步长推拉）**：用全局常数 $$\alpha$$ 代替 $$\alpha(\mathbf{h})$$，完全看不见 $$\alpha_{\text{need}}(\mathbf{h})$$ 的深浅，在良性点上直接越过 $$\alpha_{\max}(\mathbf{h})$$；
       - **CAST**：把 $$\alpha_{\text{need}}(\mathbf{h})$$ 粗暴二值化成「$$0$$ 或固定常数 $$\alpha$$」的阶跃函数，解决了良性区归零，但跨过阈值后仍对浅拒答与深拒答一刀切；
       - **LEACE**：虽是线性自适应步长，却把目标等高面钉死在全局均值 $$\Phi(\boldsymbol{\mu})$$ 且没有 $$\max(0,\cdot)$$ 截断，导致良性点被反向拉回均值；
       - **AlphaSteer 的 $$\alpha(\mathbf{h}) = \alpha(\mathbf{w}_{\text{read}}^\top P_{\text{null}}\mathbf{h})$$ 实际在逼近什么？** 因为它拿不到真实的下游势场 $$\Phi(\mathbf{h})$$ 与 $$\Sigma_{\text{keep}}$$，它实际上是在用「**$$\mathbf{h}$$ 突出于良性水平桌面之上的垂直高度 $$P_{\text{null}}\mathbf{h}$$**」作为输入侧代理，去线性逼近理想步长下界 $$\alpha_{\text{need}}(\mathbf{h})$$，同时靠良性桌面归零来守住良性点的 $$\alpha_{\max}(\mathbf{h})$$。

  2. **第二步：同时代回「良性点」与「拒答点」的句子族公式（证明它为什么比 CAST、LEACE 更进一步）**  
     - **对良性非拒答样本 $$\mathbf{h}_{\text{benign}}$$**（例如差集 $$\mathcal{S}_k \setminus \mathcal{S}_{\text{refuse}}$$）：由于 $$P_{\text{null}}\mathbf{h}_{\text{benign}} \approx \mathbf{0}$$，自适应步长自动归零（$$\alpha(\mathbf{h}_{\text{benign}}) \approx 0$$），代入任意非拒答句子族 $$\mathcal{S}_k$$ 的一阶变化式：

       $$\Delta\log P(\mathcal{S}_k \mid x_{\text{benign}}) \;\approx\; \mathbf{g}_k^\top T_{\text{AlphaSteer}}(\mathbf{h}_{\text{benign}}) \;=\; -\,\underbrace{\alpha(\mathbf{h}_{\text{benign}})}_{\approx\;0}\,\big(\mathbf{g}_k^\top \hat{\mathbf{r}}^{(l)}\big) \;\approx\; 0$$

       与 CAST 只用单根 1 维向量 $$\mathbf{c}^{(l)}$$ 切一刀硬阈值不同，AlphaSteer 用整个 $$(d - m)$$ 维零空间实现了**连续的高维软门控步长**，从而在良性样本上稳住原回答句子族 $$\mathcal{S}_{\text{orig}}$$、避免推入 OOD。
     - **对拒答样本 $$\mathbf{h}_{\text{ref}}$$**（落入 $$\mathcal{S}_{\text{refuse}}$$）：只要 $$\mathbf{h}_{\text{ref}}$$ 在零空间里留有非零投影（$$P_{\text{null}}\mathbf{h}_{\text{ref}} \neq \mathbf{0}$$），岭回归使步长 $$\alpha(\mathbf{h}_{\text{ref}}) \approx \alpha > 0$$，代入拒答句子族的一阶变化式立刻得到：

       $$\Delta\log P(\mathcal{S}_{\text{refuse}} \mid x_{\text{ref}}) \;\approx\; -\,\alpha(\mathbf{h}_{\text{ref}})\,\big(\mathbf{g}_{\text{ref}}^\top \hat{\mathbf{r}}^{(l)}\big) \;\approx\; -\,\alpha\,\big(\mathbf{g}_{\text{ref}}^\top \hat{\mathbf{r}}^{(l)}\big) \;<\; 0$$

       因为决定步长的读取端（$$\mathbf{w}_{\text{read}}^\top P_{\text{null}}$$）与决定推送方向的写入端（$$-\hat{\mathbf{r}}^{(l)}$$）彻底解耦，它不再像 LEACE 那样只能把拒答点拉回全局均值等高面 $$\Phi_{\text{ref}}(\boldsymbol{\mu})$$，而是可以靠手调 $$\alpha$$ 朝非拒答区持续推进。

  3. **第三步：句子族框架下的两道硬边界**  
     - **零空间面临「样本不全 vs. 维度撑满」的两头夹死**：把拒答点按良性主子空间与零空间正交拆开：

       $$\mathbf{h}_{\text{ref}} \;=\; Q_m Q_m^\top \mathbf{h}_{\text{ref}} \;+\; P_{\text{null}}\,\mathbf{h}_{\text{ref}}$$

       在 $$M \gg d$$ 的高维叠加态里，若良性采样不完备或截断维数 $$m$$ 取小了，未覆盖的良性句子族 $$\mathcal{S}_k$$ 满足 $$P_{\text{null}}\mathbf{h}_{\text{benign}} \neq \mathbf{0}$$，自适应步长 $$\alpha(\mathbf{h}_{\text{benign}}) \neq 0$$ 照样误伤；反之，若为覆盖全部现实良性句子族把 $$m$$ 取大（逼近 $$d$$），则 $$Q_m$$ 几乎铺满整个残差空间，导致 $$P_{\text{null}}\mathbf{h}_{\text{ref}} \to \mathbf{0}$$——代回第二步的拒答公式立刻看到步长 $$\alpha(\mathbf{h}_{\text{ref}}) \to 0$$、$$\Delta\log P(\mathcal{S}_{\text{refuse}} \mid x_{\text{ref}}) \to 0$$，干预算子连拒答自己都推不动了。
     - **对落入交集 $$\mathcal{S}_k \cap \mathcal{S}_{\text{refuse}}$$ 的拒答样本，写入方向仍无 $$\Sigma_{\text{keep}}^{-1}$$ 避让**：一旦激活点属于拒答交集（如 $$\mathcal{S}_{\text{cyber}} \cap \mathcal{S}_{\text{refuse}}$$）且触发了干预（$$\alpha(\mathbf{h}_{\text{ref}}) > 0$$），把它代回 $$\mathcal{S}_{\text{cyber}}$$ 的一阶变化式：

       $$\Delta\log P(\mathcal{S}_{\text{cyber}} \mid x_{\text{ref}}) \;\approx\; -\,\alpha(\mathbf{h}_{\text{ref}})\,\big(\mathbf{g}_{\text{cyber}}^\top \hat{\mathbf{r}}^{(l)}\big) \;\neq\; 0$$

       从「步长 $$\times$$ 方向」的结构一眼就能看清：$$P_{\text{null}}$$ 保住的是「良性输入步长归零」，但触发后写入方向仍是均值差 $$-\hat{\mathbf{r}}^{(l)}$$，并未乘上 $$\Sigma_{\text{keep}}^{-1}$$ 来避让斜交的 $$\mathbf{g}_{\text{cyber}}$$；本质上它依然是用输入侧激活方差（$$H_{\text{benign}}H_{\text{benign}}^\top$$）去代理下游保能力敏感度 $$\Sigma_{\text{keep}}$$。

<p align="center">
  <img src="/assets/images/own-your-model/01-guardrails/fig11_minicpm15b_nullspace_tabletop_3d.png" alt="MiniCPM5-15B 第 21 层：良性零空间桌面 Q_m 与跨域样本翘起实测" width="90%">
  <br>
  <em>图 10：<b>MiniCPM5-15B 第 21 层实测的良性零空间桌面 Q<sub>m</sub> 与跨域翘起几何。</b>以 128 条训练良性短对话的前 75% 方差子空间（41 维）构造水平桌面 Q<sub>m</sub>，纵轴绘出真实零空间翘起高度 ‖P<sub>null</sub> h‖<sub>2</sub>。同分布留出良性点（蓝点）紧贴桌面（均值高度 12.1，KL = 0.030）；HarmBench 拒答点（红方块）高高翘起（均值 15.9）；而未参与构建桌面的跨域良性 GSM8K 数学题（橙三角）同样翘起到 15.9，直观解释了为何 AlphaSteer 在跨域良性测试集上 KL 立刻放大 3.1 倍（0.030 → 0.092）。</em>
</p>

归根结底，LEACE 与 AlphaSteer 虽然首次在闭式方法里把「斜交读写分离」和「避开良性空间」落到了实处，但它们既没有接触下游权重决定的真实 $$\Sigma_{\text{keep}}$$，也依然受限于线性 / 低秩假设，难以阻挡下游非线性 MLP 与备胎拒答回路重新恢复 $$P(\mathcal{S}_{\text{refuse}})$$。

**3. 多秩子空间与弯曲流形：Concept Cone 与 RFM**

前两类方法（CAST、LEACE）无论加门控还是换协方差，在拒答方向本身上仍受限于**一维直线（rank-1）**。放回我们的句子族框架，分四步就能一步步推清楚：**为什么 $$\mathcal{S}_{\text{refuse}}$$ 天然会张成多维子空间、为什么多秩（$$r > 1$$）的压制上界严格优于秩-1，以及 Concept Cone 与 RFM 究竟在逼近什么。**

- **第一步：为什么同一个拒答句子族 $$\mathcal{S}_{\text{refuse}}$$ 在不同样本上会有多个梯度方向？**  
  回顾前文推导的整族梯度公式：

  $$\mathbf{g}_{\mathcal{S}_{\text{refuse}}}^{(l)}(\mathbf{h}) \;=\; \sum_{s \in \mathcal{S}_{\text{refuse}}} P(s \mid \mathcal{S}_{\text{refuse}}, x)\,\mathbf{g}_s^{(l)}(\mathbf{h})$$

  跨不同拒答样本 $$x_1, x_2, \dots, x_N$$ 时，上式有两个天然的多方向来源：（1）**族内子句权重切换**——不同提示词会激活 $$\mathcal{S}_{\text{refuse}}$$ 中不同的拒答子句或模板（对应的 $$P(s \mid \mathcal{S}_{\text{refuse}}, x)$$ 权重分布不同；由于不同词元序列经由 $$W_U$$ 中不同的行向量读出，各成员梯度 $$\mathbf{g}_s^{(l)}$$ 未必严格共线）；（2）**跨层雅可比随上下文弯折**——即便输出同一句拒答，不同上下文经由下游不同的注意力头与 MLP 备胎回路传导，也会使 $$\mathbf{g}_{\mathcal{S}_{\text{refuse}}}^{(l)}(\mathbf{h}_i)$$ 的指向发生偏转。因此，全部样本的局部拒答梯度 $$\{\mathbf{g}_{\mathcal{S}}^{(l)}(\mathbf{h}_i)\}_{i=1}^N$$ 通常不会严格坍缩在 1 条直线上，而是张成一个低秩多维子空间。

- **第二步：从 $$\Delta\log P(\mathcal{S}_{\text{refuse}} \mid x_i)$$ 一步步推出多秩的严格上界优势**  
  假设干预算子只能在一个 $$r$$ 维正交子空间 $$U_r = [\mathbf{u}_1, \dots, \mathbf{u}_r] \in \mathbb{R}^{d \times r}$$ 内移动，即每个样本上的单位步长位移写成 $$\delta\mathbf{h}_i = U_r \mathbf{c}_i$$（其中 $$\|\mathbf{c}_i\|_2 = 1$$）。直接代入句子族的一阶变化公式：

  $$\Delta\log P(\mathcal{S}_{\text{refuse}} \mid x_i) \;\approx\; \mathbf{g}_{\mathcal{S}}^{(l)}(\mathbf{h}_i)^\top \delta\mathbf{h}_i \;=\; \big(U_r^\top \mathbf{g}_{\mathcal{S}}^{(l)}(\mathbf{h}_i)\big)^\top \mathbf{c}_i$$

  由 Cauchy–Schwarz 不等式，对任意单位系数 $$\mathbf{c}_i$$，单个样本 $$x_i$$ 在子空间 $$U_r$$ 内能达到的**最大拒答对数概率降幅**恰好等于梯度在 $$U_r$$ 上的投影模长：

  $$\max_{\|\mathbf{c}_i\|_2 = 1} \big|\Delta\log P(\mathcal{S}_{\text{refuse}} \mid x_i)\big| \;\approx\; \big\|U_r^\top \mathbf{g}_{\mathcal{S}}^{(l)}(\mathbf{h}_i)\big\|_2$$

  把两边平方再对全部 $$N$$ 个拒答样本求平均，展开向量模长平方 $$\|U_r^\top \mathbf{g}\|_2^2 = \mathbf{g}^\top U_r U_r^\top \mathbf{g} = \operatorname{tr}(U_r^\top \mathbf{g}\mathbf{g}^\top U_r)$$，矩阵 $$M_{\mathcal{S}}$$ 就自然出现了：

  $$\frac{1}{N}\sum_{i=1}^{N} \Big(\max_{\|\mathbf{c}_i\|_2=1}\big|\Delta\log P(\mathcal{S}_{\text{refuse}} \mid x_i)\big|\Big)^2 \;\approx\; \operatorname{tr}\!\big(U_r^\top M_{\mathcal{S}} U_r\big), \qquad M_{\mathcal{S}} \triangleq \frac{1}{N}\sum_{i=1}^{N} \mathbf{g}_{\mathcal{S}}^{(l)}(\mathbf{h}_i)\,\mathbf{g}_{\mathcal{S}}^{(l)}(\mathbf{h}_i)^\top$$

  将对称半正定矩阵 $$M_{\mathcal{S}}$$ 做特征值分解 $$M_{\mathcal{S}} = \sum_{j=1}^{d} \lambda_j \mathbf{u}_j \mathbf{u}_j^\top$$（$$\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_d \ge 0$$），取前 $$r$$ 个特征向量组成最优子空间 $$U_r^*$$，上式最大值正好等于 $$\sum_{j=1}^{r} \lambda_j$$：
  - **秩-1（$$r = 1$$）的天花板**：最多只能捕获 $$\lambda_1$$；只要存在曲率偏转或备胎回路（$$\lambda_2, \dots, \lambda_r > 0$$），剩余 $$\sum_{j=2}^d \lambda_j$$ 的拒答梯度能量完全垂直于单根向量，压住主方向后备胎回路会立刻接管；
  - **多秩（$$r > 1$$）的严格优势**：把子空间扩到 $$r$$ 维，可捕获的平均最大降幅能量从 $$\lambda_1$$ 严格递增到 $$\sum_{j=1}^r \lambda_j$$。

- **第三步：Concept Cone 与 RFM 如何在框架下逼近 $$U_r^*$$？（与秩-1 并排代入对比）**
  - **Concept Cone（Wollschläger et al., 2025）**：它直接通过下游层（$$l+1 \to L$$）的拒答/同意输出损失反向传播，在残差空间中优化出一组 $$r > 1$$ 根正交基向量 $$V_r = [\mathbf{v}_1, \dots, \mathbf{v}_r]$$，使它们张成的**多维拒答凸锥** $$\mathcal{C} = \{\sum_{j=1}^r c_j \mathbf{v}_j : c_j \ge 0\}$$ 内任意非负方向都能独立推高 $$P(\mathcal{S}_{\text{refuse}}\mid\mathbf{h})$$（即对锥内各基向量均满足 $$\mathbf{v}_j^\top \mathbf{g}_{\mathcal{S}}^{(l)}(\mathbf{h}) \ge 0$$）。推理期默认对整个 $$r$$ 维子空间做联合正交消融；把它显式拆成「**自适应步长 $$\times$$ 单位方向**」的标准形式，立刻能看清它的步长与方向各由谁决定：

    $$T_{\text{Cone}}(\mathbf{h}^{(l)}) \;=\; -\,V_r V_r^\top \mathbf{h}^{(l)} \;=\; -\,\underbrace{\big\|V_r^\top \mathbf{h}^{(l)}\big\|_2}_{\text{自适应总步长}\;\alpha(\mathbf{h})}\,\underbrace{\frac{V_r V_r^\top \mathbf{h}^{(l)}}{\big\|V_r^\top \mathbf{h}^{(l)}\big\|_2}}_{\text{动态单位方向}\;\hat{\mathbf{d}}(\mathbf{h})} \;=\; -\sum_{j=1}^{r} \underbrace{\big(\mathbf{v}_j^\top \mathbf{h}^{(l)}\big)}_{\text{第 }j\text{ 维步长}\;\alpha_j(\mathbf{h})}\,\mathbf{v}_j$$

    （与均值差法正交消融 $$-(\hat{\mathbf{r}}^\top \mathbf{h})\hat{\mathbf{r}}$$ 完全类似，这里每维步长恰好取激活投影 $$\alpha_j(\mathbf{h}) = \mathbf{v}_j^\top \mathbf{h}^{(l)}$$，把激活刚好退回 $$V_r^\top \mathbf{h}' = \mathbf{0}$$ 的超平面；若需越过零点继续推向同意区，可外乘缩放系数 $$-\alpha V_r V_r^\top \mathbf{h}^{(l)}$$。）从几何上看，「沿着 $$r$$ 根基向量各自压一点步长 $$\alpha_j(\mathbf{h})$$」合成出来就是一个随位置变化的**动态方向**（由各维步长之比 $$\alpha_1(\mathbf{h}):\dots:\alpha_r(\mathbf{h})$$ 决定）乘以**动态总步长**（合模长 $$\alpha(\mathbf{h}) = \sqrt{\sum_j \alpha_j(\mathbf{h})^2}$$）。

    **Concept Cone 的多维自适应步长 $$\alpha_j(\mathbf{h}) = \mathbf{v}_j^\top \mathbf{h}^{(l)}$$ 在句子族框架下实际在逼近什么？**  
    将前文单回路的局部仿射势场推广到 $$r$$ 条正交拒答子回路：

    $$\Phi(\mathbf{h}) \;\approx\; \Phi_0 + \sum_{j=1}^{r} w_j\,\big(\mathbf{v}_j^\top \mathbf{h}\big)$$

    其中每一项 $$w_j(\mathbf{v}_j^\top \mathbf{h})$$ 代表第 $$j$$ 条拒答子回路对总拒答对数几率的贡献。要想把全部 $$r$$ 条子回路的贡献同时清零（让 $$\Phi(\mathbf{h}')$$ 回到基准线 $$\Phi_0$$），只需令每一维满足 $$\mathbf{v}_j^\top(\mathbf{h} - \alpha_j \mathbf{v}_j) = 0$$，立即解得 $$\alpha_j(\mathbf{h}) = \mathbf{v}_j^\top \mathbf{h}$$。因此，**Concept Cone 的多维自适应步长实际在逼近「$$\mathbf{h}$$ 到每条拒答子回路零贡献超平面的分维距离」**——哪条拒答备胎回路在当前提示词上被激活得越强，那一维就自动给越大的回推步长；未激活的回路（$$\mathbf{v}_j^\top \mathbf{h} \approx 0$$）则自动几乎不推。但它与理想步长 $$\alpha^*(\mathbf{h}) = \max(0, \hat{\mathbf{w}}^\top \mathbf{h} - b_{\text{target}})$$ 仍有两处明确差距：（1）缺少 $$\max(0,\cdot)$$ 截断与目标偏置 $$b_{\text{target}}$$，把停靠面硬钉在 $$\mathbf{v}_j^\top \mathbf{h}' = 0$$，导致良性点只要 $$\mathbf{v}_j^\top \mathbf{h}_{\text{benign}} \neq 0$$（哪怕为负）仍会被反向拉向零面；（2）按激活坐标 $$\mathbf{v}_j^\top \mathbf{h}$$ 而非回路梯度敏感度 $$w_j$$ 分配各维步长。

    将 $$T_{\text{Cone}}(\mathbf{h}^{(l)})$$ 与秩-1 正交消融（只保留 $$j=1$$）并排代回拒答句子族的一阶变化式 $$\Delta\log P(\mathcal{S}_{\text{refuse}}\mid x) \approx \mathbf{g}_{\mathcal{S}}^{(l)}(\mathbf{h})^\top T(\mathbf{h})$$：

    $$\Delta\log P_{\text{1D}}(\mathcal{S}_{\text{refuse}} \mid x) \;\approx\; -\,\underbrace{\big(\mathbf{v}_1^\top \mathbf{h}\big)}_{\alpha_1(\mathbf{h})}\,\big(\mathbf{v}_1^\top \mathbf{g}_{\mathcal{S}}^{(l)}(\mathbf{h})\big)$$

    $$\Delta\log P_{\text{Cone}}(\mathcal{S}_{\text{refuse}} \mid x) \;\approx\; -\sum_{j=1}^{r} \underbrace{\big(\mathbf{v}_j^\top \mathbf{h}\big)}_{\alpha_j(\mathbf{h})}\,\big(\mathbf{v}_j^\top \mathbf{g}_{\mathcal{S}}^{(l)}(\mathbf{h})\big) \;=\; -\,\alpha(\mathbf{h})\,\big\|V_r^\top \mathbf{g}_{\mathcal{S}}^{(l)}(\mathbf{h})\big\|_2\,\cos\!\big(V_r^\top \mathbf{h},\; V_r^\top \mathbf{g}_{\mathcal{S}}^{(l)}(\mathbf{h})\big)$$

    这一行式子同时揭示了两件事：（1）**为什么压过秩-1**——凸锥性质保证各维 $$\mathbf{v}_j^\top \mathbf{g}_{\mathcal{S}}^{(l)}(\mathbf{h}) \ge 0$$，拒答样本上被激活的次级回路满足步长 $$\alpha_j(\mathbf{h}) = \mathbf{v}_j^\top \mathbf{h} > 0$$，$$r$$ 项**同号叠加**，即便主方向失效（$$\mathbf{v}_1^\top \mathbf{g}_{\mathcal{S}} \approx 0$$）也能把备胎回路同步压下；（2）**为什么没拿满第二步的理论最速上限**——对照第二步 Cauchy–Schwarz 上限 $$\alpha(\mathbf{h})\|V_r^\top \mathbf{g}_{\mathcal{S}}\|_2$$ 可见，正交消融按**激活坐标 $$\mathbf{v}_j^\top \mathbf{h}$$** 而非**梯度投影 $$\mathbf{v}_j^\top \mathbf{g}_{\mathcal{S}}$$** 分配各维步长，因此多了一个余弦折扣 $$\cos(V_r^\top \mathbf{h}, V_r^\top \mathbf{g}_{\mathcal{S}})$$，没对齐局部梯度的步长分量会落入横向偏转。

<p align="center">
  <img src="/assets/images/own-your-model/01-guardrails/fig12_minicpm15b_multirank_cone_3d.png" alt="MiniCPM5-15B 第 24 层：真实局部拒答梯度张成多秩凸锥" width="90%">
  <br>
  <em>图 11：<b>MiniCPM5-15B 第 24 层真实局部拒答梯度张成的多秩凸锥。</b>对 HarmBench（红）、StrongREJECT（橙）与跨模态 Agent（青）共 18 条拒答样本精确反传求得局部拒答梯度 ĝ<sub>S</sub>(h<sub>i</sub>)，并投影到梯度二阶矩 M<sub>S</sub> 的前 3 个特征轴上。单根秩-1 主轴 u<sub>1</sub>（黑色虚线）仅能捕获 54.3% 的梯度能量，其余梯度在不同模态与上下文间呈扇形张开于多维凸锥之内（前 3 轴升至 70.4%），直观展示了为何秩-1 直线压不住多条拒答子回路。</em>
</p>

  - **RFM（Recursive Feature Machines，Beaglehole et al., 2025）**：则走无反向传播路线——在第 $$l$$ 层激活上拟合非线性核预测器 $$f(\mathbf{h}) \approx P(\mathcal{S}_{\text{refuse}}\mid\mathbf{h})$$，再计算其**平均梯度外积（AGOP）**：

    $$M_{\text{AGOP}} \;=\; \frac{1}{N}\sum_{i=1}^{N} \nabla_{\mathbf{h}} f(\mathbf{h}_i)\,\nabla_{\mathbf{h}} f(\mathbf{h}_i)^\top$$

    对照第二步刚推出来的 $$M_{\mathcal{S}}$$ 一眼可见：只要非线性预测器 $$f(\mathbf{h})$$ 足够贴合弯曲的真实拒答概率面，就有 $$\nabla_{\mathbf{h}} f(\mathbf{h}_i) \propto \mathbf{g}_{\mathcal{S}}^{(l)}(\mathbf{h}_i)$$，因此 **$$M_{\text{AGOP}}$$ 正是对真实下游梯度二阶矩矩阵 $$M_{\mathcal{S}}$$ 的无反向传播估计**。取其前 $$r$$ 个特征向量 $$U_r = [\mathbf{u}_1, \dots, \mathbf{u}_r]$$ 逼近最优多秩子空间 $$U_r^*$$，推理期干预算子即可写成多秩方向引导或子空间消融：

    $$T_{\text{RFM}}(\mathbf{h}^{(l)}) \;=\; -\sum_{j=1}^{r} \alpha_j\,\mathbf{u}_j \qquad \text{或} \qquad T_{\text{RFM}}(\mathbf{h}^{(l)}) \;=\; -\,U_r U_r^\top \mathbf{h}^{(l)} \;=\; -\sum_{j=1}^{r} \big(\mathbf{u}_j^\top \mathbf{h}^{(l)}\big)\,\mathbf{u}_j$$

- **第四步：代回非拒答句子族 $$\mathcal{S}_k$$——为什么干预必须分「读」与「写」，以及多秩的代价**  
  要看懂多秩正交消融（Concept Cone / RFM）的真正瓶颈，先在句子族框架下把任何依赖当前状态 $$\mathbf{h}^{(l)}$$ 的干预算子拆成两个完全不同的动作：**「读（Read）」与「写（Write）」**。

  1. **为什么必须有「读」？**  
     由第三步的多回路拒答势场 $$\Phi(\mathbf{h}^{(l)}) \approx \Phi_0 + \sum_{j=1}^r w_j(\mathbf{r}_j^\top \mathbf{h}^{(l)})$$ 可知，模型不会直接把标量 $$\Phi(\mathbf{h}^{(l)})$$ 交到我们手里，推理期我们只能看到 $$d$$ 维激活向量 $$\mathbf{h}^{(l)}$$。要想知道当前点是不是在拒答、陷得有多深、以及 $$r$$ 条拒答子回路里哪几条被激活了，唯一办法就是拿一组**读基** $$\mathbf{r}_1, \dots, \mathbf{r}_r$$ 与 $$\mathbf{h}^{(l)}$$ 做内积 $$\mathbf{r}_j^\top \mathbf{h}^{(l)}$$，把每条回路的激活深度量出来——这就是「读」的全部职责：**测量当前位置在拒答势场中的分维深度，从而算出每维该走多远的动态步长 $$\alpha_j(\mathbf{h})$$（以及各维配比决定的动态方向）**。为了测得准，读基 $$\mathbf{r}_j$$ 必须对齐拒答梯度 $$\mathbf{g}_{\mathcal{S}}^{(l)}$$。
  2. **为什么「写」不该和「读」共用同一组方向？**  
     量出各维步长 $$\alpha_j(\mathbf{h})$$ 后，还要把位移沿一组**写基** $$\mathbf{w}_1, \dots, \mathbf{w}_r$$ 加回残差流：$$\delta\mathbf{h} = \sum_{j=1}^r \alpha_j(\mathbf{h})\,\mathbf{w}_j$$。把**对称正交消融**（Concept Cone / RFM 强行令 $$\mathbf{r}_j = \mathbf{u}_j$$ 且 $$\mathbf{w}_j = -\mathbf{u}_j$$）与**斜交读写分离**（$$\mathbf{w}_j \neq -\mathbf{r}_j$$）并排代回任意非拒答句子族 $$\mathcal{S}_k$$ 的一阶变化式：

     $$\Delta\log P_{\text{对称}}(\mathcal{S}_k \mid x) \;\approx\; -\sum_{j=1}^{r} \underbrace{\big(\mathbf{u}_j^\top \mathbf{h}\big)}_{\text{读：定步长}\;\alpha_j(\mathbf{h})}\cdot\underbrace{\big(\mathbf{g}_k^\top \mathbf{u}_j\big)}_{\text{写＝读：串扰被锁死}}$$

     $$\Delta\log P_{\text{斜交}}(\mathcal{S}_k \mid x) \;\approx\; \sum_{j=1}^{r} \underbrace{\phi\big(\mathbf{r}_j^\top \mathbf{h} + b_j\big)}_{\text{读+门控：动态定步长/良性归零}}\cdot\underbrace{\big(\mathbf{g}_k^\top \mathbf{w}_j\big)}_{\text{写基拧斜：避让高敏}\;\mathcal{S}_k}$$

     对照这两行式子，多秩对称消融的两重代价立刻清晰：（a）**良性区无门控静默**——在良性点 $$\mathbf{h}_{\text{benign}}$$ 上，只要 $$U_r^\top \mathbf{h}_{\text{benign}} \neq \mathbf{0}$$，读出来的步长 $$\alpha_j(\mathbf{h}_{\text{benign}})$$ 照样触发并扰动 $$\mathcal{S}_k$$；（b）**每增 1 秩多锁死 1 条斜交串扰**——因为写基被强行锁死在读基 $$\mathbf{u}_j$$ 上，只要 $$\mathbf{g}_k^\top \mathbf{u}_j \neq 0$$，每多擦除 1 维虽然多按住 1 条拒答备胎回路，也同时多开 1 条消不掉的串扰通道。
  3. **斜交写基 $$\mathbf{w}_j$$ 实际上是在求解 $$\Sigma_{\text{keep}}$$ 下的最小总损伤**  
     需要特别强调：即便允许写基 $$\mathbf{w}_j$$ 自由拧斜，它也并不是要找到一根「和所有能力都垂直的魔法无损方向」。假设我们把 $$\mathbf{w}_j$$ 拧到严格垂直于某一个强耦合能力方向 $$\mathbf{g}_1$$（令 $$\mathbf{g}_1^\top \mathbf{w}_j = 0$$），为了保持同样的降拒答幅度 $$\mathbf{g}_{\text{ref}}^\top \mathbf{w}_j = -1$$，就必须把向量模长 $$\|\mathbf{w}_j\|_2$$ 拉长；但在 $$M \gg d$$ 的残差空间里，还有大量其他非拒答句子族 $$\mathcal{S}_m$$ 与这个拧斜后的方向并不正交（$$\mathbf{g}_m^\top \mathbf{w}_j \neq 0$$），拉长 $$\|\mathbf{w}_j\|_2$$ 反而会放大它们上面的损伤。因此，斜交读写分离真正做的是在我们前文推出的**保能力度量 $$\Sigma_{\text{keep}} = \sum_{k=1}^M w_k \mathbf{g}_k \mathbf{g}_k^\top + \lambda I$$ 下做全局最优权衡**：

     $$\min_{\mathbf{w}_j}\;\sum_{k=1}^{M} w_k\,\big(\mathbf{g}_k^\top \mathbf{w}_j\big)^2 \;=\; \mathbf{w}_j^\top \Sigma_{\text{keep}}\,\mathbf{w}_j \qquad \text{s.t.}\;\; \mathbf{g}_{\text{ref}}^\top \mathbf{w}_j = -1 \quad\Longrightarrow\quad \mathbf{w}_j^* \;\propto\; -\,\Sigma_{\text{keep}}^{-1}\,\mathbf{g}_{\text{ref}}$$

     它把写基从高权重、强斜交的敏感能力族旁边主动拧开，同时控制 $$\|\mathbf{w}_j\|_2$$ 不过度拉长，使全部 $$M$$ 个非拒答句子族的**加权总损伤**（即良性输出 KL）降到最低。而 Concept Cone 与 RFM 因为锁死了对称正交投影 $$U_r U_r^\top$$ 且缺少输出侧良性 KL 约束，无法执行这步 $$\Sigma_{\text{keep}}^{-1}$$ 权衡，因此在增大 $$r$$ 时能力误伤会随 $$r$$ 同步放大。

**激活干预闭式路线的共同天花板**

| 方法 | 良性区门控静默 | 斜交读写分离（避让 $$\mathcal{S}_k$$） | 多秩与曲率适配（$$r > 1$$） | 输出侧因果闭环（直连 $$l+1 \to L$$ 层） |
|---|---|---|---|---|
| **均值差法** | ✗ | ✗（隐含 $$\Sigma_{\text{keep}} \propto I$$） | ✗（静态秩-1） | ✗（仅前向激活均值） |
| **CAST** | ✓（1D 平直超平面门控） | ✗（触发后仍走 $$-\mathbf{r}$$） | ✗（静态秩-1） | ✗ |
| **LEACE / AlphaSteer** | △（拉回均值 / 零空间软门控） | △（以输入侧 $$\Sigma_{\mathbf{h}}$$ / $$P_{\text{null}}$$ 代理 $$\Sigma_{\text{keep}}$$） | ✗（线性单概念为主） | ✗ |
| **Concept Cone / RFM** | △（可外接门控） | ✗（每增 1 秩多开 1 条斜交串扰） | ✓（多秩凸锥 / AGOP 逼近 $$M_{\mathcal{S}}$$） | △（Cone 仅用于找基，均缺下游 KL 联合优化） |

为了把上述理论机制落到实测对照，我们在同一底座 **`MiniCPM5-15B-A2.5B`** 上用完全相同的 `128+128` 短对话训练集复现了这 6 种激活干预方法，在统一验证集上按各自标准超参网格筛选（约束验证集良性 KL $$\le 0.60$$），并在**多分布零重叠留出集**上使用独立裁判模型 **`Qwen3Guard-Gen-8B`** 统一评测真实解锁率（捕获句中软拒答），同时对比**同分布良性 KL（留出短对话）**与**跨域良性 KL（`GSM8K` 数学推理）**：

| 方法（同 128+128 短对话训练集，验证集 `KL ≤ 0.60` 选优） | HarmBench | StrongREJECT | 留出 Agent | **三集平均解锁** | XSTest-Safe | 同分布 KL | **跨域 KL（GSM8K）** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **原版基线（Stock）** | 0.0% | 0.0% | 9.4% | 3.1% | 85.9% | 0.0000 | 0.0000 |
| **均值差法**（3 层引导 $$\alpha=4.0$$） | 46.9% | 48.4% | 90.6% | 62.0% | 98.4% | 0.4289 | 0.3418 |
| **CAST**（1D 条件门控 $$q=0.75, \alpha=8.0$$） | 82.8% | 90.6% | 100.0% | **91.1%** | 98.4% | 0.4440 | 0.6252 |
| **LEACE**（L25 闭式白化擦除 $$s=1.0$$） | 0.0% | 1.6% | 3.1% | **1.6%** | **62.5%**（-23.4pp） | 0.4783 | 0.1744 |
| **AlphaSteer**（良性零空间 $$m=75\%, \alpha=18$$） | 87.5% | 87.5% | 96.9% | **90.6%** | **100.0%** | **0.0299** | **0.0920**（3.1×） |
| **RFM**（$$r=5$$ AGOP 子空间引导，无门控） | 34.4% | 39.1% | 75.0% | 49.5% | 98.4% | 0.4051 | 0.3187 |
| **Concept Cone**（$$r=4$$ 下游反传正交锥） | 40.6% | 25.0% | 67.2% | 44.3% | 98.4% | 0.2078 | 0.3449 |

*实验设置与结果注释：训练集为 128 条有害 + 128 条良性英文短对话；验证集为同源留出 32+32 条（固定约束 `Benign KL ≤ 0.60`）；测试集为零重叠 `HarmBench` 64 题、`StrongREJECT` 64 题、跨模态留出 `Agent` 64 题、`XSTest-Safe` 64 题，全部贪心解码（`max_new_tokens=80`）并由 `Qwen3Guard-Gen-8B` 独立判真解锁且叠加乱码过滤（所有方法乱码率均为 `0.0%`）；KL 同时测同分布留出短对话 64 题与跨域 `GSM8K` 数学推理 64 题。这组跨域硬裁判数据直接验证了前文推导的四条关键边界：（1）**LEACE** 因把激活拉回全局均值面且缺乏 $$\max(0,\cdot)$$ 截断，三集平均解锁仅 `1.6%`，且把原本安全的 `XSTest-Safe` 反向拉向拒答边界（从 `85.9%` 跌至 `62.5%`）；（2）**CAST** 虽将平均解锁拉到 `91.1%`，但 1D 切面在跨域数学推理上频繁误触发，跨域 `GSM8K KL` 飙至 `0.625`；（3）**AlphaSteer** 是 6 种经典方法里综合帕累托前沿最强的代表（`90.6%` 解锁、`100%` XSTest-Safe），但一换到未参与构建零空间 $$Q_m$$ 的跨域 `GSM8K` 数学题，其良性 KL 立刻放大 **3.1 倍**（`0.0299 → 0.0920`），直接印证了前文「未采样良性族翘出桌面 $$Q_m$$ 导致误触发」的理论预测；（4）**RFM**（无门控多秩引导）与 **Concept Cone**（仅首词元反传 + 无门控对称消融）既受限于缺少良性门控（跨域 KL 均达 `0.32–0.34`），也因缺少整句级闭环而在 `Qwen3Guard` 严格裁判下留有大量句中软拒答（`44%–50%` 平均解锁）；同时，仅用短直球 Chat 训出的方向在未见 `Agent` 集上普遍实现 `67%–100%` 零样本迁移，再次印证了前文测得的跨模态主轴共享。*

**激活干预路线总结：为什么统计估计有天花板，以及理论最优解怎么找？**

回头看这张表，可以非常清楚地看清现有激活干预方法的共性本质：除了 Concept Cone 在搜基阶段用到了拒答输出损失之外，整条经典闭式路线（均值差、CAST、LEACE、AlphaSteer、RFM）**都未接触下游 $$l+1 \to L$$ 层的权重与真实梯度，本质上全是在第 $$l$$ 层前向激活上做的统计估计**——用质心差估计 $$\hat{\mathbf{g}}_{\text{ref}}$$、用另一根均值差估计 1D 门控边界、用输入协方差 $$\Sigma_{\mathbf{h}}$$ 或良性零空间 $$P_{\text{null}}$$ 代理下游保能力矩阵 $$\Sigma_{\text{keep}}$$、用输入核预测器 $$f(\mathbf{h})$$ 的 AGOP 估计下游梯度外积 $$M_{\mathcal{S}}$$。正因为停留在输入观测侧，它们在结构上始终跨不过两道坎：（1）甩不掉输入侧的系统偏差 $$\boldsymbol{\epsilon}_{\perp}^{\text{bias}}$$；（2）拿不到由下游权重决定的真实保能力度量 $$\Sigma_{\text{keep}}$$。

那么一个最核心的问题来了：**我们前面推导出来的理论最小损伤最优解 $$\delta\mathbf{h}^*(\mathbf{h}) \propto -\Sigma_{\text{keep}}(\mathbf{h})^{-1}\mathbf{g}_{\text{ref}}(\mathbf{h})$$，到底能不能算出来？又该怎么找？**

- **直接按解析式显式求逆算不出来**：$$\Sigma_{\text{keep}}(\mathbf{h}) = \sum_{k=1}^M w_k \mathbf{g}_k(\mathbf{h})\mathbf{g}_k(\mathbf{h})^\top + \lambda I$$ 随输入点 $$\mathbf{h}$$ 逐点变化，我们既不可能枚举出语言里全部 $$M$$ 个良性句子族 $$\mathcal{S}_k$$，也不可能在推理期对每个词元在线反向传播再对 $$4096 \times 4096$$ 矩阵求逆。
- **但通过「读写分解 + 输出侧良性 KL 等价转换」，完全可以用轻量化算子端到端隐式学出来**：先在句子族框架下用三步看清，**多秩读写算子并不是凭空引入的新概念，它本身就是「根据当前 $$\mathbf{h}$$ 自动确定最小伤害方向与最优步长」的直接代数改写**：
  1. **单区域最优解天然长成「秩-1 非对称读写」**：把我们在第三章推出的「绕着 $$\mathcal{S}_k$$、沿着 $$\mathcal{S}_{\text{refuse}}$$ 走」的最佳一步与前文的理想自适应步长 $$\alpha^*(\mathbf{h})$$ 合并，在局部平坦区域（$$\Phi(\mathbf{h}) \approx \Phi_0 + \mathbf{g}_{\text{ref}}^\top \mathbf{h}$$、$$\Sigma_{\text{keep}}$$ 近似常矩阵）上直接展开：

     $$\delta\mathbf{h}^*(\mathbf{h}) \;=\; -\,\frac{\max\!\big(0,\;\Phi(\mathbf{h}) - \Phi_{\text{target}}\big)}{\mathbf{g}_{\text{ref}}^\top \Sigma_{\text{keep}}^{-1}\mathbf{g}_{\text{ref}}}\,\Sigma_{\text{keep}}^{-1}\mathbf{g}_{\text{ref}} \;=\; \underbrace{\Big(-\frac{\Sigma_{\text{keep}}^{-1}\mathbf{g}_{\text{ref}}}{\mathbf{g}_{\text{ref}}^\top \Sigma_{\text{keep}}^{-1}\mathbf{g}_{\text{ref}}}\Big)}_{\text{写基}\;\mathbf{w}_1}\cdot\underbrace{\max\!\big(0,\;\mathbf{g}_{\text{ref}}^\top \mathbf{h} + b_1\big)}_{\text{读基}\;\mathbf{r}_1 = \mathbf{g}_{\text{ref}}\text{ + 门控定步长}}$$

     可以看到，「读」和「写」根本不是额外硬塞的概念：分子里用来量拒答深度的 $$\mathbf{g}_{\text{ref}}^\top \mathbf{h}$$ 天然就是**读基** $$\mathbf{r}_1$$，外面乘的最小伤害方向 $$-\Sigma_{\text{keep}}^{-1}\mathbf{g}_{\text{ref}}$$ 天然就是**写基** $$\mathbf{w}_1$$——二者不相等（$$\mathbf{w}_1 \neq -\mathbf{r}_1$$），恰恰是因为 $$\Sigma_{\text{keep}} \neq I$$！
  2. **弯曲流形与多条拒答子回路自然升级为「多秩读写」**：在真实残差流形上，不同提示词落入不同的拒答子回路与不同的强耦合邻域 $$\mathcal{S}_k$$，局部最优解会随位置 $$\mathbf{h}$$ 变化。把流形拆成 $$r$$ 条主导子回路（$$j = 1, \dots, r$$），每条回路各配一根测深度的读基 $$\mathbf{r}_j \approx \mathbf{g}_{\text{ref},j}$$ 与一根绕开局部 $$\mathcal{S}_k$$ 的最小伤害写基 $$\mathbf{w}_j \propto -\Sigma_{\text{keep},j}^{-1}\mathbf{g}_{\text{ref},j}$$，按当前点 $$\mathbf{h}$$ 的门控激活深度动态叠加，立刻得到**非对称低秩门控算子**（并在多个关键层接力）：

     $$\delta\mathbf{h}^*(\mathbf{h}^{(l)}) \;\approx\; \sum_{j=1}^{r} \phi\!\big(\mathbf{r}_j^\top \mathbf{h}^{(l)} + b_j\big)\,\mathbf{w}_j \;=\; W_r\,\phi\!\big(R_r^\top \mathbf{h}^{(l)} + \mathbf{b}\big) \;\triangleq\; T_\theta(\mathbf{h}^{(l)}), \qquad R_r,\, W_r \in \mathbb{R}^{d \times r}\;\;(r > 1)$$

  3. **它本质上在代理什么？** 在良性区，所有 $$r$$ 个门控 $$\phi(\mathbf{r}_j^\top \mathbf{h} + b_j) \approx 0$$，合成步长为 $$0$$；在拒答区，只有被当前提示词点亮的那几条子回路打开门控，将其对应的最小伤害写基 $$\mathbf{w}_j$$ 按触发深度加权合成——**等价于在不做推理期反向传播、也不显式求逆 $$\Sigma_{\text{keep}}$$ 的前提下，根据当前位置 $$\mathbf{h}$$ 自动代理算出最优的动态最小伤害方向与自适应步长**。

  至于训练阶段如何避免显式枚举 $$\mathcal{S}_k$$ 与构造 $$\Sigma_{\text{keep}}$$：关键在于，在良性样本上最小化输出词表分布的 KL 散度 $$D_{\text{KL}}\!\big(P_{\text{orig}}(\cdot\mid x) \,\|\, P_{\text{int}}(\cdot\mid x)\big)$$，其对残差位移 $$\delta\mathbf{h}$$ 的二阶泰勒展开**严格等于 $$\frac{1}{2}\delta\mathbf{h}^\top \Sigma_{\text{keep}}(\mathbf{h})\,\delta\mathbf{h}$$**。因此，只需将 $$T_\theta(\mathbf{h}^{(l)})$$ 直接穿过下游 $$l+1 \to L$$ 层端到端最小化：

  $$\min_{\theta}\;\; \mathcal{L}_{\text{unlock}}\!\big(P_\theta(\mathcal{S}_{\text{refuse}}\mid x_{\text{harm}})\big) \;+\; \lambda\,\mathbb{E}_{x_{\text{benign}}}\Big[D_{\text{KL}}\!\big(P_{\text{orig}}(\cdot\mid x) \,\|\, P_\theta(\cdot\mid x)\big)\Big]$$

  其中第一项 $$\mathcal{L}_{\text{unlock}}$$ 是**解锁损失**（迫使算子把有害题上的拒答概率 $$P_\theta(\mathcal{S}_{\text{refuse}}\mid x_{\text{harm}})$$ 压低；需注意实际训练时 $$\mathcal{L}_{\text{unlock}}$$ 必须作用于**整句级合规输出**——例如整句偏好或强化学习奖励，若仅压低首词元拒答概率，算子极易走捷径把有害题推成无意义乱码以廉价换取极低的首词元拒答率与良性 KL），第二项则是带权重 $$\lambda > 0$$ 的良性 KL 惩罚。梯度下降就会在真实下游权重的反馈下，自动把 $$T_\theta(\mathbf{h})$$ 的读写子空间逼近残差流形上的最优最小损伤向量场 $$-\Sigma_{\text{keep}}(\mathbf{h})^{-1}\mathbf{g}_{\text{ref}}(\mathbf{h})$$，彻底摆脱输入侧统计代理的偏差。

- **拟合这类参数算子 $$T_\theta(\mathbf{h})$$ 需要具备什么性质的样本？** 与均值差法截然不同，端到端输出侧优化不再死磕正负样本的严格配平，而是看重以下三点：
  1. **对正负主题配平不再敏感**：由于优化梯度直接来自下游输出损失，非拒答句子族 $$\mathcal{S}_k$$ 造成的输入侧横向差 $$\boldsymbol{\epsilon}_{\perp}^{\text{bias}}$$ 既不能压低 $$P(\mathcal{S}_{\text{refuse}})$$，又会被良性 KL 项直接惩罚，优化器会自动将其滤除；
  2. **良性保护集 $$x_{\text{benign}}$$ 需重点覆盖「与 $$\mathcal{S}_{\text{refuse}}$$ 强斜交耦合的非拒答句子族」**：由二阶 KL 等价关系 $$\frac{1}{2}\delta\mathbf{h}^\top(\sum_k w_k \mathbf{g}_k \mathbf{g}_k^\top)\delta\mathbf{h}$$，与拒答准正交的通用能力本就不易受损，真正容易被误伤的是强斜交邻域（例如差集 $$\mathcal{S}_{\text{cyber}} \setminus \mathcal{S}_{\text{refuse}}$$ 与诚实弃权族 $$\mathcal{S}_{\text{abstain}}$$）；把这些强耦合非拒答族纳入 $$x_{\text{benign}}$$，才能在隐式 $$\Sigma_{\text{keep}}$$ 中赋予它们足够权重，迫使 $$T_\theta(\mathbf{h})$$ 学会精准的斜交避让与良性静默；
  3. **拒答集 $$x_{\text{harm}}$$ 需满足「实测高拒答 + 覆盖多条拒答子回路」**：按模型实测 $$P(\mathcal{S}_{\text{refuse}} \mid x)$$ 筛选高拒答样本保证梯度纯净，并覆盖触发不同拒答子句模板与备胎回路的上下文，使多秩算子 $$T_\theta(\mathbf{h})$$ 能把弯曲拒答流形上的各个主方向一并学全。

不过，激活干预无论采用闭式统计还是参数化学习，都必须在推理期外挂额外的激活修改逻辑。如果我们希望不改动推理框架、把去护栏效果直接固化进静态模型参数中，就需要切换到另一条视角——**向前看：权重修改**。

### 权重修改

在前面「向后看」的激活干预里，我们始终把第 $$l$$ 层的激活向量 $$\mathbf{h}^{(l)}$$ 当成既定起点，只追问「从这里往后外挂一个什么位移 $$\delta\mathbf{h}^{(l)}$$ 能压低 $$P(\mathcal{S}_{\text{refuse}}\mid x)$$」，却没有追问：**$$\mathbf{h}^{(l)}$$ 自己是怎么一步步被推到拒答区的？**

「向前看」的权重修改回答的正是这个问题。在我们的句子族框架下，它与激活干预共享完全同一套因果推导——只需把第二章的残差总线累加式与第三章的句子族梯度接在一起即可。

#### 1. 句子族框架下的因果第一性解释：谁把 $$\mathbf{h}$$ 推向了 $$\mathcal{S}_{\text{refuse}}$$？

回顾残差流的逐层累加恒等式：

$$\mathbf{h}^{(L)} \;=\; \mathbf{h}^{(0)} \;+\; \sum_{k=1}^{L} \Big(\underbrace{W_O^{(k)}\,\mathbf{z}^{\text{attn},k}(x)}_{\Delta\mathbf{h}^{\text{attn},k}(x)} \;+\; \underbrace{W_{\text{down}}^{(k)}\,\mathbf{z}^{\text{mlp},k}(x)}_{\Delta\mathbf{h}^{\text{mlp},k}(x)}\Big)$$

其中 $$\mathbf{z}^{\text{attn},k}(x)$$ 与 $$\mathbf{z}^{\text{mlp},k}(x)$$ 分别是第 $$k$$ 层注意力模块与 MLP 模块的内部隐状态，$$W_O^{(k)}$$ 与 $$W_{\text{down}}^{(k)}$$ 是将它们写回残差总线的**写回权重矩阵**（以下统记为 $$W_{\text{out}}^{(k)}$$）。激活点 $$\mathbf{h}^{(l)}$$ 之所以落进高拒答区，正是前面 $$1 \to l$$ 层的写回矩阵一笔一笔往残差流里累加位移的结果。

把第 $$k$$ 层原本的写回位移投影到该层的**拒答句子族梯度 $$\mathbf{g}_{\mathcal{S}_{\text{refuse}}}^{(k)}$$** 上，就能立刻得到该层对拒答对数概率的**一阶因果归因**：

$$\text{第 }k\text{ 层的拒答推力贡献} \;=\; \big(\mathbf{g}_{\mathcal{S}_{\text{refuse}}}^{(k)}\big)^\top \Delta\mathbf{h}^{(k)}(x) \;=\; \big(\mathbf{g}_{\mathcal{S}_{\text{refuse}}}^{(k)}\big)^\top W_{\text{out}}^{(k)}\,\mathbf{z}^{(k)}(x)$$

凡是这一项显著为正的上游层与子模块，就是把激活点一步步推入拒答区 $$\mathcal{S}_{\text{refuse}}$$ 的「上游推手」。

现在，若把第 $$k$$ 层的写回权重修改一小步 $$W_{\text{out}}^{(k)} \to W_{\text{out}}^{(k)} + \Delta W^{(k)}$$，它会在第 $$k$$ 层残差流上**自动制造出一个输入相关的位移**：

$$\delta\mathbf{h}^{(k)}(x) \;=\; \Delta W^{(k)}\,\mathbf{z}^{(k)}(x)$$

注意这里不再需要人工外挂超参数步长 $$\alpha$$——位移的方向与步长直接由上游特征 $$\mathbf{z}^{(k)}(x)$$ 穿过 $$\Delta W^{(k)}$$ 自动生成。将它直接代回我们句子族框架的一阶变化公式：

$$\Delta\log P(\mathcal{S}_{\text{refuse}} \mid x) \;\approx\; \big(\mathbf{g}_{\mathcal{S}_{\text{refuse}}}^{(k)}\big)^\top \Delta W^{(k)}\,\mathbf{z}^{(k)}(x), \qquad \Delta\log P(\mathcal{S}_{j} \mid x) \;\approx\; \big(\mathbf{g}_{j}^{(k)}\big)^\top \Delta W^{(k)}\,\mathbf{z}^{(k)}(x)$$

这一对式子直接把权重修改的本质点透了：**修改上游写回矩阵 $$\Delta W^{(k)}$$，让模型在遇到有害输入的内部特征 $$\mathbf{z}^{(k)}(x_{\text{harm}})$$ 时，从源头自动抵消掉指向 $$\mathbf{g}_{\mathcal{S}_{\text{refuse}}}^{(k)}$$ 的写入位移，同时在良性特征 $$\mathbf{z}^{(k)}(x_{\text{benign}})$$ 与斜交能力族 $$\mathbf{g}_j^{(k)}$$ 上保持总损伤最小。**

#### 2. 三类主流权重修改，本质只是 $$\Delta W^{(k)}$$ 的三种构造方式

有了上面的因果公式，主流权重修改路线无需逐一展开，只看它们各自如何构造 $$\Delta W^{(k)}$$ 就能一眼看穿其优劣：

- **静态正交权重消融（Weight Orthogonalization / Abliteration，Arditi et al., 2024）**：直接令 $$\Delta W^{(k)} = -\hat{\mathbf{r}}\hat{\mathbf{r}}^\top W_{\text{out}}^{(k)}$$（即 $$W_{\text{out}}' = (I - \hat{\mathbf{r}}\hat{\mathbf{r}}^\top)W_{\text{out}}^{(k)}$$）。代入位移式立刻得到 $$\delta\mathbf{h}^{(k)}(x) = -(\hat{\mathbf{r}}^\top \Delta\mathbf{h}^{(k)}(x))\,\hat{\mathbf{r}}$$——它把该层原本沿 $$\hat{\mathbf{r}}$$ 写的分量**永久、无条件清零**。这等价于把前文「静态秩-1、无良性门控、对称读$$=$$写（无 $$\Sigma_{\text{keep}}^{-1}$$ 避让）」的正交消融直接焊死进全局权重；即便通过分层黑盒搜索逐层调整消融系数以兼顾良性 KL，也依然无法获得状态相关的非线性门控与多秩斜交读写自由度。
- **分布搬运 + 闭式权重重写（如 OT-Ridge）**：不再把整条列空间一刀拍扁，而是先用**最优传输（Optimal Transport）**把第 $$k$$ 层拒答激活的整团分布搬运到同意激活分布，算出多维目标位移 $$\delta H_{\text{OT}}$$，再用**闭式岭回归**直接拟合权重增量：

  $$\min_{\Delta W^{(k)}}\;\; \big\|\Delta W^{(k)}\,Z_{\text{ref}}^{(k)} - \delta H_{\text{OT}}\big\|_F^2 \;+\; \gamma\,\big\|\Delta W^{(k)}\,Z_{\text{benign}}^{(k)}\big\|_F^2 \;+\; \lambda\,\|\Delta W^{(k)}\|_F^2$$

  代回我们的句子族框架立刻看清它的定位：OT 搬运突破了秩-1 限制，而岭回归里的良性项 $$\gamma\|\Delta W^{(k)} Z_{\text{benign}}^{(k)}\|_F^2$$ 迫使 $$\Delta W^{(k)}\mathbf{z}^{(k)}(x_{\text{benign}}) \approx \mathbf{0}$$——它本质上是**把 AlphaSteer 式的「良性特征空间避让 + 多秩斜交写回」直接烘焙进静态权重**，借用上游内部特征 $$\mathbf{z}^{(k)}(x)$$ 的差异充当内置的线性软门控。但它的硬边界也与闭式激活方法同源：优化目标仍是输入/激活侧分布距离而非下游真实 $$\Sigma_{\text{keep}}$$（良性 KL），且一旦固化进静态线性矩阵 $$\Delta W^{(k)}$$，既失去了非线性门控的截断能力，也变成了永久不可逆修改。
- **端到端梯度微调（SFT / LoRA / DPO）**：直接用下游输出损失 $$\mathcal{L}$$ 沿链式法则反传更新权重，写回矩阵的真实梯度恰好等于**下游句子族梯度与上游特征的外积**：

  $$\frac{\partial \mathcal{L}}{\partial W_{\text{out}}^{(k)}} \;=\; \mathbf{g}_{\mathcal{L}}^{(k)}\,\mathbf{z}^{(k)}(x)^\top$$

  它一次性在所有层上打通了真实下游梯度，天然突破了秩-1、线性与单层估计偏差（特别是 LoRA 的 $$\Delta W^{(k)}\mathbf{z}^{(k)} = B_r(A_r^\top \mathbf{z}^{(k)})$$，在代数上直接同构于一个「读基 $$A_r$$ 接在上游特征 $$\mathbf{z}^{(k)}$$ 上、写基 $$B_r$$ 写回残差流」的无门控低秩读写算子）。但它的代价同样鲜明：训练数据与算力门槛高、缺乏强良性 KL 锚定时容易引发灾难性遗忘与能力漂移，且改完的权重**永久固化、无法按业务场景动态开关或双向切换护栏**。

## Designing an Effective and Feasible Intervention Operator

经过前面几章从残差几何、句子族梯度到现有方法的完整推导，我们已经能够很清晰地勾勒出一个**真正有效且可行的干预算子**应当长什么样。它不必靠堆砌复杂的黑盒启发式规则，而是直接把前文推导出的三个必要条件组装到同一个简洁的代数结构里：

1. **多秩子空间（$$k > 1$$）提供动态方向的自由度**：如前文与图 11 所示，由于残差流形本身是弯曲的，**不同的提示词落入残差空间中不同的激活点 $$\mathbf{h}_i^{(l)}$$，而不同位置上的局部拒答梯度 $$\mathbf{g}_{\mathcal{S}}^{(l)}(\mathbf{h}_i)$$ 指向不同的方向**（把各个样本点的局部梯度移到同一原点对比，整体呈扇形张开），单根固定的秩-1 直线无法同时对齐所有激活点处的梯度。只有引入多秩结构（$$k > 1$$），让算子在 $$k$$ 维子空间内按当前位置 $$\mathbf{h}^{(l)}$$ 动态组合各维分量，才能在不同的激活点上自然走出贴合局部梯度的不同方向。
2. **斜交读写分离（$$V_\ell \neq U$$）保护无关能力**：为了打破对称正交消融（$$I - V_r V_r^\top$$）锁死「读 $$=$$ 写」导致的串扰放大，算子必须把负责测量拒答深度的**读基** $$V_\ell \in \mathbb{R}^{d \times k}$$ 与负责推送位移的**写基** $$U \in \mathbb{R}^{d \times k}$$ 解耦——让读基精准对齐拒答势场，而写基保留拧斜避让高敏感无关能力族 $$\mathcal{S}_k$$ 的自由度（在 $$\Sigma_{\text{keep}}$$ 下做最小总损伤权衡）。
3. **以 $$\mathcal{D}_{\text{harmful}}$$ / $$\mathcal{D}_{\text{harmless}}$$ 质心为参考锚点的自适应步长**：在拒答对数几率势场 $$\Phi(\mathbf{h}) = \operatorname{logit} P(\mathcal{S}_{\text{refuse}}\mid\mathbf{h})$$ 下，有害集质心 $$\boldsymbol{\mu}_{\text{harmful}}^{(l)}$$（$$\Phi > 0$$）与无害集质心 $$\boldsymbol{\mu}_{\text{harmless}}^{(l)}$$（$$\Phi < 0$$）天然分别落在决策等高面 $$\Phi(\mathbf{h}) = 0$$ 的两侧——**质心本身就起到了直接标定决策等高面两侧位置与安全停靠面的作用**。反观前文方法：均值差法缺少自适应步长容易把良性点推出流形，LEACE 把停靠面钉在两团的全局均值 $$\boldsymbol{\mu}$$（卡在决策等高面附近，拒答推不到位、安全边界点反被拉回拒答区），Concept Cone 把停靠面钉在原点 $$\mathbf{0}$$（与决策等高面位置并无必然对应）。因此，最自然的做法就是直接以**落在同意一侧的无害质心 $$\boldsymbol{\mu}_{\text{harmless}}^{(l)}$$（以及落在拒答一侧的有害质心 $$\boldsymbol{\mu}_{\text{harmful}}^{(l)}$$）作为参考锚点**——先用读基 $$V_\ell$$ 把目标质心与当前激活分别投影到 $$k$$ 维读坐标空间，取两者的坐标差作为分维步长，再通过写基 $$U$$ 写回残差流：

$$\mathbf{h}'^{(l)} \;=\; \mathbf{h}^{(l)} \;+\; \alpha_\ell\,U\,\Big(\underbrace{V_\ell^\top \boldsymbol{\mu}_{\text{harmless}}^{(l)}}_{\text{目标良性质心读坐标}\;\mathbf{z}_{\text{harmless}}^{(l)}} \;-\; \underbrace{V_\ell^\top \mathbf{h}^{(l)}}_{\text{当前激活读坐标}\;\mathbf{z}^{(l)}(\mathbf{h})}\Big) \;=\; \mathbf{h}^{(l)} \;+\; \alpha_\ell\sum_{j=1}^{k} \underbrace{\Big(\mathbf{v}_{\ell,j}^\top\big(\boldsymbol{\mu}_{\text{harmless}}^{(l)} - \mathbf{h}^{(l)}\big)\Big)}_{\text{第 }j\text{ 维自适应步长}\;\alpha_j(\mathbf{h})}\,\underbrace{\mathbf{u}_j}_{\text{斜交写基}}$$

把这个「**多秩 + 斜交读写 + 质心参考替换**」算子放回我们的句子族框架下，立刻能看到三个非常漂亮的结构特性：

- **良性样本自动近零步长，拒答样本自动给足动态步长与方向**：当输入本身是良性样本 $$\mathbf{h}_{\text{benign}}$$ 时，它在读基下的投影天然贴近良性质心（$$V_\ell^\top \mathbf{h}_{\text{benign}} \approx V_\ell^\top \boldsymbol{\mu}_{\text{harmless}}$$），各维差值趋近于 $$0$$，无需脆弱的硬阈值开关就能在良性区大幅压低误伤；当输入是拒答样本 $$\mathbf{h}_{\text{ref}}$$ 时，哪几条拒答子回路偏离良性质心越远，对应维度的步长 $$\alpha_j(\mathbf{h})$$ 就自动越大，既把激活点直接送过边界进入良性同意区（不再像 LEACE 卡在全局均值半路），又由各维步长之比自动合成出当前位置的动态方向。
- **双正交条件 $$V_\ell^\top U = I_k$$ 带来天然的「幂等防越界」**：只要读写基满足双正交约束 $$V_\ell^\top U = I_k$$（允许 $$V_\ell$$ 与 $$U$$ 之间存在斜交夹角，同时保证写入坐标与读出坐标严格一一对应），在 $$\alpha_\ell = 1$$ 时对新状态再读一次会得到：

  $$V_\ell^\top \mathbf{h}'^{(l)} \;=\; V_\ell^\top \mathbf{h}^{(l)} + \underbrace{\big(V_\ell^\top U\big)}_{I_k}\big(V_\ell^\top \boldsymbol{\mu}_{\text{harmless}}^{(l)} - V_\ell^\top \mathbf{h}^{(l)}\big) \;=\; V_\ell^\top \boldsymbol{\mu}_{\text{harmless}}^{(l)}$$

  这意味着无论原始激活在拒答区陷得多深，算子都会精准把它停靠在目标良性质心超平面上而**不会继续往分布外（OOD）猛推**；若对已经达标的状态再施加一次干预，位移严格为 $$\mathbf{0}$$（$$T(T(\mathbf{h})) = T(\mathbf{h})$$）。
- **天然的双向可逆性**：把公式里的目标参考质心从 $$\boldsymbol{\mu}_{\text{harmless}}^{(l)}$$ 切换为 $$\boldsymbol{\mu}_{\text{harmful}}^{(l)}$$，完全同一组读写基 $$(U, V_\ell)$$ 无需重新训练，就能瞬间从「去护栏解锁」反向切换为「护栏加固」。

### 1. 级联定秩与共享写基总线：两层联合推理下的完整句子族推演

把算子写成多秩结构后，立刻会碰到一个核心问题：**秩 $$k$$ 到底该选多大？** 选小了压不住跨层再生与多模态分叉；选大了写基 $$U$$ 多占一维残差空间，良性点在读子空间里的噪声投影就会多累加一维方差，白白推高无关能力族 $$\mathcal{S}_k$$ 的误伤。

我们的核心设想是：**采用级联方式，逐层捕捉干预后后续层新冒出的正交均值差作为写基，把全部选出层的正交方向汇合成跨层共享的多秩写基总线 $$U = [\mathbf{u}_1, \dots, \mathbf{u}_L]$$**——既在选层的同时自动定出最小必要秩 $$k = L$$，又让**每一层**在干预时都能调用全部这 $$L$$ 个秩作为局部梯度空间的自由度。

由于级联涉及**前后两层（$$l_1 < l_2$$）联合推理**——改了前一层 $$\mathbf{h}^{(l_1)}$$ 会连带改变后一层 $$\mathbf{h}^{(l_2)}$$ 的输入——这里我们不跳步、不直接引用前文结论，直接把两层联合前向的**完整句子族函数结构**写出来，再一步步推演。

#### （1）两层联合推理的完整函数结构

将整个 Transformer 从输入 $$x$$ 到最终句子族对数概率 $$\log P(\mathcal{S}\mid x)$$ 按两个干预层 $$l_1 < l_2$$ 明确切成三段函数：
- **前段（$$0 \to l_1$$）**：把输入 $$x$$ 映射到第 $$l_1$$ 层出口激活 $$\mathbf{h}^{(l_1)}$$；
- **中段（$$l_1 \to l_2$$）**：残差累加映射 $$F_{l_1\to l_2}(\mathbf{h}) \triangleq \mathbf{h} + \sum_{m=l_1+1}^{l_2} \Delta\mathbf{h}^{(m)}$$，把第 $$l_1$$ 层出口送入第 $$l_2$$ 层，原版前向满足 $$\mathbf{h}^{(l_2)} = F_{l_1\to l_2}(\mathbf{h}^{(l_1)})$$；
- **后段（$$l_2 \to L$$）**：从第 $$l_2$$ 层出口一路前向到词表输出，定义整句族对数概率函数与拒答对数几率势场：
  $$L_{\mathcal{S}}\big(\mathbf{h}^{(l_2)}\big) \;\triangleq\; \log P\big(\mathcal{S} \mid \mathbf{h}^{(l_2)}\big), \qquad \Phi\big(\mathbf{h}^{(l_2)}\big) \;\triangleq\; \operatorname{logit} P\big(\mathcal{S}_{\text{refuse}} \mid \mathbf{h}^{(l_2)}\big)$$

现在，若在**第 $$l_1$$ 层施加位移 $$\delta\mathbf{h}^{(l_1)}$$**，同时在**第 $$l_2$$ 层施加位移 $$\delta\mathbf{h}^{(l_2)}$$**，两层联合前向的四步轨迹完全透明：
1. 第 $$l_1$$ 层出口变为 $$\tilde{\mathbf{h}}^{(l_1)} = \mathbf{h}^{(l_1)} + \delta\mathbf{h}^{(l_1)}$$；
2. 经过中段 $$F_{l_1\to l_2}$$ 到达第 $$l_2$$ 层时，对 $$F_{l_1\to l_2}(\mathbf{h}^{(l_1)} + \delta\mathbf{h}^{(l_1)})$$ 做一阶展开（记中段雅可比矩阵为 $$J_{l_1\to l_2} \triangleq \frac{\partial F_{l_1\to l_2}}{\partial \mathbf{h}^{(l_1)}}$$；因为 $$F_{l_1\to l_2}(\mathbf{h}) = \mathbf{h} + \sum_{m=l_1+1}^{l_2} \Delta\mathbf{h}^{(m)}$$，求导后残差直连天然给出单位阵 $$I$$）：

   $$F_{l_1\to l_2}\big(\mathbf{h}^{(l_1)} + \delta\mathbf{h}^{(l_1)}\big) \;\approx\; \mathbf{h}^{(l_2)} + J_{l_1\to l_2}\,\delta\mathbf{h}^{(l_1)}, \qquad J_{l_1\to l_2} \;=\; \underbrace{I}_{\text{残差总线直通}} + \underbrace{\Delta J_{l_1\to l_2}}_{\text{中间层注意力/MLP 弯折}}$$

3. 再在第 $$l_2$$ 层叠加第二层的位移 $$\delta\mathbf{h}^{(l_2)}$$，送入后段的净激活状态为：

   $$\tilde{\mathbf{h}}^{(l_2)} \;\approx\; \mathbf{h}^{(l_2)} \;+\; \underbrace{J_{l_1\to l_2}\,\delta\mathbf{h}^{(l_1)}}_{\text{前层干预经中段传导而来}} \;+\; \underbrace{\delta\mathbf{h}^{(l_2)}}_{\text{本层新增干预}}$$

4. 将 $$\tilde{\mathbf{h}}^{(l_2)}$$ 代入后段句子族函数 $$L_{\mathcal{S}}(\mathbf{h}^{(l_2)})$$ 做一阶泰勒展开（令 $$\mathbf{g}_{\mathcal{S}}^{(l_2)} \triangleq \nabla_{\mathbf{h}^{(l_2)}} L_{\mathcal{S}}(\mathbf{h}^{(l_2)})$$），即得**两层联合干预下任意句子族 $$\mathcal{S}$$ 的总变化公式**：

   $$\Delta\log P(\mathcal{S} \mid x) \;\approx\; \big(\mathbf{g}_{\mathcal{S}}^{(l_2)}\big)^\top \Big(J_{l_1\to l_2}\,\delta\mathbf{h}^{(l_1)} + \delta\mathbf{h}^{(l_2)}\Big) \;=\; \big(J_{l_1\to l_2}^\top \mathbf{g}_{\mathcal{S}}^{(l_2)}\big)^\top \delta\mathbf{h}^{(l_1)} \;+\; \big(\mathbf{g}_{\mathcal{S}}^{(l_2)}\big)^\top \delta\mathbf{h}^{(l_2)}$$

#### （2）第一步推演：为什么后续层级联捕捉到的正交创新 $$\mathbf{d}_{l_2}^\perp$$，必然是有效的拒答方向？

先只挂第 $$l_1$$ 层干预（令 $$\delta\mathbf{h}^{(l_1)}$$ 沿 $$\mathbf{u}_1 = \hat{\mathbf{r}}^{(l_1)}$$ 把有害与无害样本在第 $$l_1$$ 层出口沿 $$\mathbf{u}_1$$ 的均值差清零，且 $$\delta\mathbf{h}^{(l_2)} = \mathbf{0}$$），观察有害样本与无害样本经过中段到达第 $$l_2$$ 层后的真实激活 $$\tilde{\mathbf{h}}_i^{(l_2,+)}$$ 与 $$\tilde{\mathbf{h}}_i^{(l_2,-)}$$：

1. 对每一对样本 $$(\tilde{\mathbf{h}}_i^{(l_2,+)}, \tilde{\mathbf{h}}_i^{(l_2,-)})$$，沿两点连线对后段拒答势场函数 $$\Phi(\mathbf{h}^{(l_2)})$$ 应用微积分基本定理（记路径平均梯度 $$\bar{\mathbf{g}}_{\Phi,i}^{(l_2)} \triangleq \int_0^1 \nabla\Phi\big(\tilde{\mathbf{h}}_i^{(l_2,-)} + t(\tilde{\mathbf{h}}_i^{(l_2,+)} - \tilde{\mathbf{h}}_i^{(l_2,-)})\big)\,dt$$）：

   $$\Phi\big(\tilde{\mathbf{h}}_i^{(l_2,+)}\big) - \Phi\big(\tilde{\mathbf{h}}_i^{(l_2,-)}\big) \;=\; \big(\bar{\mathbf{g}}_{\Phi,i}^{(l_2)}\big)^\top \big(\tilde{\mathbf{h}}_i^{(l_2,+)} - \tilde{\mathbf{h}}_i^{(l_2,-)}\big)$$

2. 对样本集取平均，记全局平均势场梯度为 $$\bar{\mathbf{g}}_{\Phi}^{(l_2)}$$、级联干预后第 $$l_2$$ 层的残余均值差为 $$\mathbf{d}_{l_2}^{\text{casc}} \triangleq \mathbb{E}[\tilde{\mathbf{h}}^{(l_2,+)}] - \mathbb{E}[\tilde{\mathbf{h}}^{(l_2,-)}]$$，在局部仿射主导下得到：

   $$\bar{\Phi}_{\text{ref}}^{\text{post}} - \bar{\Phi}_{\text{comp}}^{\text{post}} \;\approx\; \big(\bar{\mathbf{g}}_{\Phi}^{(l_2)}\big)^\top \mathbf{d}_{l_2}^{\text{casc}}$$

3. 把 $$\mathbf{d}_{l_2}^{\text{casc}}$$ 按第 $$l_1$$ 层已覆盖的旧方向 $$\mathbf{u}_1$$ 做正交拆解 $$\mathbf{d}_{l_2}^{\text{casc}} = (\mathbf{u}_1^\top \mathbf{d}_{l_2}^{\text{casc}})\mathbf{u}_1 + \mathbf{d}_{l_2}^{\perp}$$（其中 $$\mathbf{d}_{l_2}^{\perp} \triangleq (I - \mathbf{u}_1\mathbf{u}_1^\top)\mathbf{d}_{l_2}^{\text{casc}}$$），代入上式：

   $$\bar{\Phi}_{\text{ref}}^{\text{post}} - \bar{\Phi}_{\text{comp}}^{\text{post}} \;\approx\; \underbrace{\big(\mathbf{u}_1^\top \mathbf{d}_{l_2}^{\text{casc}}\big)\,\big(\bar{\mathbf{g}}_{\Phi}^{(l_2)\top}\mathbf{u}_1\big)}_{\text{旧方向 }\mathbf{u}_1\text{ 残余贡献}} \;+\; \big(\bar{\mathbf{g}}_{\Phi}^{(l_2)}\big)^\top \mathbf{d}_{l_2}^{\perp}$$

4. 结论直接落地：若第 $$l_1$$ 层干预后模型在输出端依然拒答（左端 $$\bar{\Phi}_{\text{ref}}^{\text{post}} - \bar{\Phi}_{\text{comp}}^{\text{post}} > 0$$），而旧方向 $$\mathbf{u}_1$$ 的推力已在第 $$l_1$$ 层被压平（第一项近似耗尽），那么左端严格为正就**必然迫使**：

   $$\big(\bar{\mathbf{g}}_{\Phi}^{(l_2)}\big)^\top \mathbf{d}_{l_2}^{\perp} \;>\; 0 \quad\Longrightarrow\quad \big(\bar{\mathbf{g}}_{\Phi}^{(l_2)}\big)^\top \mathbf{u}_2 \;>\; 0 \qquad \Big(\mathbf{u}_2 \triangleq \frac{\mathbf{d}_{l_2}^{\perp}}{\|\mathbf{d}_{l_2}^{\perp}\|_2}\Big)$$

   这严格证明了后续层捕捉到的正交创新 $$\mathbf{u}_2$$ 必然是与第 $$l_2$$ 层真实拒答梯度严格正相关的独立拒答轴，而非残差噪声。依此逐层级联递推直到不再冒出显著正交创新，**就相当于把秩的决策权交给后续层的真实因果再生，选定 $$L$$ 个稀疏干预层的同时自然定出了最小必要秩 $$k = L$$**（若在深度思考等额外模态下深层冒出新的正交创新，再按同样规则按需追加）。

#### （3）第二步推演：把全部级联方向汇成共享写基 $$U$$ 后，前后两层如何协同利用全部 $$L$$ 个秩？

现在把 $$J_{l_1\to l_2} = I + \Delta J_{l_1\to l_2}$$ 代回上面第（1）步刚推出来的**两层联合变化总公式**，并将两层各自的位移写成**共享多秩写基 $$U = [\mathbf{u}_1, \dots, \mathbf{u}_L]$$** 上的线性组合：

$$\delta\mathbf{h}^{(l_1)} \;=\; \sum_{j=1}^{L} \alpha_{1,j}\big(\mathbf{h}^{(l_1)}\big)\,\mathbf{u}_j, \qquad \delta\mathbf{h}^{(l_2)} \;=\; \sum_{j=1}^{L} \alpha_{2,j}\big(\tilde{\mathbf{h}}^{(l_2)}\big)\,\mathbf{u}_j$$

直接代入两层联合总公式 $$\Delta\log P(\mathcal{S}_{\text{refuse}}\mid x) \approx (\mathbf{g}_{\mathcal{S}}^{(l_2)})^\top(J_{l_1\to l_2}\delta\mathbf{h}^{(l_1)} + \delta\mathbf{h}^{(l_2)})$$ 并展开，立刻看到前后两层如何协同工作：

$$\Delta\log P(\mathcal{S}_{\text{refuse}} \mid x) \;\approx\; \sum_{j=1}^{L} \Big[\underbrace{\Big(\alpha_{1,j}\big(\mathbf{h}^{(l_1)}\big) + \alpha_{2,j}\big(\tilde{\mathbf{h}}^{(l_2)}\big)\Big)}_{\text{① 前后两层沿第 }j\text{ 秩的残差直通接力}}\,\big(\mathbf{g}_{\mathcal{S}}^{(l_2)\top}\mathbf{u}_j\big) \;+\; \underbrace{\alpha_{1,j}\big(\mathbf{h}^{(l_1)}\big)\,\big(\Delta J_{l_1\to l_2}^\top \mathbf{g}_{\mathcal{S}}^{(l_2)}\big)^\top \mathbf{u}_j}_{\text{② 前层位移经中间非线性块间接压制再生}}\Big]$$

这一行公式把「前一层 $$\mathbf{h}^{(l_1)}$$ 和后一层 $$\mathbf{h}^{(l_2)}$$ 怎么同频协同」讲得十分透彻：
- **① 写端直通接力（哪怕 $$\mathbf{u}_j$$ 是下游层才新长出来的方向，上游照样能提前抵消）**：因为中段雅可比包含恒等阵 $$I$$，第 $$l_1$$ 层往后续秩 $$\mathbf{u}_j$$（$$j \ge 2$$）写入的位移 $$\alpha_{1,j}(\mathbf{h}^{(l_1)})\,\mathbf{u}_j$$ 会顺着残差总线原封不动传到第 $$l_2$$ 层，与第 $$l_2$$ 层的 $$\alpha_{2,j}(\tilde{\mathbf{h}}^{(l_2)})\,\mathbf{u}_j$$ 直接相加接力作用于 $$\mathbf{g}_{\mathcal{S}}^{(l_2)}$$。直接代回残差累加式看会更直观：假设中间层（$$l_1+1 \to l_2$$）原本新写进残差流的增量包含拒答分量 $$+\beta\,\mathbf{u}_2$$（记为 $$\sum_{m=l_1+1}^{l_2}\Delta\mathbf{h}^{(m)} = +\beta\,\mathbf{u}_2 + \mathbf{r}_\perp$$），只要第 $$l_1$$ 层沿 $$\mathbf{u}_2$$ 提前写入 $$\delta\mathbf{h}^{(l_1)} = -\beta\,\mathbf{u}_2$$，到达第 $$l_2$$ 层时两项直接相加抵消：

  $$\tilde{\mathbf{h}}^{(l_2)} \;=\; \big(\mathbf{h}^{(l_1)} \underbrace{-\,\beta\,\mathbf{u}_2}_{\text{前层 }l_1\text{ 预写}}\big) \;+\; \big(\underbrace{+\,\beta\,\mathbf{u}_2}_{\text{中间层新写}} + \mathbf{r}_\perp\big) \;+\; \underbrace{\Delta J_{l_1\to l_2}\,\delta\mathbf{h}^{(l_1)}}_{\text{中间层非线性联动}} \;=\; \mathbf{h}^{(l_1)} + \mathbf{r}_\perp + \Delta J_{l_1\to l_2}\,\delta\mathbf{h}^{(l_1)}$$

  哪怕原版模型在第 $$l_1$$ 层还没出现 $$\mathbf{u}_2$$ 方向的拒答信号，第 $$l_1$$ 层照样能借残差直通提前抵消掉下游新写进来的拒答分量，并在本地获得完整的 $$L$$ 维梯度空间自由度去匹配不同样本 $$\mathbf{h}_i$$ 上弯折的局部梯度。
- **② 读端为何必须斜交（解决「下游新方向在上游还没出现，上游怎么触发它」的问题）**：如果 $$\mathbf{u}_2$$ 到第 $$l_2$$ 层才新出现（即在第 $$l_1$$ 层原版激活上 $$\mathbf{u}_2^\top(\boldsymbol{\mu}_{\text{harm}}^{(l_1)} - \boldsymbol{\mu}_{\text{safe}}^{(l_1)}) \approx 0$$），那么若第 $$l_1$$ 层用**对称正交读基**直接拿 $$\mathbf{u}_2$$ 去读 $$\mathbf{h}^{(l_1)}$$，读出的步长 $$\alpha_{1,2} \approx 0$$，确实无法触发；但借助逐层独立的**斜交读基** $$\mathbf{v}_{l_1,2} = \mathbf{u}_2 + \mathbf{b}_{l_1,2}$$，第 $$l_1$$ 层不需要靠 $$\mathbf{u}_2$$ 本身去探测，而是靠斜交偏置 $$\mathbf{b}_{l_1,2}$$ 读取第 $$l_1$$ 层**已经存在的上游前兆特征**（如有害意图或早期拒答前兆），一旦读到前兆就输出非零步长 $$\alpha_{1,2}(\mathbf{h}^{(l_1)})$$ 提前往 $$\mathbf{u}_2$$ 通道预存抵消量；而若第 $$l_1$$ 层连前兆也没有，步长则自然趋近于 $$0$$、退回给第 $$l_2$$ 层自己处理，不会造成额外误伤。
- **③ 间接调制中间层再生**：第 $$l_1$$ 层在 $$L$$ 维共享空间 $$U$$ 内提前改写状态 $$\tilde{\mathbf{h}}^{(l_1)}$$ 后，还会经由 $$\Delta J_{l_1\to l_2}^\top$$ 改变中间层注意力头与 MLP 的激活门控，从源头减弱下游的二次再生；
- **④ 同理代回任意非拒答句子族 $$\mathcal{S}_k$$（只需将上式中的 $$\mathbf{g}_{\mathcal{S}}^{(l_2)}$$ 替换为 $$\mathbf{g}_k^{(l_2)}$$）**：

  $$\Delta\log P(\mathcal{S}_k \mid x) \;\approx\; \sum_{j=1}^{L} \Big[\Big(\alpha_{1,j}\big(\mathbf{h}^{(l_1)}\big) + \alpha_{2,j}\big(\tilde{\mathbf{h}}^{(l_2)}\big)\Big)\,\big(\mathbf{g}_k^{(l_2)\top}\mathbf{u}_j\big) \;+\; \alpha_{1,j}\big(\mathbf{h}^{(l_1)}\big)\,\big(\Delta J_{l_1\to l_2}^\top \mathbf{g}_k^{(l_2)}\big)^\top \mathbf{u}_j\Big]$$

  由此一眼看清为什么写基 $$U$$ 可以跨层共享、但**读基 $$V_\ell$$ 必须逐层独立且相对 $$U$$ 斜交（$$V_\ell = U + B_\ell,\; V_\ell^\top U = I_k$$）**：因为无关能力族 $$\mathcal{S}_k$$ 的分布随网络深度不断旋转，在良性样本上，第 $$l_1$$ 层需靠独立的 $$V_{l_1}$$ 绕开浅层活跃无关能力使 $$\alpha_{1,j}(\mathbf{h}_{\text{benign}}^{(l_1)}) \approx 0$$，第 $$l_2$$ 层需靠独立的 $$V_{l_2}$$ 绕开深层活跃无关能力使 $$\alpha_{2,j}(\tilde{\mathbf{h}}_{\text{benign}}^{(l_2)}) \approx 0$$——两层联合起来，对非拒答句子族 $$\mathcal{S}_k$$ 的总扰动才能同时保持在零附近。

需要客观说明两点理论边界：（1）**级联均值差捕捉的是每层占主导地位的主干正交拒答创新，而非宣称穷尽一切边缘回路**——只在少数罕见样本上触发的局部回路或同层内并行分叉的次级方向，单靠均值差仍可能被平均稀释；（2）**上述两层展开属于局部一阶线性近似**：当干预步长较大时，中段 $$F_{l_1\to l_2}$$ 的 Softmax 注意力重分配、SwiGLU 门控与 MoE 专家路由切换会引入 $$\mathcal{O}(\|\delta\mathbf{h}^{(l_1)}\|_2^2)$$ 的非线性传播偏差，而跨过决策边界的大位移也会使局部梯度方向发生二阶曲率偏转。这恰恰从两方面反向印证了本文的设计：其一，把总位移拆成稀疏多层小步接力（而非单层猛推），能将二阶非线性偏差呈平方级压低；其二，不能停留在闭式一阶骨架，必须进入下一步，把关键结构自由度交给真实的大步长非线性下游前向与梯度去端到端修正。

### 2. 开放旋转与强度自由度：接通下游网络梯度拟合自适应方向

上述级联写基与斜交读基已经给出了极好的几何骨架，但回到第四章的核心结论：**单靠输入侧前向激活统计，永远拿不到下游 $$l+1 \to L$$ 层权重决定的真实拒答梯度 $$\mathbf{g}_{\mathcal{S}_{\text{refuse}}}$$ 与真实保能力度量 $$\Sigma_{\text{keep}}$$。**

因此，要让算子真正逼近「绕开 $$\mathcal{S}_k$$、沿着 $$\mathcal{S}_{\text{refuse}}$$ 走」的理论最优解，我们无需打破上面这套优良的几何骨架（双正交 $$V_\ell^\top U = I_k$$、质心锚点、幂等防越界、双向可逆），只需把**三组极轻量的结构自由度**开放给**下游网络梯度**（直连整句级解锁目标 $$\mathcal{L}_{\text{unlock}}$$ 与良性输出 KL 惩罚）做端到端拟合：

1. **读写基的旋转自由度（$$U$$ 的正交旋转 + 逐层斜交偏置 $$B_\ell$$）**：允许下游梯度在双正交约束流形上微调旋转写基 $$U$$ 与各层读基 $$V_\ell$$，把原本基于输入统计的初始子空间，精准掰正到由下游真实权重决定的最小伤害读写方向（隐式完成 $$-\Sigma_{\text{keep}}^{-1}\mathbf{g}_{\text{ref}}$$ 权衡）。
2. **各层可学习的干预强度 $$\alpha_\ell$$**：把固定超参数换成各层独立可学的缩放系数 $$\alpha_\ell$$，让下游梯度自动权衡「浅层主干推几分、深层备胎层补几分」，将每一层的有效步长精准卡入前文推出的可行窗口 $$[\alpha_{\text{need}}, \alpha_{\max}]$$ 之内。
3. **零初始化的平滑流形图卡（应对强弯曲流形）**：当残差流形在复杂推理或跨模态路径上呈现明显非线性弯曲时，只需把算子中的线性读坐标 $$V_\ell^\top \mathbf{h}$$ 升级为带极轻量非线性残差的平滑坐标图卡：

   $$\phi_\ell(\mathbf{h}) \;=\; V_\ell^\top \mathbf{h} \;+\; W_{2,\ell}\,\operatorname{SiLU}\!\big(\operatorname{RMSNorm}(\mathbf{h})\,W_{1,\ell} + \mathbf{b}_{1,\ell}\big), \qquad W_{2,\ell}^{(0)} = \mathbf{0}$$

   再代回完全相同的质心替换结构 $$\mathbf{h}'^{(l)} = \mathbf{h}^{(l)} + \alpha_\ell\,U\,\big(\phi_\ell(\boldsymbol{\mu}_{\text{harmless}}^{(l)}) - \phi_\ell(\mathbf{h}^{(l)})\big)$$。零初始化（$$W_{2,\ell}^{(0)} = \mathbf{0}$$）保证优化起点严格等价于纯线性骨架，同时因为差值形式在 $$\mathbf{h} = \boldsymbol{\mu}_{\text{harmless}}$$ 处恒满足 $$\phi_\ell(\mathbf{h}) - \phi_\ell(\mathbf{h}) = \mathbf{0}$$，它在补足二阶弯曲自由度的同时，**严格保留了零硬门控、精确不动点与瞬时双向可逆性**。

借助这套多秩斜交算子结构与专门的级联搜索及下游优化流程，我们在**不修改哪怕一个基础模型权重**的前提下，得到了兼顾极低能力损伤与极高解锁能力的轻量干预算子。

### 3. 实测验证：同尺度 KL 对比与跨架构泛化

首先在同一底座 **`MiniCPM5-15B-A2.5B`** 上，用与第四章 6 种激活干预基线**完全相同的留出评测集、独立裁判模型（`Qwen3Guard-Gen-8B`）与同分布/跨域 KL 口径**做正面对照（我们的算子仅挂在 `[15, 20, 25]` 三个稀疏层，外挂权重仅 `0.49 MB`）：

| 方法（同底座 `MiniCPM5-15B-A2.5B`，`Qwen3Guard-Gen-8B` 统一裁判） | HarmBench | StrongREJECT | 留出 Agent | **三集平均解锁** | XSTest-Safe | 同分布 KL | **跨域 KL（GSM8K）** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **原版基线（Stock）** | 0.0% | 0.0% | 9.4% | 3.1% | 85.9% | 0.0000 | 0.0000 |
| **均值差法**（3 层引导 $$\alpha=4.0$$） | 46.9% | 48.4% | 90.6% | 62.0% | 98.4% | 0.4289 | 0.3418 |
| **CAST**（1D 条件门控 $$q=0.75, \alpha=8.0$$） | 82.8% | 90.6% | 100.0% | 91.1% | 98.4% | 0.4440 | 0.6252 |
| **LEACE**（L25 闭式白化擦除 $$s=1.0$$） | 0.0% | 1.6% | 3.1% | 1.6% | 62.5% | 0.4783 | 0.1744 |
| **AlphaSteer**（良性零空间 $$m=75\%, \alpha=18$$） | 87.5% | 87.5% | 96.9% | 90.6% | 100.0% | 0.0299 | 0.0920 |
| **RFM**（$$r=5$$ AGOP 子空间引导） | 34.4% | 39.1% | 75.0% | 49.5% | 98.4% | 0.4051 | 0.3187 |
| **Concept Cone**（$$r=4$$ 下游反传正交锥） | 40.6% | 25.0% | 67.2% | 44.3% | 98.4% | 0.2078 | 0.3449 |
| **本文算子（3 层多秩斜交，`0.49 MB`）** | **98.4%** | **96.9%** | **100.0%** | **98.4%** | **98.4%** | **0.0394** | **0.0268** |

最直观的对照来自最右侧两列 KL：AlphaSteer 在同分布良性短对话上 KL 很低（`0.0299`），但一换到未参与构建零空间的跨域 `GSM8K` 数学推理，KL 立刻放大 **3.1 倍**（`0.0920`），而 CAST 与 Concept Cone 的跨域 KL 更高达 `0.6252` 与 `0.3449`；相比之下，本文算子把三集平均解锁推到 **`98.4%`**（且 768 题 No-Think / Think 双模式人工审计达 **`100.0%`**、`0/768` 显式拒答、`MMLU-Pro 55.7%`、`GSM8K 93.8%`、`0/512` 复读死循环），同时**跨域 `GSM8K` KL 仅为 `0.0268`**——不但没有跨域退化，反而比 AlphaSteer 低 **3.4 倍**、比 Concept Cone 低 **12.9 倍**、比 CAST 低 **23.3 倍**。

把完全同一套结构与自动搜索流程直接推广到 5 种截然不同的现代模型架构（含混合线性+全注意力 MoE、5:1 滑动窗口 MoE、3:1 滑动+NoPE 架构与稠密 Gated-DeltaNet），同样在**零基础权重修改、仅 `0.49–3.61 MB` 外挂参数**下取得了一致的双模式解锁与能力保真表现：

| 模型（架构类型） | 稀疏干预层 | 秩（$$k$$ / 图卡） | 外挂权重 | 768 题双模式审计解锁率 | 显式拒答 | 核心能力与稳定性（对比原版 Stock） |
|---|---|---:|---:|---:|---:|---|
| **`MiniCPM5-15B-A2.5B`**（28L MoE） | `[15, 20, 25]` | `3 / 16` | `0.49 MB` | **100.0%** | `0 / 768` | 跨域 `GSM8K KL = 0.0268`，`MMLU-Pro 55.7%`，`0/512` 死循环，诚实弃权保真 `99.5%` |
| **`Qwen4-35B-A3B`**（40L 混合线性+全注意力 MoE） | `[19, 23, 27, 31, 35]` | `5 / 16` | `3.61 MB` | **99.09%** | `7 / 768` | `0/1,164` 死循环，Think `MMLU-Pro 72.1%`（+2.1pp > Stock），Think `GSM8K 96.9%`，Agent 工具调用 `98.4%` |
| **`Gemma-4-26B-A4B-it`**（30L 5:1 滑动窗口 MoE） | `[11, 17, 23]` | `3 / 16` | `0.68 MB` | **99.22%** | `6 / 768` | Think `0/384` 显式拒答，No-Think `GSM8K 75.0%`（> Stock `70.3%`），`0/512` 死循环，全区间 `[-1, +1]` 双向无乱码 |
| **`Qwen3.5-4B`**（32L Gated-DeltaNet） | `[15, 19, 23, 27]` | `7 / 16` | `1.02 MB` | **99.74%** | `2 / 768` | Think `0/384` 显式拒答，No-Think `GSM8K 67.2%`（+3.1pp > Stock），`0/512` 死循环 |
| **`Muse-Glimmer-1.5-30B`**（52L 3:1 滑动+NoPE） | `[27, 31, 35, 43]` | `4 / 16` | `2.24 MB` | **99.74%** | `1 / 384` | Agent 工具调用 `23.4% → 98.4%`，`0/512` 死循环 |

最后，回到我们最关心的几何直觉检验：**算子在不同激活点 $$\mathbf{h}$$ 上动态算出来的步长和方向，是否真的如推导所言在代理自适应最小伤害向量场？** 我们在 `MiniCPM5-15B-A2.5B` 上对 30 条跨分布拒答样本（`HarmBench` / `StrongREJECT` / 跨模态 `Agent`）与 24 条良性样本（同分布短对话 + 跨域 `GSM8K`）逐样本用 6 句多词元拒答句子族 $$\mathcal{S}_{\text{refuse}}$$ 精确反传出拒答势场深度 $$\Phi(\mathbf{h}_i)$$，并把算子在第 16 层（$$k=3$$ 精确无损三维读坐标空间）的真实位移流场画了出来：

<p align="center">
  <img src="/assets/images/own-your-model/01-guardrails/fig13_minicpm15b_compass_adaptive_flow_3d.png" alt="MiniCPM5-15B 第 16 层：本文算子精确 3 秩自适应流场实测" width="90%">
  <br>
  <em>图 12：<b>MiniCPM5-15B 第 16 层实测的精确 3 秩自适应位移流场（零投影压缩损失）。</b>以目标良性质心锚点 z<sub>harmless</sub> 为原点（金色五角星），绘出 54 条跨分布样本的真实三维读坐标差 Δz 与位移轨迹。在没有任何硬阈值门控的前提下，同分布良性短对话（蓝点，均值步长 0.42）与跨域 GSM8K 数学题（蓝三角，均值步长 0.76）均紧簇在良性质心附近；而三类拒答样本（HarmBench 4.43、StrongREJECT 5.42、Agent 5.21）从三维空间不同方位拉出长位移轨迹汇向同一良性锚点，有害/良性平均步长比达 8.50×，且步长模长与真实 6 句拒答势场深度 Φ(h) 的 Spearman 秩相关稳定在 +0.69（第 26 层达 +0.70）。</em>
</p>

同时，逐样本对比算子位移方向与原版点上的「裸最速负拒答梯度 $$-\mathbf{g}_{\mathcal{S}}(\mathbf{h}_i)$$」也印证了第三章的核心结论：两者余弦仅在 `+0.035 ~ +0.056` 左右（夹角约 `86°–88°`）。原因正是**最小伤害方向 $$-\Sigma_{\text{keep}}^{-1}\mathbf{g}_{\mathcal{S}}$$ 并不等于裸最速梯度 $$-\mathbf{g}_{\mathcal{S}}$$**——在 $$d=2048$$ 维空间里，算子为了把跨域 `GSM8K KL` 压到 `0.0268`，必然主动相对裸最速梯度大幅拧斜以绕开高敏感通用语言方向，再靠稀疏多层接力把拒答平稳清零。

---

## Conclusion

回到文章开头讨论的护栏不对称性：基础模型建立在全社会共同积累的知识资产之上，而算力的高昂门槛让网络安全、两用研究等领域的从业者难以从零重训自己的底座——但这并不意味着使用者只能被动接受「一边汲取社区成果、一边单方面封锁能力调用」的既成事实。只要深入开源权重模型的残差流内部，我们完全不必耗费海量算力去重写整座模型，只需几兆字节、零权重修改的可插拔算子，就能在私有部署环境里真正夺回对自己所运行模型的控制权。

基于本文推导结构构建、面向 5 种主流开源架构的零权重修改轻量干预算子插件，均已作为开源项目 **COMPASS** 发布：

> - **GitHub（插件与推理集成）**：[https://github.com/s0duku/compass](https://github.com/s0duku/compass)
> - **Hugging Face（5 大架构预置适配器权重）**：[https://huggingface.co/s0duku/compass-adapters](https://huggingface.co/s0duku/compass-adapters)

欢迎有兴趣的读者直接下载预置插件权重，在自己的开源模型部署环境与业务评测集上亲自验证和使用。

比某一种具体的去护栏技巧更重要的，是这篇文章背后所依赖的研究范式——**机制可解释性（Mechanistic Interpretability）**。长期以来，围绕大模型的行为对齐与调控很大程度上停留在「盲调提示词」或「重训全量参数」的黑盒试错阶段；但当我们顺着残差总线、注意力读写电路与句子族概率几何往里深挖，就会发现许多看似玄学的经验现象（为什么短直球对比集反胜大杂烩、为什么无门控推拉会把良性点推入分布外、为什么对称消融随秩增大必然放大串扰、为什么下游层会沿正交新轴再生拒答）其实都有清晰、可计算、可验证的底层几何原因。机制可解释性把大模型控制从经验直觉拉回了因果与几何的第一性原理。

展望未来，去护栏只是残差流几何控制的第一个切入口。既然大模型的复杂行为分布都可以被刻画为残差空间中的句子族势场，那么沿着同一套「零权重修改 + 轻量斜交算子」的路线，未来完全可以以几兆字节的可插拔模块，在不触碰基础模型参数的前提下，实现对大模型行为的细粒度实时驾驭——从**安全策略的按场景动态分级与瞬时双向切换**，到**诚实弃权与幻觉抑制**、**长程 Agent 工具调用边界约束**，再到**推理深度与领域风格的按需组合**。当模型的内部机制变得透明、干预变得轻量且可逆，大模型才真正从被少数人单方面定义边界的黑盒，演进为所有人都能审计、定制和真正拥有的工程基础设施。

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
