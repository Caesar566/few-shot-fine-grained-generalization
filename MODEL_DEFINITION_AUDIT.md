# 科研模型定义真实性与参数公平性独立审计报告 (MODEL_DEFINITION_AUDIT)

**审计日期**: 2026-11-09\
**代码基准指纹 (SHA256)**: `b6bf3be18b502e27cd9a8e9d7c4b1528f8bd90e35d9ad8b74b72e3d4be5ff048`\
**审计数据来源**:
1. 物理检查点：`outputs/cub_dn4_unified_v2/runs/*/best.pt`（全量 48 个检查点，经 `torch.load` 与 SHA256 逐一检验）
2. 运行元数据：`outputs/cub_dn4_unified_v2/runs/*/metrics.json`
3. 配置文件：`configs/dn4_unified_training_v2.json`
4. 核心源代码：`src/pattern_recognition_coursework/models/few_shot.py`、`src/pattern_recognition_coursework/models/metrics/local.py`、`scripts/run_dn4_unified_training_v2.py`
5. 历史版本对照：`outputs/cub_dn4_improvement_v2/`（24 个早期消融检查点）

---

## 目录
1. [模型架构与真实可训练参数量审计](#一模型架构与真实可训练参数量审计)
2. [重点模型真实实现与历史描述勘误](#二重点模型真实实现与历史描述勘误)
   - [2.1 M1: 全局余弦原型网络](#21-m1-全局余弦原型网络)
   - [2.2 M2a: 原始 DN4 局部基线 (真实 k 取值与加权)](#22-m2a-原始-dn4-局部基线-真实-k-取值与加权)
   - [2.3 M2b: 查询范数加权模型](#23-m2b-查询范数加权模型)
   - [2.4 M2c: 支持集中心化模型](#24-m2c-支持集中心化模型)
   - [2.5 M2d: 局部改进模型 (D2 真实数学定义与两种历史版本辨析)](#25-m2d-局部改进模型-d2-真实数学定义与两种历史版本辨析)
   - [2.6 M3a & M3b: 双分支固定权重融合模型](#26-m3a--m3b-双分支固定权重融合模型)
   - [2.7 M3c: 融合模型 (固定权重 vs 可学习门控真相澄清)](#27-m3c-融合模型-固定权重-vs-可学习门控真相澄清)
3. [八个模型训练公平性全景核查](#三八个模型训练公平性全景核查)
4. [核心审计问题定论回答](#四核心审计问题定论回答)

---

## 一、模型架构与真实可训练参数量审计

通过对 48 个统一训练检查点 `best.pt` 的 `state_dict` 和 `training_config` 进行物理张量级核验：

### 1. 骨干网络 (Backbone)
- 结构：标准 ResNet-18（ImageNet-1K 官方预训练，`resnet18-f37072fd.pth`）。
- 参数状态：**完全冻结 (`requires_grad=False`)**。
- 权重参数量：**11,176,512**。
- BatchNorm 运行时缓冲区（`running_mean`, `running_var`, `num_batches_tracked`）：**9,620 个元素**。

### 2. 适配器 (Adapter)
- 结构：接在 ResNet-18 特征输出后的单层全连接矩阵（无偏置），即 `nn.Linear(512, 512, bias=False)`。
- 初始化：单位矩阵 `nn.init.eye_(self.adapter.weight)`。
- 参数量：$512 \times 512 =$ **262,144**。
- 训练状态：**全模型中唯一参与反向传播优化的参数 (`adapter.weight`)**。

### 3. 温度缩放 (Temperature)
- 设定：$\tau = 0.1$。
- 属性：`learnable_temperature: false`，注册为固定 Buffer（1 个标量），不参与反向传播。

### 4. 门控网络 (Gating Network)
- 存在性核验：**检查点内不存在任何额外门控网络参数（MLP 参数量严格为 0）**。

### 5. 八个模型参数量统计表

| 模型代号 | 模型标识符 (`model_id`) | 总参数量 (不含缓冲区) | 冻结参数量 (Backbone) | 可训练参数量 (`trainable_params`) | 训练参数名称 | 门控参数量 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **M1** | `M1_global_cosine_protonet` | 11,438,656 | 11,176,512 | **262,144** | `adapter.weight` | 0 |
| **M2a** | `M2a_dn4_local_baseline` | 11,438,656 | 11,176,512 | **262,144** | `adapter.weight` | 0 |
| **M2b** | `M2b_dn4_local_norm_weighted` | 11,438,656 | 11,176,512 | **262,144** | `adapter.weight` | 0 |
| **M2c** | `M2c_dn4_local_support_centered` | 11,438,656 | 11,176,512 | **262,144** | `adapter.weight` | 0 |
| **M2d** | `M2d_dn4_local_support_norm_gate` | 11,438,656 | 11,176,512 | **262,144** | `adapter.weight` | 0 |
| **M3a** | `M3a_fusion_baseline_dn4` | 11,438,656 | 11,176,512 | **262,144** | `adapter.weight` | 0 |
| **M3b** | `M3b_fusion_norm_weighted` | 11,438,656 | 11,176,512 | **262,144** | `adapter.weight` | 0 |
| **M3c** | `M3c_fusion_support_norm_gate` | 11,438,656 | 11,176,512 | **262,144** | `adapter.weight` | 0 |

> **审计核实**：所有八个模型在统一训练实验中，**真实可训练参数量严格一致，均为 262,144（仅包含 Adapter 权重矩阵）**。

---

## 二、重点模型真实实现与历史描述勘误

### 2.1 M1: 全局余弦原型网络
- **代码实现**：[`src/pattern_recognition_coursework/models/few_shot.py`](src/pattern_recognition_coursework/models/few_shot.py)
- **数学定义**：
  设图像经过骨干与 Adapter 后的特征为 $f \in \mathbb{R}^{512}$。
  1. 对特征做 $\ell_2$ 单位归一化：$\hat{f} = \frac{f}{\|f\|_2}$；
  2. 支持集类别 $c$ 的原型向量为支持集特征均值的归一化：
     $$p_c = \frac{1}{K}\sum_{i=1}^K \hat{f}_{c,i}, \quad \hat{p}_c = \frac{p_c}{\|p_c\|_2}$$
  3. 查询样本 $q$ 对类别 $c$ 的分类得分：
     $$S_{\text{M1}}(q, c) = \frac{\hat{q}^\top \hat{p}_c}{\tau} \quad (\tau = 0.1)$$

---

### 2.2 M2a: 原始 DN4 局部基线 (真实 k 取值与加权)
- **勘误重点**：既往部分报告草稿称 M2a 采用 $k=1$。
- **源码与 Checkpoint 真实配置**：
  - `model_config`: `{"method": "dn4", "metric": "euclidean", "local_k": 3, "local_mode": "baseline", "local_weight": 0.5}`。
  - **真实近邻数**: $k = 3$（而非 $k=1$）。
  - **真实网格权重**: **严格均匀加权** $w_u = \frac{1}{HW} = \frac{1}{49}$。
- **数学定义**：
  查询图像局部特征集合 $\{q_u\}_{u=1}^{49}$，支持集候选类别 $c$ 的全部局部特征池 $\mathcal{S}_c = \{s_{c, v}\}_{v=1}^{49 \times K}$。
  每个局部向量均进行独立 $\ell_2$ 归一化：$\hat{q}_u = \frac{q_u}{\|q_u\|_2}, \hat{s}_{c,v} = \frac{s_{c,v}}{\|s_{c,v}\|_2}$。
  $$S_{\text{M2a}}(Q, c) = \frac{1}{\tau} \sum_{u=1}^{49} \frac{1}{49} \left[ \frac{1}{3} \sum_{j=1}^3 \operatorname{Top-j}_{v} \left( \hat{q}_u^\top \hat{s}_{c,v} \right) \right] \quad (\tau = 0.1)$$
  *(注：阶段二消融实验中曾探索过 $k \in \{1, 3, 5, 10\}$，实证表明 $k=3$ 优于 $k=1$，故统一训练阶段将 $k=3$ 的均匀加权作为 M2a 的标准基线。)*

---

### 2.3 M2b: 查询范数加权模型 (`query_norm_weighted`)
- **源码位置**：[`local.py`](src/pattern_recognition_coursework/models/metrics/local.py)
- **数学定义**：
  保留 Top-3 近邻匹配，但查询网格权重由该网格未归一化特征的 $\ell_2$ 范数占比决定：
  $$w_u = \frac{\|q_u\|_2}{\sum_{i=1}^{49} \|q_i\|_2}, \quad S_{\text{M2b}}(Q, c) = \frac{1}{\tau} \sum_{u=1}^{49} w_u \left[ \frac{1}{3} \sum_{j=1}^3 \operatorname{Top-j}_{v} \left( \hat{q}_u^\top \hat{s}_{c,v} \right) \right]$$

---

### 2.4 M2c: 支持集中心化模型 (`support_centered`)
- **源码位置**：[`local.py`](src/pattern_recognition_coursework/models/metrics/local.py)
- **数学定义**：
  在 $\ell_2$ 归一化前，从支持集与查询集所有描述子中减去当前 Episode 支持集的全局均值向量：
  $$\mu_S = \frac{1}{N \cdot K \cdot 49} \sum_{c, v} s_{c, v}, \quad \tilde{s}_{c,v} = s_{c,v} - \mu_S, \quad \tilde{q}_u = q_u - \mu_S$$
  随后对 $\tilde{s}$ 和 $\tilde{q}$ 做单位归一化并执行 Top-3 均匀匹配。

---

### 2.5 M2d: 局部改进模型 (D2 真实数学定义与两种历史版本辨析)

针对此前文档中出现的两种截然不同的定义：
- **定义 A**：支持集局部特征范数中位数门控 (`support_norm_gate`)。
- **定义 B**：查询图像局部特征范数与图内均值比较，阈值 $\tau_{\text{bg}} = 0.85$。

#### 1. 真实运行代码与 Checkpoint 审计核验
通过核验 `src/pattern_recognition_coursework/models/metrics/local.py`（行 69–75）以及统一训练的 6 个 M2d 检查点：
```python
elif local_mode == "support_norm_gate":
    # Threshold derived strictly from support set feature norm statistics (median).
    thresh = s_norms.detach().median()
    excess = (q_norms - thresh).clamp_min(0.0)
    denom = excess.sum(dim=-1, keepdim=True)
    fallback = q_norms / q_norms.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    w_q = torch.where(denom > 1e-6, excess / denom.clamp_min(1e-12), fallback)
```
**审计定论**：
- **所有统一训练的 M2d 检查点（`best.pt`）严格且唯一对应【定义 A】**。
- **阈值计算方式**：当前 Episode 支持集所有类别、所有图像、所有网格未归一化特征 $\ell_2$ 范数的中位数 $\tau_S = \operatorname{Median}_{c, v}(\|s_{c, v}\|_2)$。该阈值完全取自支持集，并在前向计算中 `detach()`，不参与反向传播。
- **门控发生位置**：仅作用于查询集网格加权权重 $w_u$ 上（截断超出量归一化：$w_u = \frac{\max(0, \|q_u\|_2 - \tau_S)}{\sum_i \max(0, \|q_i\|_2 - \tau_S)}$）；若查询图所有网格均低于阈值，则平滑回退至连续范数加权。
- **额外参数**：**严格为 0**（无任何可学习参数）。

#### 2. 定义 B（$\tau_{\text{bg}}=0.85$ 图内均值比较）从何而来？
经全面代码检索，`0.85` 在工程中仅出现在 `scripts/run_dn4_improvement_v2.py` 的画图刻度（`y_val in (0.65, 0.70, ..., 0.85, ...)`），以及早期文档编写时作者构想的理论方案。**定义 B 从未在统一训练代码或模型权重中生效过，属报告撰写中的表述失真**。

---

### 2.6 M3a & M3b: 双分支固定权重融合模型
- **M3a**：全局 ProtoNet 与原始 DN4（M2a）融合，$\lambda = 0.25$：
  $$S_{\text{M3a}}(Q, c) = \frac{1}{\tau} \left[ 0.75 \cdot S_{\text{global}}(Q, c) + 0.25 \cdot S_{\text{local, baseline}}(Q, c) \right]$$
- **M3b**：全局 ProtoNet 与范数加权 DN4（M2b）融合，$\lambda = 0.25$：
  $$S_{\text{M3b}}(Q, c) = \frac{1}{\tau} \left[ 0.75 \cdot S_{\text{global}}(Q, c) + 0.25 \cdot S_{\text{local, norm\_weighted}}(Q, c) \right]$$

---

### 2.7 M3c: 融合模型 (固定权重 vs 可学习门控真相澄清)

针对此前文档中关于 M3c 的矛盾表述：
- **表述 A**：固定权重 $\lambda = 0.25$（线性加权融合）。
- **表述 B**：两层 MLP 动态可学习门控网络（$W_1 \in \mathbb{R}^{64 \times 512}, W_2 \in \mathbb{R}^{1 \times 64}$）。

#### 1. 物理检查点与模型源码事实核验
1. **模型类代码**：`FewShotModel`（[`src/pattern_recognition_coursework/models/few_shot.py`](src/pattern_recognition_coursework/models/few_shot.py)）中除 `self.adapter = nn.Linear(512, 512, bias=False)` 之外，**根本没有定义任何门控 MLP 或线性层**；
2. **分类逻辑代码**（[`src/pattern_recognition_coursework/models/few_shot.py`](src/pattern_recognition_coursework/models/few_shot.py)）：
   ```python
   scores = (1 - self.local_weight) * scores + self.local_weight * local_scores
   ```
   采用严格的线性权重加权；
3. **配置文件**（[`configs/dn4_unified_training_v2.json`](configs/dn4_unified_training_v2.json)）：`"fusion_local_weight": 0.25`，`"fusion_scale": "raw"`；
4. **权重文件**：M3c 的 6 个 `best.pt` 中，张量键仅有 `backbone.*`、`adapter.weight` 和 `log_temperature`，不存在任何门控权重张量。

#### 2. 审计定论
**M3c 是严格的“固定权重线性双分支融合模型”（全局权重 0.75，D2 局部权重 0.25）**：
$$S_{\text{M3c}}(Q, c) = \frac{1}{\tau} \left[ 0.75 \cdot S_{\text{global}}(Q, c) + 0.25 \cdot S_{\text{local, support\_norm\_gate}}(Q, c) \right] \quad (\tau = 0.1)$$
“两层 MLP 可学习动态门控”为设计构想，从未合入训练代码或生成检查点。后续所有报告均须纠正为固定权重融合。

---

## 三、八个模型训练公平性全景核查

统一训练实验（`outputs/cub_dn4_unified_v2`）严格遵守了以下公平性原则：

| 实验控制要素 | 控制标准 | 审计核验结果 |
| :--- | :--- | :--- |
| **骨干网络初始化** | ResNet-18 ImageNet-1K (`resnet18-f37072fd.pth`) | 48 个检查点骨干权重哈希 100% 一致 |
| **可训练参数空间** | 仅训练 Adapter 矩阵 ($512 \times 512$) | 8 种模型均为 262,144 参数，无任何额外层 |
| **训练数据与增强** | CUB train (100 类，5,890 张), 相同数据增强 | 相同 Episode 采样器，相同输入特征张量 |
| **训练 Episode 预算** | 4 epochs $\times$ 30 episodes = **120 episodes** | 所有模型训练步数完全相同，无不公平预算偏向 |
| **优化器与学习率** | Adam, 初始学习率 $1 \times 10^{-4}$ | 完全对齐 |
| **随机种子** | 42, 43, 44 三个标准种子 | 每个模型在相同 3 个随机种子下独立训练 |
| **验证任务划分** | `val_selection` (选择最优检查点) / `val_confirmation` (确认最终表现) | 所有模型共享完全相同的验证 Episode 序列 |

---

## 四、核心审计问题定论回答

1. **D2 的真实数学定义是什么？**\
   **答**：真实定义是**支持集特征范数中位数门控 (`support_norm_gate`)**。阈值 $\tau_S$ 取自当前 Episode 支持集所有描述子的 $\ell_2$ 模长中位数，查询描述子超出阈值部分参与归一化加权，无额外可学习参数。既往出现的“$\tau_{\text{bg}}=0.85$ 图内均值阈值”纯属文字笔误。

2. **M3c 是固定融合还是可学习门控？**\
   **答**：真实实现是**固定权重线性融合**（全局权重 $0.75$，D2 局部权重 $0.25$）。不存在两层 MLP 门控网络，可训练参数量严格为 262,144（仅 Adapter）。

3. **八个模型的真实可训练参数量是多少？**\
   **答**：八个模型的真实可训练参数量**完全相同，均为 262,144**。所有模型均只更新 Adapter 权重，没有模型增加额外参数。

4. **哪一套实验结果是真正对应当前 48 个 checkpoint 的？**\
   **答**：唯一真正对应当前 48 个检查点的是 **`outputs/cub_dn4_unified_v2/`** 目录下的结果文件（`unified_training_episode_metrics.csv`、`unified_training_seed_summary.csv`、`unified_training_overall_summary.csv`）。

5. **每种模型的正式 1-shot 和 5-shot 准确率是多少？**\
   **答**：详见随附的 [`EXPERIMENT_RESULT_RECONCILIATION.md`](EXPERIMENT_RESULT_RECONCILIATION.md)。核心确认集表现为：
   - **M1 (全局 ProtoNet)**: 1-shot **78.67% ± 1.15%**, 5-shot **90.89% ± 3.67%**
   - **M2a (原始 DN4)**: 1-shot **70.00% ± 1.76%**, 5-shot **83.78% ± 3.85%**
   - **M2d (改进 DN4)**: 1-shot **78.89% ± 3.42%**, 5-shot **90.67% ± 2.40%**
   - **M3c (双分支融合)**: 1-shot **80.22% ± 1.68%**, 5-shot **91.56% ± 2.69%**

6. **是否已经具备开始 CUB test 和 NABirds 最终测试的条件？**\
   **答**：模型定义、代码实现、训练预算与 48 个检查点权重均已彻底理清并完成物理哈希固化。但启动最终测试前，必须确保 CUB test 和 NABirds 测试脚本完全固定且一次性执行，避免任何事后调参。
