# DN4 局部匹配机制诊断报告 (`LOCAL_MATCH_DIAGNOSTICS.md`)

## 1. 诊断背景、数据保护与协议说明

在上一轮实验（[`DN4_FUSION_EXPERIMENT_REPORT.md`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/DN4_FUSION_EXPERIMENT_REPORT.md)）中，原始 DN4 局部匹配在 CUB-200-2011 验证集上的表现显著低于全局余弦原型网络（Global Cosine ProtoNet），且简单将原始 DN4 分支并入全局分支并未带来稳定收益。本报告针对 [`local.py`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/src/pattern_recognition_coursework/models/metrics/local.py) 与 [`few_shot.py`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/src/pattern_recognition_coursework/models/few_shot.py) 中的 DN4 局部匹配机制开展系统性定量与定性诊断。

### 1.1 成果与数据边界保护核查
1. **历史记录零覆盖**：完整保留上一轮 `outputs/cub_dn4_fusion_v1/`、`outputs/cub_study_v1/`、`reports/records/dn4_fusion_v1_*` 及全部历史检查点，不做任何覆盖或删除。
2. **独立配置与输出目录**：
   - 诊断与单因素消融配置：[`configs/dn4_diagnostics_ablation_v2.json`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/configs/dn4_diagnostics_ablation_v2.json)
   - 诊断脚本：[`scripts/run_dn4_diagnostics_v2.py`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/scripts/run_dn4_diagnostics_v2.py)
   - 诊断输出目录：[`outputs/cub_dn4_diagnostics_v2/`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_diagnostics_v2)
3. **严格数据隔离与真实划分核准**：
   - 经正式数据审计（参见 [`reports/DATA_SPLIT_AUDIT.md`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/reports/DATA_SPLIT_AUDIT.md) 与清单 [`data/manifests/cub_train_val_manifest_20261109.json`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/data/manifests/cub_train_val_manifest_20261109.json)），物理磁盘上的实际数据划分严格为：
     - `train_images.txt`：100 类，**5,890 张**。
     - `val_images.txt`：50 类，**2,947 张**。
     *(此前报告初稿中出现的 5,864 与 2,958 系撰写时的文本笔误，已由正式数据审计脚本 `scripts/audit_cub_train_val.py` 查明并彻底修正)*。
   - **全程未读取** `test_images.txt`（50 类，2,951 张）与任何 `NABirds` 数据，未修改 `data/splits/` 下的任何划分文件（已记录于 [`diagnostics_run_record.json`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_diagnostics_v2/diagnostics_run_record.json)）。
4. **诊断任务集与计划性质说明**：
   - 使用参数选择任务计划 `val_selection`（种子偏移 `seed + 10000`，即 `10042, 10043, 10044`），5-way 1-shot 与 5-way 5-shot 各 `3 seeds × 30 episodes × 5 queries = 450` 个查询样本（每个 shot 设置下共 `450 × 49 = 22,050` 个局部描述子）。
   - **特别说明**：`val_selection` 与后续确认计划 `val_confirmation` 虽然 Episode 元组无交集，但均来自同一批 CUB `val` 类别，不可称为“独立类别测试集”。BBox 标注仅用于事后空间覆盖统计与可视化，未作为任何模型的输入特征。

---

## 2. 空间坐标映射与可视化局限声明（重要说明）

在分析 $7 \times 7 = 49$ 个局部描述子的空间位置与前景/背景对应关系前，必须明确说明 ResNet-18 `layer4` 特征图在空间定位上的物理意义与可视化局限：

1. **特征图网格与原图裁剪区的几何对应**：
   - 验证阶段图像先按短边缩放至 `resize_size = 256`，再中心裁剪至 `image_size = 224×224`。
   - ResNet-18 `layer4` 输出形状为 $(B, 512, 7, 7)$，总下采样步幅（stride）为 $224 / 7 = 32$ 像素。因此每个网格单元 $(r, c) \in \{0,\dots,6\}^2$ 的**名义网格中心区域（nominal stride cell）**对应于 $224 \times 224$ 裁剪图中的 $[32r, 32(r+1)) \times [32c, 32(c+1))$（即 $32 \times 32$ 像素块）。
2. **大感受野重叠带来的定位局限（不伪造像素级定位精度）**：
   - 尽管每个局部描述子的中心锚点按 $32 \times 32$ 步幅排列，但 ResNet-18 `layer4` 经过 4 个残差阶段后，其理论感受野（theoretical receptive field）超过 $400 \times 400$ 像素，有效感受野（effective receptive field）也覆盖中心锚点周围显著大于 $32 \times 32$ 的邻域，且相邻描述子之间存在高度重叠的上下文聚合与零填充边界效应（padding effect）。
   - 因此，报告中将 CUB 官方前景边界框（`bounding_boxes.txt`）经相同 `Resize(256) + CenterCrop(224)` 变换后投射到 $7 \times 7$ 名义网格计算的 **`bbox_coverage`（网格前景覆盖率）**，以及将 $7 \times 7$ 边际贡献矩阵上采样叠加到 $224 \times 224$ 裁剪图的热力图，仅代表**名义网格中心锚点的空间对应关系与粗粒度区域响应趋势**，**不等同于像素级精确局部部位分割或刚性部件检测**。

---

## 3. 五大核心诊断问题深度分析

### 3.1 诊断一：49 个局部描述子的空间位置是否合理？

我们将 $7 \times 7 = 49$ 个网格划分为三个同心空间环带（完整逐网格数据见 [`spatial_grid_7x7_stats.csv`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_diagnostics_v2/spatial_grid_7x7_stats.csv)，环带汇总见 [`region_and_bbox_summary.csv`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_diagnostics_v2/region_and_bbox_summary.csv)）：
- **中心核 `center_3x3`**：行列索引 $\{2,3,4\} \times \{2,3,4\}$，共 **9 个网格（占总数 18.37%）**。
- **中间环 `middle_ring`**：行列索引位于 $\{1,\dots,5\}^2 \setminus \{2,3,4\}^2$，共 **16 个网格（占总数 32.65%）**。
- **外圈边缘 `outer_border`**：第 0 行、第 6 行、第 0 列、第 6 列，共 **24 个网格（占总数 48.98%，接近一半！）**。

| 空间环带 | 网格数 (占比) | Shot | 名义鸟类 BBox 覆盖率 | 查询特征均值范数 $\|q_u\|_2$ | 真实类 Top-3 相似度 | 最强非目标类 Top-3 相似度 | 局部判别边际 $\Delta s_u$ | 单网格独立分类准确率 | 原始 DN4 权重占比 | Norm-Weighted (C) 权重占比 | Norm-Gate (D2) 权重占比 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`center_3x3`** | 9 (18.37%) | 1-shot | **89.00%** | **51.55** | 0.6515 | 0.6044 | **+0.0470** | **71.51%** | 18.37% | 27.34% | **46.61%** |
| **`middle_ring`** | 16 (32.65%) | 1-shot | 64.43% | 39.42 | 0.6153 | 0.5973 | +0.0180 | 58.86% | 32.65% | 37.13% | 40.02% |
| **`outer_border`** | 24 (**48.98%**) | 1-shot | **32.67%** | **25.13** | 0.5722 | **0.5895** | **-0.0173** | **43.19%** | **48.98%** | 35.53% | **13.36%** |
| **`center_3x3`** | 9 (18.37%) | 5-shot | **88.78%** | **51.82** | 0.7172 | 0.6521 | **+0.0652** | **82.57%** | 18.37% | 27.36% | **46.45%** |
| **`middle_ring`** | 16 (32.65%) | 5-shot | 65.62% | 39.65 | 0.6806 | 0.6437 | +0.0370 | 69.11% | 32.65% | 37.17% | 40.13% |
| **`outer_border`** | 24 (**48.98%**) | 5-shot | **33.45%** | **25.19** | 0.6575 | 0.6519 | **+0.0056** | **52.94%** | **48.98%** | 35.47% | **13.42%** |

**核心结论**：
1. **空间网格数量与前景分布严重倒挂**：在 $7 \times 7$ 网格中，真正高覆盖率（~89%）的中心 $3 \times 3$ 区域仅有 9 个描述子（占 18.37%），而前景覆盖率仅 ~33% 的外圈边缘却有 24 个描述子（占 48.98%）。
2. **边缘网格在 1-shot 下产生系统性负边际**：如 [`spatial_grid_7x7_stats.csv`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_diagnostics_v2/spatial_grid_7x7_stats.csv) 所示，中心单元 `(3,3)` 的前景覆盖率达 `95.40%`，1-shot 判别边际为 `+0.0563`，单网格准确率达 `74.00%`；而四角单元 `(0,0), (0,6), (6,0), (6,6)` 的前景覆盖率仅为 `12.0%–23.9%`，1-shot 判别边际全部为负（`-0.0480, -0.0337, -0.0383, -0.0387`），单网格准确率仅 `32.89%–39.11%`。
3. **等权平均导致中心正贡献被边缘负噪声完全抵消**：在 1-shot 下，9 个中心网格累计正边际为 $9 \times (+0.0470) = +0.4234$，而 24 个外圈网格累计负边际高达 $24 \times (-0.0173) = -0.4154$，几乎将中心前景的判别优势完全抹平！

---

### 3.2 诊断二：Top-k 最近邻是否主要匹配到背景？

我们按查询网格的名义前景覆盖率 $\text{bbox\_cov}$ 与特征范数将全部 22,050 个局部描述子分层统计（见 [`region_and_bbox_summary.csv`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_diagnostics_v2/region_and_bbox_summary.csv) 与 [`topk_similarity_distribution.csv`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_diagnostics_v2/topk_similarity_distribution.csv)）：

| 内容/范数分层 | Shot | 网格占比 | 均值范数 $\|q_u\|_2$ | 真实类 Top-3 相似度 (均值 ± 标准差) | 最强非目标类 Top-3 相似度 (均值 ± 标准差) | 判别边际 $\Delta s_u$ | 单网格准确率 | 匹配到支持集外圈边缘 (`outer_border`) 的比例 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **纯背景 (`bbox_cov == 0`)** | 1-shot | **31.47%** | **22.90** | 0.5610 ± 0.1142 | **0.5820 ± 0.0965** | **-0.0210** | **41.49%** | **72.83%** (真实类) |
| **边界过渡 (`0 < bbox_cov < 0.5`)** | 1-shot | 15.54% | 31.77 | 0.5990 ± 0.0981 | 0.6005 ± 0.0812 | -0.0015 | 49.85% | 55.22% (真实类) |
| **前景主体 (`bbox_cov >= 0.5`)** | 1-shot | 52.99% | **42.46** | **0.6250 ± 0.0835** | 0.6007 ± 0.0675 | **+0.0243** | **61.71%** | 31.25% (真实类) |
| **低范数后 50% (`low_norm_bottom50`)** | 1-shot | 48.98% | 21.86 | 0.5630 ± 0.1088 | **0.5864 ± 0.0914** | **-0.0234** | **40.71%** | **68.35%** (真实类) |
| **高范数前 50% (`high_norm_top50`)** | 1-shot | 51.02% | 46.92 | **0.6371 ± 0.0756** | 0.6028 ± 0.0652 | **+0.0343** | **65.79%** | 28.57% (真实类) |
| **纯背景 (`bbox_cov == 0`)** | 5-shot | **30.64%** | **22.48** | 0.6453 ± 0.0974 | **0.6501 ± 0.0857** | **-0.0048** | **47.14%** | **78.06%** (真实类) |
| **前景主体 (`bbox_cov >= 0.5`)** | 5-shot | 53.98% | **42.72** | **0.6934 ± 0.0731** | 0.6480 ± 0.0669 | **+0.0454** | **73.11%** | 34.18% (真实类) |

**核心结论**：
1. **约 31% 的查询描述子为纯背景，且在 1-shot 和 5-shot 下均为负边际**：纯背景网格不仅自身不包含鸟类语义，而且因为 4 个非目标类提供了 $4 \times$ 于真实类的候选背景池，其“最强非目标类 Top-3 相似度”（1-shot `0.5820`，5-shot `0.6501`）系统性高于“真实类 Top-3 相似度”（1-shot `0.5610`，5-shot `0.6453`）。
2. **强烈的“背景吸背景、边缘吸边缘”效应**：当外圈边缘查询描述子寻找 Top-3 最近邻时，在真实支持集中有 **65.90%（1-shot）/ 72.25%（5-shot）** 匹配到支持集的外圈边缘，在非目标支持集中更有 **69.36%（1-shot）/ 75.16%（5-shot）** 匹配到外圈边缘；纯背景查询网格匹配到支持集外圈边缘的比例高达 **72.83%（1-shot）/ 78.06%（5-shot）**。这意味着天空、树枝、水面与边框填充纹理在余弦空间中形成了跨类别的高相似背景簇。

---

### 3.3 诊断三：支持集与查询集的局部特征分布是否存在明显差异？

我们对比了支持集与查询集局部描述子在范数、正激活比例、通道均值相关性及方向各向异性上的统计指标（见 [`support_query_distribution_stats.csv`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_diagnostics_v2/support_query_distribution_stats.csv)）：

| Shot | 支持集范数 (均值 ± 标准差 / 中位数) | 查询集范数 (均值 ± 标准差 / 中位数) | 支持集正激活率 | 查询集正激活率 | Episode 内支持-查询通道均值相关系数 $r$ | 描述子与 Episode 支持集均值方向余弦 | 随机查询-支持对余弦均值 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1-shot** | 34.72 ± 16.56 / 32.01 | 34.65 ± 16.16 / 32.16 | 55.71% | 55.96% | **0.7886** | **0.6224** | **0.4186** |
| **5-shot** | 34.82 ± 16.56 / 32.21 | 34.81 ± 16.68 / 32.11 | 55.63% | 55.63% | **0.8689** | **0.6361** | **0.4166** |

**核心结论**：
1. **支持集与查询集之间不存在域偏移（Domain Shift）**：由于支持集和查询集采用完全相同的预处理且采样自同一任务分布，二者的范数均值（差异 `< 0.08`）、中位数（`~32.1`）、前景覆盖率（`~54%`）及正激活比例（`~55.7%`）高度一致。
2. **真正的问题在于 `ReLU` 非负锥导致的各向异性共模偏移（Anisotropic Common-Mode Bias）与 1-shot 高方差**：
   - ResNet-18 `layer4` 以 `ReLU` 结尾，所有局部描述子均位于非负正交象限 $\mathbb{R}_+^{512}$（55.7% 通道严格为正）。
   - 因此，任意局部描述子与当前 Episode 支持集均值向量 $\mu_S$ 的余弦相似度高达 **0.6224（1-shot）/ 0.6361（5-shot）**，随机不相关描述子对的平均余弦也达 **0.4186**。
   - 这种狭窄的圆锥分布使背景描述子即使在錯誤类别中也能轻松找到余弦相似度 $> 0.58$ 的近邻，抬高了非目标类的噪声基线。

---

### 3.4 诊断四：不同局部区域对最终类别得分的贡献与 DN4 落后于 ProtoNet 的数学根源

为什么在完全相同的骨干特征 $f \in \mathbb{R}^{512 \times 49}$ 上，全局余弦 ProtoNet 能达到 **74.44%**（1-shot），而原始 DN4 只有 **66.67%**（落后 **7.77 pp**）？

1. **Global Cosine ProtoNet 隐式执行了特征 L2 范数加权**：
   全局平均池化（GAP）向量 $\bar{q} = \frac{1}{49}\sum_{u=1}^{49} q_u$ 可以严格改写为单位方向向量 $\hat{q}_u = q_u / \|q_u\|_2$ 的**范数加权和**：
   $$\bar{q} = \frac{1}{49} \sum_{u=1}^{49} \|q_u\|_2 \hat{q}_u$$
   由表 3.1 可知，中心前景网格的平均范数（`51.55`）是外圈边缘网格（`25.13`）的 **2.05 倍**，前景网格（`42.46`）是纯背景网格（`22.90`）的 **1.85 倍**。因此，ProtoNet 在池化时天然赋予前景主体高权重、抑制低范数背景网格。
2. **原始 DN4 的“先逐网格归一化、再 1/49 等权求和”人为放大了背景噪声**：
   原始 DN4 先将每个网格强制投影到单位超球面 $\hat{q}_u = q_u / \|q_u\|_2$，抹除了 CNN 编码在 $\|q_u\|_2$ 中的前景显著性先验，随后用 $1/49$ 均匀权重汇总所有网格的 Top-$k$ 余弦得分：
   $$S_{\text{DN4}}(q, c) = \frac{1}{49} \sum_{u=1}^{49} \frac{1}{k} \sum_{j=1}^{k} \operatorname{TopK}_{v \in S_c}\left(\hat{q}_u^\top \hat{s}_{c,v}\right)_j$$
   这一步相当于把原本幅值只有 `18–25` 的背景噪声强行放大到与幅值 `50–58` 的前景核心完全相等的投票权。
3. **径向缩放不变性与背景自适应抑制失效（Radial Scale Invariance vs. Directional Gradient）**：
   需要严格进行数学区分：
   - **特征方向与 Adapter 整体参数梯度非零**：通过正交投影雅可比矩阵 $\frac{\partial \hat{q}_u}{\partial q_u} = \frac{1}{\|q_u\|_2}(I - \hat{q}_u \hat{q}_u^\top)$，Adapter 权重 $W$ 的完整梯度 $\frac{\partial S}{\partial W} \neq 0$（已由自动微分与有限差分验证），模型依然能够更新方向来寻找相似部件；
   - **归一化描述子对径向幅值的偏导严格恒为零**：由于 $\hat{q}_u = W f_u / \|W f_u\|_2$ 对描述子范数缩放具有齐次零阶不变性（homogeneous of degree 0），对任意径向幅值标量 $r_u = \|q_u\|_2$，有：
   $$\frac{\partial \hat{q}_u}{\partial \|q_u\|_2} \equiv 0 \implies \frac{\partial S_{\text{DN4}}}{\partial \|q_u\|_2} \equiv 0$$
   这意味着在端到端 Episode 训练中，**原始 DN4 无法通过自适应压低背景网格的特征范数来减小其在最终得分中的投票份额**！无论背景响应在骨干输出中多么微弱，一旦投影到单位球并等权相加，它依然拥有与高响应前景完全相同的表决权。这也解释了为什么统一训练后原始 DN4（`70.67%`）依然大幅落后于 ProtoNet（`80.67%`）。

---

### 3.5 诊断五：1-shot 和 5-shot 下局部匹配效果为何不同？

对比 [`topk_similarity_distribution.csv`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_diagnostics_v2/topk_similarity_distribution.csv) 中 1-shot 与 5-shot 的候选池统计：

| 统计项 | 1-shot (每类 49 个候选描述子) | 5-shot (每类 245 个候选描述子) | 5-shot 相比 1-shot 的变化 |
| :--- | :---: | :---: | :--- |
| **全网格真实类 Top-3 相似度均值** | 0.6008 ± 0.1002 | 0.6760 ± 0.0848 | **+0.0752**（姿态/部件覆盖大幅改善） |
| **全网格最强非目标类 Top-3 相似度均值** | 0.5948 ± 0.0797 | 0.6492 ± 0.0736 | +0.0544 |
| **全网格平均判别边际 $\Delta s$** | **+0.0060** | **+0.0268** | **扩大 4.43 倍** |
| **前景网格 (`bbox_cov >= 0.5`) 判别边际 / 准确率** | +0.0243 / **61.71%** | +0.0454 / **73.11%** | 边际 **+0.0211**，单网格准确率 **+11.40 pp** |
| **外圈网格 (`outer_border`) 判别边际 / 准确率** | **-0.0173** / 43.19% | **+0.0056** / 52.94% | 由严重负边际转为微弱正边际（**+0.0229**） |
| **图像级真实类 vs 最强非目标类得分均值** | 0.6008 vs 0.5756 (边际 +0.0252) | 0.6760 vs 0.6305 (边际 +0.0455) | 图像级边际 **扩大 1.80 倍** |

**核心机制解释**：
1. **1-shot 局部部件失配（Part & Pose Mismatch）**：当每类仅有 1 张支持图（49 个描述子）时，若支持图与查询图存在视角差异（如侧面照 vs 背面照、展翅 vs 收翅），查询图中的局部部位在真实类中找不到同视角对应部件，真实类 Top-3 相似度仅 `0.6250`（前景），极易被 4 个非目标类（共 196 个描述子）中的偶然高相似纹理超越。
2. **5-shot 多样本部件池化效应（Multi-Sample Part Pooling）**：当每类有 5 张支持图（245 个描述子）时，不同姿态下的头部、喙部、翼斑、尾羽均被纳入支持池，前景网格真实类 Top-3 相似度跃升至 `0.6934`，单网格准确率从 `61.71%` 提升至 `73.11%`，图像级准确率从 `66.67%` 提升至 `84.44%`。但即便在 5-shot 下，纯背景网格（`bbox_cov == 0`）的边际仍为负（`-0.0048`），导致原始 DN4 仍落后于 5-shot ProtoNet（`92.00%`）。

---

## 4. 可视化诊断结果与典型案例分析

全部 900 个查询样本（1-shot 450 个 + 5-shot 450 个）的逐样本预测、边际与空间诊断指标已保存在 [`case_analysis_samples.csv`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_diagnostics_v2/case_analysis_samples.csv) 与 [`case_analysis_details.json`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_diagnostics_v2/case_analysis_details.json) 中。

### 4.1 空间网格与相似度分布可视化

![7x7 空间网格诊断热力图](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_diagnostics_v2/figures/fig1_spatial_7x7_heatmaps.png)

- **图 1（[`fig1_spatial_7x7_heatmaps.png`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_diagnostics_v2/figures/fig1_spatial_7x7_heatmaps.png)）** 直观展示了 1-shot（上排）与 5-shot（下排）下 $7 \times 7$ 网格的四个关键物理量：
  1. **名义 BBox 覆盖率**：呈现极其鲜明的中心聚集分布（中心 `0.85–0.95`，四角 `0.12–0.24`）。
  2. **查询特征 L2 范数 $\|q_u\|_2$**：与前景覆盖率高度同构（中心 `46–58`，外圈 `18–31`），证明特征范数是极佳的无监督前景显著性代理指标。
  3. **Top-3 判别边际 $\Delta s_u$**：1-shot 下整个外圈呈现深红色（负边际），仅有中心 $3 \times 3$ 与部分中环呈蓝色（正边际）。
  4. **Support-Norm-Gate (D2) 有效权重**：自动将外圈低范数网格权重压制到接近 0（深紫黑色），并将权重集中于中心 $3 \times 3$ 区域（亮黄色）。

![Top-k 局部相似度分布与分位数对比](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_diagnostics_v2/figures/fig2_topk_similarity_distributions.png)

- **图 2（[`fig2_topk_similarity_distributions.png`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_diagnostics_v2/figures/fig2_topk_similarity_distributions.png)）** 展示了局部网格 Top-3 相似度分位数箱线图（左）与图像级候选类别得分排序曲线（右）：
  - 在左图中，**纯背景网格（Pure BG）的黄色虚线框（非目标类最大相似度）明显高于绿色实线框（真实类相似度）**，直接证实了背景匹配对真实类别得分的反向拉低作用。
  - 在右图中，5-shot 的 Rank-0（真实类）与 Rank-1（最强干扰类）间隙明显大于 1-shot。

---

### 4.2 全局与局部预测一致性统计及典型样本分析

根据 [`case_analysis_details.json`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_diagnostics_v2/case_analysis_details.json)，在 `val_selection` 的 450 个查询样本上，全局 ProtoNet 与原始 DN4 的预测一致性分布如下：

| 预测一致性类别 | 1-shot 样本数 (占比) | 1-shot 被 D2 (`support_norm_gate`) 修正数 | 5-shot 样本数 (占比) | 5-shot 被 D2 (`support_norm_gate`) 修正数 |
| :--- | :---: | :---: | :---: | :---: |
| **`both_correct`（全局对、原始 DN4 对）** | 288 (64.00%) | — | 365 (81.11%) | — |
| **`global_right_dn4_wrong`（全局对、原始 DN4 错）** | **47 (10.44%)** | **43 / 47 (修复率 91.49%!)** | **49 (10.89%)** | **37 / 49 (修复率 75.51%!)** |
| **`dn4_right_global_wrong`（原始 DN4 对、全局错）** | 12 (2.67%) | — | 15 (3.33%) | — |
| **`both_wrong`（全局错、原始 DN4 错）** | 103 (22.89%) | 额外救回 15 例 | 21 (4.67%) | 额外救回 4 例 |

> [!IMPORTANT]
> 在 1-shot 下，原始 DN4 相比全局 ProtoNet 的净劣势为 $47 - 12 = 35$ 个查询样本（恰好对应 $35 / 450 = 7.78\text{ pp}$ 的准确率差距）。引入基于支持集范数中位数的背景门控（D2 `support_norm_gate`）后，**47 个 `global_right_dn4_wrong` 样本中有 43 个（91.49%）被直接修复为正确预测**！

![典型案例空间边际与门控权重分析](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_diagnostics_v2/figures/fig4_case_studies_grid.png)

结合 **图 4（[`fig4_case_studies_grid.png`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_diagnostics_v2/figures/fig4_case_studies_grid.png)）** 与 [`case_analysis_samples.csv`](file:///d:/YMU/class/project/few-shot-fine-grained-generalization/outputs/cub_dn4_diagnostics_v2/case_analysis_samples.csv)，我们剖析四类典型代表样本：

1. **典型案例 A（`global_right_dn4_wrong` 且被 D2 修复）**：
   - **样本 1**：`095.Baltimore_Oriole/Baltimore_Oriole_0038_87083.jpg`（1-shot, seed 42, episode 0, query 2，见图 4 第 1 行）。
     - 鸟类位于树枝中心（`bbox_coverage = 0.582`），周围为大面积浅色天空与细枝背景。
     - **全局 ProtoNet**：正确预测 `095.Baltimore_Oriole`（边际 `+0.0132`）。
     - **原始 DN4**：误判为 `153.Philadelphia_Vireo`（图像级边际 `-0.0360`），原因是外圈 24 个背景网格的平均边际低至 **`-0.1184`**，彻底淹没了内部前景响应。
     - **改进 DN4 (D2 `support_norm_gate`)**：将外圈低范数天空网格权重全部截断为 0，仅保留鸟体高范数区域，图像级边际跃升至 **`+0.0980`**，成功恢复正确分类。
   - **样本 2**：`120.Fox_Sparrow/Fox_Sparrow_0083_114496.jpg`（1-shot, seed 42, episode 6, query 3）。
     - 中心 $3 \times 3$ 判别边际高达 **`+0.0739`**（强烈支持真实类 `120.Fox_Sparrow`），但外圈 24 个网格平均边际为 **`-0.1244`**（匹配到 `165.Chestnut_sided_Warbler` 的树枝背景），导致原始 DN4 总边际为 `-0.0275`（误判）。经 D2 门控抑制外圈后，总边际翻转为 **`+0.0666`**（正确）。
2. **典型案例 B（`dn4_right_global_wrong`：局部匹配展现细粒度部件优势的样本）**：
   - **样本**：`132.White_crowned_Sparrow/White_Crowned_Sparrow_0092_125934.jpg`（1-shot, seed 42, episode 4, query 2，见图 4 第 2 行）。
     - 白冠带鹀（`White_crowned_Sparrow`）与林肯带鹀（`Lincoln_Sparrow`）整体体型与褐灰羽色高度相似，导致全局 ProtoNet 误判为 `125.Lincoln_Sparrow`（全局边际 `-0.0049`）。
     - 而局部匹配捕捉到了头顶独特的黑白条纹局部特征，使原始 DN4 与 D1 `support_centered` 均正确识别为 `132.White_crowned_Sparrow`。这证明局部特征本身具备细粒度辨识潜力，关键在于去除背景干扰并保持合理门控。
3. **典型案例 C（`both_correct`：全局与局部一致高置信正确样本）**：
   - **样本**：`075.Green_Jay/Green_Jay_0020_66168.jpg`（1-shot, seed 42, episode 0, query 3，见图 4 第 3 行）。
     - 前景覆盖率高达 `0.9244`，中心 $3 \times 3$ 边际为 `+0.1025`，外圈边际亦为正（`+0.0083`）。全局 ProtoNet（`+0.1332`）、原始 DN4（`+0.0839`）与改进 DN4 D2（`+0.1124`）均高置信度正确识别。
4. **典型案例 D（`both_wrong` 但被 D2 挽救 vs 极端小目标失败样本）**：
   - **被 D2 挽救的 `both_wrong` 样本**：`135.Bank_Swallow/Bank_Swallow_0028_129754.jpg`（1-shot, seed 42, episode 8, query 1）。鸟体较小（`bbox_coverage = 0.2430`），但正好位于中心 $3 \times 3$（中心边际 `+0.0522`，外圈边际 `-0.0856`）。全局 ProtoNet（`-0.0257`）和原始 DN4（`-0.0126`）双双被大面积背景带偏，而 D2 `support_norm_gate` 精准锁定中心高范数网格，以 `+0.0510` 的正边际独自预测正确！
   - **极端失败样本**：`076.Dark_eyed_Junco/Dark_Eyed_Junco_0086_66437.jpg`（1-shot, seed 42, episode 7, query 3，见图 4 第 4 行）。目标占比极小（`bbox_coverage = 0.1710`）且姿态受遮挡，中心 $3 \times 3$ 边际（`-0.0927`）与外圈边际（`-0.0514`）均为负，所有方法均未能正确分类。这类极小目标需要更高输入分辨率或显式目标裁剪才能解决。

---

## 5. 诊断总结：指导局部匹配改进的三大原则

1. **必须打破 $1/49$ 均匀空间加权**：恢复或强化前景高响应网格（中心核）的投票权重，压制外圈低范数背景网格（占总数 49%）的等权投票。
2. **利用支持集特征统计量建立无参数背景门控**：由于支持集与查询集范数分布高度一致（中位数均约为 `32.1`，恰好对应外圈背景与前景主体的分界线），以当前 Episode 支持集描述子范数中位数作为软门控阈值，可在不增加任何可学习参数的前提下滤除纯背景网格。
3. **解除训练时的齐次缩放零梯度锁定**：当局部得分权重显式依赖于描述子范数 $\|q_u\|_2$ 时，$\frac{\partial S}{\partial \|q_u\|_2} \neq 0$，从而允许 $1 \times 1$ Adapter 在端到端 Episode 训练中主动学习放大前景特征范数、压制背景特征范数。
