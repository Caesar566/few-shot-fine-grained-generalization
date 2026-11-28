# CUB-200-2011 训练与验证数据划分审计报告 (`DATA_SPLIT_AUDIT.md`)

**审计时间**：2026-11-09T03:19:57.275672+00:00\
**数据目录**：`data/raw/CUB_200_2011`\
**划分清单目录**：`data/splits`\
**正式数据清单**：[`data/manifests/cub_train_val_manifest_20261109.json`](../data/manifests/cub_train_val_manifest_20261109.json)\

---

## 1. 核心审计结论与数量差异根因回答

### 1.1 核心问题回答：为什么上一轮是 5890/2947，而 DN4 诊断报告写成 5864/2958？

> [!IMPORTANT]
> **结论定性**：`data/splits/train_images.txt` 与 `data/splits/val_images.txt` 在物理磁盘上**自 2026 年 9 月 24 日生成以来，从未发生任何修改、过滤或重写**（Git 提交 `6cd53e9`）。**真实的物理数据行数自始至终严格为 `train: 5,890` 张、`val: 2,947` 张**。上一轮审计（`PROJECT_AUDIT.md`）记录的 5,890 / 2,947 是完全准确的真实数据行数；而本轮 DN4 局部匹配诊断报告（`LOCAL_MATCH_DIAGNOSTICS.md`）与实验报告（`DN4_IMPROVEMENT_REPORT.md`）中出现的“5,864 张 / 2,958 张”，**纯属撰写 Markdown 报告时的笔误与数字幻觉（Clerical Hallucination），没有任何实际代码过滤或数据变更**。

### 1.2 实际证据链核查

1. **Git 提交历史溯源**：
   - 检查提交 `6cd53e98e3af7ae65f60c647a54e73063d144384`（2026-09-24）：`train_images.txt` 添加时的行数为 **5,890 行**（`@@ -0,0 +1,5890 @@`），`val_images.txt` 添加时的行数为 **2,947 行**（`@@ -0,0 +1,2947 @@`）。
   - 检查 Git 仓库全部历史与当前未提交修改：`data/splits/train_images.txt` 与 `data/splits/val_images.txt` 的 Git 状态为未修改（未变动）。
2. **实际运行脚本与数据加载器核验**：
   - 检查本轮诊断脚本 [`run_dn4_diagnostics_v2.py`](../scripts/run_dn4_diagnostics_v2.py) 与统一训练脚本 [`run_dn4_unified_training_v2.py`](../scripts/run_dn4_unified_training_v2.py)：二者均直接调用 `CUBFewShotDataset(data_root, splits_dir / "val_images.txt")` 与 `CUBFewShotDataset(data_root, splits_dir / "train_images.txt")`。
   - 经 Python 实时实例化：`len(train_ds) = 5890`，`len(val_ds) = 2947`。代码中**没有任何图片过滤逻辑**，所有样本全部被载入。
3. **运行记录 JSON 的 SHA256 哈希比对**：
   - 检查 [`outputs/cub_dn4_diagnostics_v2/diagnostics_run_record.json`](../outputs/cub_dn4_diagnostics_v2/diagnostics_run_record.json)：记录的 `split_sha256` 严格为：
     - `train`: `8ae8741fb9bc7930e2642ed2e33674f79d19b9e89428f7be7bfc07840ce71f5b`（与磁盘 5,890 行的 `train_images.txt` 完全一致）。
     - `val`: `8f5b47df130fbec258dd39ed2452d29029768289b8b2b7ad910df6ac0a8e8e00`（与磁盘 2,947 行的 `val_images.txt` 完全一致）。
   - 检查 [`outputs/cub_dn4_unified_v2/unified_training_record.json`](../outputs/cub_dn4_unified_v2/unified_training_record.json)：记录的 `split_sha256` 亦为同一哈希。
4. **全集数量闭环**：
   - CUB-200-2011 官方共有 200 个类别、11,788 张图像。
   - `train_images.txt`：100 类，**5,890 张**。
   - `val_images.txt`：50 类，**2,947 张**。
   - `test_images.txt`：50 类，**2,951 张**。
   - 总和：$5890 + 2947 + 2951 = 11,788$ 张（100% 完整无缺，精确吻合）。若按 5,864 与 2,958 计算，则总和为 $5864 + 2958 + 2951 = 11,773
eq 11,788$（存在 15 张偏差），进一步印证了 5864 / 2958 纯属笔误。

---

## 2. 详细数据一致性与完整性核查统计表

| 核查维度 | 训练集 (`train`) | 验证集 (`val`) | 跨划分交集 / 状态 |
| :--- | :---: | :---: | :---: |
| **清单文本总行数** | **5,890** | **2,947** | 合计 8,837 行 |
| **独立图像 ID 数** | **5,890** | **2,947** | 交集：**0（严格互斥）** |
| **独立相对路径数** | **5,890** | **2,947** | 交集：**0（严格互斥）** |
| **类别总数** | **100** | **50** | 交集：**0（严格互斥）** |
| **重复图片 ID** | **0** | **0** | 无任何重复 ID |
| **重复文件路径** | **0** | **0** | 无任何重复路径 |
| **相对路径与官方 images.txt 匹配度** | 5,890 / 5,890 (100%) | 2,947 / 2,947 (100%) | 全部路径精确匹配官方图像库 |
| **类别名与相对路径前缀匹配度** | 5,890 / 5,890 (100%) | 2,947 / 2,947 (100%) | 无任何类别混淆 |
| **物理文件存在性检查 (`image.is_file`)** | **5,890 / 5,890 (100% 存在)** | **2,947 / 2,947 (100% 存在)** | **缺失文件数：0** |
| **图像可解码性检查 (`PIL.Image.verify`)** | **5,890 / 5,890 (100% 正常)** | **2,947 / 2,947 (100% 正常)** | **损坏/无法解码数：0** |
| **每类图像数量极值** | Min: 42, Max: 60 | Min: 43, Max: 60 | 均值：train 58.90, val 58.94 |
| **边界框元数据覆盖度 (`bounding_boxes.txt`)** | 5,890 / 5,890 (100%) | 2,947 / 2,947 (100%) | 全部样本具有完整的官方标注框 |

---

## 3. 正式数据划分清单规范

为彻底避免后续出现口径混淆，正式确立以下清单作为项目唯一法定依据：

1. **正式清单文件**：[`data/manifests/cub_train_val_manifest_20261109.json`](../data/manifests/cub_train_val_manifest_20261109.json)
2. **基准划分文件及 SHA256 校验和**：
   - `data/splits/train_images.txt`: `8ae8741fb9bc7930e2642ed2e33674f79d19b9e89428f7be7bfc07840ce71f5b`（5,890 张）
   - `data/splits/val_images.txt`: `8f5b47df130fbec258dd39ed2452d29029768289b8b2b7ad910df6ac0a8e8e00`（2,947 张）
   - `data/splits/train_classes.txt`: `9cb4766d6947dd2498de5a8a1111e14d834f9342eb31a5843cc1576ef9ab08e4`（100 类）
   - `data/splits/val_classes.txt`: `b8b95e8aa257bdaff1543d7621be556aa5c1f3e7cad91a72496bb8e8ce818e0d`（50 类）

> [!NOTE]
> **保护承诺与规则锁定**：本轮不为了迎合错误报告的 5864 / 2958 而修改 `train_images.txt` 与 `val_images.txt`，亦不修改已有正确的特征缓存与划分。后续所有实验报告与分析必须严格使用 `train: 5,890 张`、`val: 2,947 张` 的标准表述。
