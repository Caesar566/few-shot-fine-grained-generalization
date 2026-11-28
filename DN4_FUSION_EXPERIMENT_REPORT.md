# DN4 局部匹配与全局局部融合：CUB 验证轮次

日期：2026-11-06。**本报告全部新数字来自 CUB train/val 范围；没有读取真实 CUB test 或 NABirds 图像，没有进入最终测试。**本轮是方法实现与探索性验证，不能作为论文最终跨数据集结论。

## 完成内容与文件

- `PROJECT_AUDIT.md`：逐一核查数据、模型、入口、已有验证记录和检查点，说明哪些模块已有实现、实际缺口及后续顺序。
- `src/pattern_recognition_coursework/models/metrics/local.py`：在已有 DN4 式类别描述子库、L2 归一化、余弦 Top-k 和平均聚合基础上，补充空 query、维度、类型、设备、非有限值及半精度累计检查。对 224×224 输入，ResNet-18 layer4 特征图为 `512×7×7`，每图 49 个描述子。
- `src/pattern_recognition_coursework/models/few_shot.py`：新增 `fusion_scale=class_zscore`。两个分支各自对每个 query 的五个类得分居中并按标准差缩放，再以指定权重融合。旧检查点缺省仍使用 `raw`，其分数语义保持不变。
- `src/pattern_recognition_coursework/engine/experiment.py`：训练入口新增 `--fusion-scale`；`--skip-test` 只计算 train/val 清单哈希。
- `src/pattern_recognition_coursework/engine/evaluate.py`：`--split val` 只核对 train/val 清单，默认复用训练时的 `seed+10000` 验证计划，输出字段明确为 validation。
- `configs/dn4_fusion_v1.json`、`scripts/run_dn4_fusion_v1.py`：独立的冻结特征、同 episode 分支和融合验证配置与运行入口。
- `scripts/recheck_prior_dn4_val.py`：对旧短训检查点按保存的验证计划复核。
- `tests/test_advanced_models.py`、`tests/test_training_entry.py`：5-way 1/5-shot、变长 query、CPU/GPU、真实 7×7×512 形状、异常输入、融合数值及完全不需要 test 清单的验证入口测试。

原始结果保存在 `outputs/cub_dn4_fusion_v1/`：`episode_metrics.csv` 含每个 seed、episode ID、模型和候选参数的逐任务指标；`summary.csv` 含逐种子均值；`run_record.json` 含配置/代码/权重/划分/任务计划哈希；`prior_checkpoint_recheck.csv` 含旧检查点重跑结果。为了随代码提交核查，这四份小型文件也复制到了 `reports/records/dn4_fusion_v1_*.csv/json`。原始图像与检查点继续由 `.gitignore` 排除。

## 协议与运行量

| 项目 | 设置 |
| --- | --- |
| 数据 | CUB train 清单只用于类不交叉检查；仅加载 val 图像。train 100 类/5890 张，val 50 类/2947 张，类交集 0；实际编码了 2082 张 val 图像。 |
| 特征 | ResNet-18、torchvision `IMAGENET1K_V1`，224px，验证时 Resize→CenterCrop→ImageNet 归一化；冻结骨干。缓存权重 SHA256：`f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`。 |
| 任务 | 5-way；1-shot 和 5-shot；每类 1 个 query；种子 42、43、44；每个 shot/seed 固定 30 个 val episode，共 180 个**不同计划位置**的验证 episode。所有候选共用对应计划哈希与同一特征。 |
| 候选 | 全局余弦原型；DN4 Top-k=`1/3/5`；对齐融合权重=`0.25/0.5/0.75`，固定温度 1.0。每个 shot/seed/episode 评估 13 个配置，共 2340 条逐任务指标。 |
| 新训练 | 冻结特征比较本身为 0 episode。另做两次**训练贯通检查**：1-shot、5-shot 各 3 个真实 CUB train episode 和 3 个 val episode，共 6 train + 6 val；它们不进入下表。旧短训检查点各用 3 epoch×30 train episode 和 30 val episode。另重跑 12 份旧检查点×30 验证 episode，不产生新的独立任务。 |
| 环境 | Python 3.11，PyTorch 2.5.1+cu121，NVIDIA GeForce RTX 3050 Laptop GPU。 |

运行命令：

```powershell
.venv\Scripts\python.exe scripts\run_dn4_fusion_v1.py --device cuda
.venv\Scripts\python.exe scripts\recheck_prior_dn4_val.py --device cuda
.venv\Scripts\pattern-recognition-coursework.exe train --method global_local --pretrained --metric cosine --adapter --trainable-scope adapter --fusion-scale class_zscore --local-k 5 --local-weight 0.25 --k-shot 1 --n-query 1 --train-episodes 3 --eval-episodes 3 --epochs 1 --seed 42 --skip-test --output-dir outputs\cub_dn4_fusion_v1\trainability --device cuda
.venv\Scripts\pattern-recognition-coursework.exe train --method global_local --pretrained --metric cosine --adapter --trainable-scope adapter --fusion-scale class_zscore --local-k 1 --local-weight 0.25 --k-shot 5 --n-query 1 --train-episodes 3 --eval-episodes 3 --epochs 1 --seed 42 --skip-test --output-dir outputs\cub_dn4_fusion_v1\trainability --device cuda
.venv\Scripts\python.exe -m pytest -q
```

本轮的验证任务哈希与旧短训记录的相同 shot/seed 任务哈希一致。旧检查点 12/12 的重新推理准确率与保存的最佳验证准确率相符（绝对差均小于 `1e-6`）；详见 `prior_checkpoint_recheck.csv`。两次训练贯通检查均生成 `validation_only` 检查点，结果分别为 1-shot `53.33%`、5-shot `80.00%`（仅 3 个 val episode，**不用于模型比较**）；配置摘要已复制至 `reports/records/dn4_fusion_trainability_*shot_seed42.json`。单元及回归测试 **44 passed**。旧模型与本轮冻结骨干比较具有不同训练条件，不能把两者成绩直接解释为方法增益。

## 同任务比较

以下为三种子各 30 个相同 val episode 的逐种子平均。`DN4` 行使用与该 shot 所选融合候选相同的 Top-k：1-shot `k=5`，5-shot `k=1`。融合均用权重 `0.25`。准确率是每任务均值；macro-F1、NLL、ECE 也按任务等权平均。

| shot | seed | 方法 | 准确率 % | macro-F1 | NLL | ECE |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 1 | 42 | 全局余弦 | 70.00 | 0.626 | 1.540 | 0.482 |
| 1 | 42 | DN4 k=5 | 60.00 | 0.520 | 1.556 | 0.388 |
| 1 | 42 | 对齐融合 | 70.00 | 0.629 | 0.987 | 0.377 |
| 1 | 43 | 全局余弦 | 74.00 | 0.684 | 1.538 | 0.524 |
| 1 | 43 | DN4 k=5 | 67.33 | 0.596 | 1.555 | 0.459 |
| 1 | 43 | 对齐融合 | 74.67 | 0.687 | 0.892 | 0.372 |
| 1 | 44 | 全局余弦 | 79.33 | 0.746 | 1.526 | 0.575 |
| 1 | 44 | DN4 k=5 | 72.67 | 0.663 | 1.545 | 0.512 |
| 1 | 44 | 对齐融合 | 78.00 | 0.728 | 0.842 | 0.384 |
| 5 | 42 | 全局余弦 | 90.67 | 0.880 | 1.523 | 0.688 |
| 5 | 42 | DN4 k=1 | 80.67 | 0.756 | 1.543 | 0.592 |
| 5 | 42 | 对齐融合 | 89.33 | 0.867 | 0.638 | 0.396 |
| 5 | 43 | 全局余弦 | 92.00 | 0.898 | 1.524 | 0.702 |
| 5 | 43 | DN4 k=1 | 84.67 | 0.800 | 1.540 | 0.631 |
| 5 | 43 | 对齐融合 | 92.00 | 0.896 | 0.643 | 0.408 |
| 5 | 44 | 全局余弦 | 93.33 | 0.911 | 1.524 | 0.715 |
| 5 | 44 | DN4 k=1 | 86.67 | 0.836 | 1.540 | 0.652 |
| 5 | 44 | 对齐融合 | 95.33 | 0.938 | 0.595 | 0.391 |

| shot | 全局三种子均值 | DN4 同 k 均值 | 融合三种子均值 | 融合减全局配对差值及 95% CI |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 74.44% | 66.67% | 74.22% | −0.22 个百分点；[−2.75, +2.31] |
| 5 | 92.00% | 84.00% | 92.22% | +0.22 个百分点；[−3.95, +4.39] |

95% CI 使用三个**种子级**准确率差的双侧 t 区间（df=2）；样本数很小，区间很宽。所有区间仅描述此验证协议的波动，并非最终测试置信区间。融合选择规则为三种子 val 平均准确率最高，平局先按较低 NLL、再按较小 k 与权重排序；得到 1-shot `(k=5, w=0.25)`、5-shot `(k=1, w=0.25)`。候选选择与上表在同一 val episode 上，选中值有选择偏差，不能将 5-shot 的 +0.22 个百分点视作可靠收益。

## 解释、问题与后续

DN4 单分支在当前冻结 ImageNet 特征下明显低于全局余弦；融合的平均准确率没有稳定超过全局基线。NLL/ECE 不能直接归因于“融合带来的校准改善”：全局及 DN4 单分支使用原始相似度，而融合使用逐 query 的类别分数 z-score，改变了 softmax 尺度。若要专门研究校准，应在同一分数尺度下比较并仅用 val 拟合温度。

已有短训对照的 5-shot 验证准确率均值也支持谨慎判断：全局 ProtoNet `92.44%`，旧 raw 融合 `91.11%`，DN4 `87.33%`；这些模型均为三种子、每种子 90 个训练 episode，旧融合与新对齐融合在训练方式及分数定义上不同。没有同预算训练的新对齐融合检查点，所以本轮不能断言训练后效果。

下一阶段先固定独立的 CUB val 参数选择计划，扩充 train episode 预算，在相同初始化、数据增强、计划和训练范围下训练全局、DN4、对齐融合各至少三个种子；加入 raw 与 z-score 端点的同尺度 NLL/ECE 对照。再对典型错误图像进行盲审，区分姿态、背景、光照、遮挡和尺度因素。模型及超参数冻结前，继续保持 CUB test 与 NABirds 不参与开发。
