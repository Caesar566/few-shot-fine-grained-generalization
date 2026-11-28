# 工程审计：DN4 与全局局部融合轮次

审计日期：2026-11-06。范围为本地代码、配置、CUB train/val 清单、已有验证记录和检查点；本轮不读取 CUB test 类或 NABirds 数据。审计时工作树已有未提交修改，本轮保留它们。

本地 `origin` 指向 `Caesar566/few-shot-fine-grained-generalization`；当前工作分支为 `feature-yhc`，GitHub 仓库默认分支为 `main`。本轮只在本地工作树修改与验证，没有提交、推送或合并。

## 已完成且可复用

| 模块 | 实际代码与证据 | 状态 |
| --- | --- | --- |
| CUB 读取与划分 | `data/cub_dataset.py` 按 `train_images.txt`、`val_images.txt` 建立索引，检查重复 ID、路径和类别；`FewShotBatchSampler` 对每个 episode 按类无放回抽样 support/query。 | 可复用；实查 train 5890 图/100 类、val 2947 图/50 类，类交集 0、缺失文件 0。 |
| 固定 episode | `data/episodes.py` 保存 seed、完整批次索引和数据指纹，并在复用时校验 support/query 类别及样本不重叠。 | 可复用；模型间应共用同一计划哈希。 |
| ResNet-18 | `models/backbones/resnet.py` 的 `spatial_features` 经过 layer4 返回池化前特征；`make_backbone` 可严格加载本地权重或 torchvision ImageNet-1K V1。 | 可复用；224 像素输入对应 512×7×7，需测试确认。 |
| 原型与局部匹配 | `models/few_shot.py` 已有全局 ProtoNet、`dn4` 和 `global_local`；`models/metrics/local.py` 已有按类汇集 support 局部描述子、L2 归一化、余弦 Top-k 和平均聚合。 | **不是空白实现**；需补边界验证及分支尺度统一。 |
| 其他基线 | `few_shot.py` 有 Matching Networks 及 FCE；`engine/experiment.py` 有 episodic、监督和 Meta-Baseline 路径，也支持 full、layer4、adapter 训练范围。 | 已实现入口；本轮不重训全部基线。 |
| 指标与训练 | `analysis/metrics.py` 计算准确率、NLL、macro-F1、ECE、episode 槽位混淆矩阵；`engine/experiment.py` 存检查点、逐轮记录和验证计划。 | 可复用。 |

训练入口为 `.venv/Scripts/pattern-recognition-coursework.exe train`，实现主体在 `engine/experiment.py`；独立复评入口为同一命令的 `evaluate --split val`，固定特征比较脚本为 `scripts/compare_cub_matching.py`。依赖在 `pyproject.toml`，本机运行环境为 `.venv/Scripts/python.exe`；原始 CUB 在 `data/raw/CUB_200_2011/`，划分在 `data/splits/`，ImageNet ResNet-18 权重在 `data/cache/torch/checkpoints/`。SimCLR 原始与提取权重位于 `data/cache/weights/`，其来源已记录在 `reports/records/simclr_weight_provenance.json`。实验输出在 `outputs/`，版本控制忽略原始数据、缓存及实验权重。

本轮重新计算本地权重 SHA256：ImageNet ResNet-18 为 `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`；SimCLR 原始检查点为 `4a50dfd4f78f83b8eba1a7c358cd0a476a9da1cf5579b7cf01a2051597ca217a`；其提取编码器为 `55809b2470015f80315305bc5789672df92faf0eaa10bc5fda1e9887ca170ddb`。哈希与已有来源记录一致；哈希只确认文件身份，不证明预训练图片与 CUB 完全无重叠。

## 已有实验与核对

`outputs/cub_method_ablation_v1/runs/` 内有 DN4 的 1-shot、5-shot 各三个种子（42、43、44）的 `best.pt`、`history.json`、`metrics.json`；`outputs/cub_5shot_selection_v1/runs/` 有 5-shot 全局余弦 ProtoNet 和原始融合各三种子。元数据均标为 `validation_only`，预算为每种子 3 epoch × 30 训练 episode、固定 30 验证 episode；5-shot 三方法同种子的验证计划哈希一致。现有最佳验证准确率依次为：1-shot DN4 `0.63/0.67/0.73`；5-shot DN4 `0.85/0.91/0.87`、原始融合 `0.89/0.91/0.93`、全局 ProtoNet `0.91/0.92/0.95`。这些是各训练检查点的短训验证记录，不是最终测试，也不能从这些数字推断局部分支有效。

`reports/records/cub_fixed_feature_v1.json` 另存有 ImageNet 冻结特征在 CUB val、100 episode/种子的同任务比较；它只记录准确率。温度与马氏距离组合的验证记录在 `reports/records/cub_temperature_v1.json`、`cub_combination_v1.json`，两者不能当作单因素因果证据。上述记录已存在，本轮不得覆盖。

## 问题、缺口与本轮修复计划

1. `global_local` 直接将全局原型分数与局部余弦均值相加，分支分数范围不同；为新实验增加显式、可配置的分数尺度对齐，同时保留旧检查点的原始融合语义。
2. `local_descriptor_scores` 对空 query、非有限输入、support/query 设备或类型不一致等边界缺少清晰报错；增加验证及 5-way 1/5-shot、不同 query 数、CPU/GPU 适用性测试。
3. `engine/experiment.py` 即使 `--skip-test` 也会读取 test 清单哈希；本轮修正为完全不触碰 test 划分，并将新实验入口显式限制为 train/val。
4. 现有固定特征脚本只报告准确率，且旧融合没有尺度对齐。新增独立配置与可追溯验证脚本，在相同 val episode 上记录分支、融合准确率、NLL、ECE、macro-F1 和 seed/episode ID。
5. DN4 Top-k、融合权重只能根据 CUB val 选择；本轮的候选扫描与结果都标为**探索性验证**。同一验证任务既用于候选比较又用于挑选参数，没有独立确认能力。
6. 现有短训仅 90 训练 episode/种子，和较长预算实验不可直接合并。新轮次先核对已有元数据与运行可复现性，再做功能测试和初步配对比较；更充分的训练预算、跨预训练对照及最终测试留待后续。

审计后的实际复核：`scripts/recheck_prior_dn4_val.py` 在既有 30-episode 验证计划上重新推理 12 份旧检查点，逐项准确率与保存的 `best_val_accuracy` 一致；记录在 `outputs/cub_dn4_fusion_v1/prior_checkpoint_recheck.csv`。新建的配置、运行与结果见 `configs/dn4_fusion_v1.json`、`scripts/run_dn4_fusion_v1.py` 和 `DN4_FUSION_EXPERIMENT_REPORT.md`。

## 尚未完成的研究任务

独立冻结模型与超参数后的正式 CUB 未见类测试、CUB→NABirds 排除物种重叠后的测试、跨域性能下降结论均不在本轮范围。完整的局部细粒度误差归因仍需逐图人工核验；仅有类槽位混淆矩阵无法映射到固定物种。预训练来源对照虽有记录，训练配方和来源图像重叠风险仍是解释差异时的混杂变量。更大预算的三种子模型训练、独立验证集确认、以及 UMAP/t-SNE 图均不属于本轮已验证成果。
