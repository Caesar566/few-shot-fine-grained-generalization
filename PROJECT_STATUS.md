# 工程目录与进度（2026-11-13）

## 目录导航

| 位置 | 内容 |
| --- | --- |
| [src/](src/) | 数据读取、episode 采样、模型、训练与评估实现 |
| [scripts/](scripts/README.md) | 实验运行、数据审计及逐图错误导出 |
| [configs/](configs/) | 冻结特征比较、局部诊断、消融与统一训练配置 |
| [tests/](tests/README.md) | 单元和流程测试 |
| [data/](data/README.md) | 原始数据、划分清单、预训练权重缓存 |
| [docs/](docs/README.md) | 开题报告、评估与 NABirds 物种审核协议 |
| [reports/](reports/README.md) | 报告导航、研究记录及可随代码版本管理的汇总 |
| [outputs/](outputs/README.md) | 本地检查点、episode 计划、运行日志与逐图明细，默认由 Git 忽略 |

## 当前进度

- CUB 的 train/val/test 分别为 100/50/50 类，图像数为 5,890/2,947/2,951。第一轮历史测试保留在 [CUB 第一轮实验](reports/cub_study_v1.md)。
- CUB 验证阶段已有初始化、距离、适配范围、Matching Networks、Meta-Baseline、局部匹配与融合对照。统一训练覆盖 8 种模型、两种 shot 和三个种子，共 48 份检查点。详见 [统一训练档案](FINAL_EXPERIMENT_INDEX.md)。
- 2026-11-13 复跑全局 ProtoNet 与范数门控融合的 12 份检查点，准确率均与保存记录一致。共导出 144 条错误记录，涉及 134 张图像。1-shot 融合纠正 13 次、新增 6 次错误，5-shot 分别为 4 次和 1 次。两组配对 95% 置信区间均包含零。详见 [错误分析](reports/cub_candidate_error_analysis_2026-11-13.md)。

## 待完成

- 对候选模型的错误样本做人工归因，补充最近全局原型和局部描述子近邻证据。
- 外部预训练图像重叠率仍缺少源图像核查。已有权重来源和核查边界见 [预训练审计](reports/cub_pretraining_audit_2026-11-05.md)。
- CUB 历史测试已用于研究比较。新的独立确认需要满足 [独立评估协议](docs/independent_eval_protocol.md) 的数据条件。NABirds 测试当前排除。
