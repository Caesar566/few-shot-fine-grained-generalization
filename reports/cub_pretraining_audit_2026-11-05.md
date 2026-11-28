# 预训练权重核验边界

本机三份实际文件的 SHA256 已与工程来源记录核对一致：ImageNet 监督 ResNet-18 为 `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`；SimCLR 原始检查点为 `4a50dfd4f78f83b8eba1a7c358cd0a476a9da1cf5579b7cf01a2051597ca217a`；提取的 SimCLR 编码器为 `55809b2470015f80315305bc5789672df92faf0eaa10bc5fda1e9887ca170ddb`。具体来源与提取方式见 [记录](records/simclr_weight_provenance.json)。这确认本地实验使用的权重身份，没有核实预训练图像名单。

当前工程没有两份预训练数据集的逐图像清单或图像哈希，因此**不能判断** ImageNet 派生训练图像与 CUB 是否有同源、近重复或完全重复。CUB 内三组的精确重复审计也不能代替该检查。正式报告应将预训练数据可能与 CUB 图像来源重合作为未量化偏差；若以后获得可审计的预训练清单，再分别检查精确哈希、感知近重复和来源/摄影者重叠，并记录不能匹配的比例。不能把权重哈希一致误写成数据无泄漏证明。

2026-11-05 复核公开来源：[SimCLR 作者模型卡](https://huggingface.co/DM-Diaz/SimCLR-ResNet18-ImageNet1K)明确称训练图像来自 `evanarlian/imagenet_1k_resized_256` 的 train split；[该数据集页面](https://huggingface.co/datasets/evanarlian/imagenet_1k_resized_256)显示 train 约 128 万行、Parquet 格式，没有提供可直接与 CUB 逐图比对的公开哈希清单。[TorchVision 官方 ResNet-18 文档](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.resnet18.html)确认 `IMAGENET1K_V1` 权重版本及推理预处理，但也没有提供该权重训练图像的逐项哈希。因此目前的“未查出重叠”不能写作“没有重叠”。

已新增 `scripts/check_pretraining_overlap.py`：取得可合法使用的预训练图像后，传入 `--reference <本地图像目录>` 即可与 CUB 图像计算 SHA256 精确重复和 64 位 dHash 近重复候选；候选需人工看图确认。工具用 CUB 中已知的两份字节相同图像做了 1 对 1 自检，正确报告 1 个精确匹配，结果见 [工具自检](records/overlap_tool_smoke_v1.json)。这是工具验证，**不是预训练图像重叠结果**。完整 ImageNet 图像集仍未取得；不为这一步盲目下载约百万张图像。
