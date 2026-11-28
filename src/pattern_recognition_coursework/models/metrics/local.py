"""DN4-style cosine nearest-neighbor matching from images to support classes."""

import torch
import torch.nn.functional as F

VALID_LOCAL_MODES = (
    "baseline",
    "query_norm_weighted",
    "support_centered",
    "support_norm_gate",
)


def _validate_local_inputs(
    support: torch.Tensor,
    query: torch.Tensor,
    n_way: int,
    k_shot: int,
    local_k: int,
    local_mode: str,
) -> int:
    if local_mode not in VALID_LOCAL_MODES:
        raise ValueError(f"未知局部匹配模式: {local_mode}")
    if support.ndim != 4 or query.ndim != 4 or support.shape[1] != query.shape[1]:
        raise ValueError("局部特征必须为通道数一致的四维张量")
    if support.shape[2:] != query.shape[2:]:
        raise ValueError("support/query 局部特征空间尺寸必须一致")
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 1
           for value in (n_way, k_shot)) or support.shape[0] != n_way * k_shot:
        raise ValueError("support 数量与 way/shot 不一致")
    if min(*support.shape[1:], *query.shape) < 1:
        raise ValueError("局部特征的图像数、通道和空间尺寸必须大于 0")
    if support.device != query.device or support.dtype != query.dtype:
        raise ValueError("support/query 的设备和数据类型必须相同")
    if not support.is_floating_point() or not torch.isfinite(support).all() or not torch.isfinite(query).all():
        raise ValueError("局部描述子必须是有限的浮点数")
    count = k_shot * support.shape[2] * support.shape[3]
    if isinstance(local_k, bool) or not isinstance(local_k, int) or not 1 <= local_k <= count:
        raise ValueError(f"local_k 必须在 1 与每类 support 描述子数 {count} 之间")
    return count


def _prepare_descriptors(
    support: torch.Tensor,
    query: torch.Tensor,
    local_mode: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if support.dtype in (torch.float16, torch.bfloat16):
        support, query = support.float(), query.float()
    s_flat = support.flatten(2).transpose(1, 2)  # [N_S, HW, C]
    q_flat = query.flatten(2).transpose(1, 2)    # [N_Q, HW, C]
    s_norms = s_flat.norm(dim=-1)                # [N_S, HW]
    q_norms = q_flat.norm(dim=-1)                # [N_Q, HW]

    if local_mode == "support_centered":
        mean_s = s_flat.reshape(-1, s_flat.shape[-1]).mean(dim=0, keepdim=True)
        s_proc = s_flat - mean_s.unsqueeze(0)
        q_proc = q_flat - mean_s.unsqueeze(0)
    else:
        s_proc = s_flat
        q_proc = q_flat

    s_unit = F.normalize(s_proc, dim=-1, eps=1e-12)
    q_unit = F.normalize(q_proc, dim=-1, eps=1e-12)

    hw = q_flat.shape[1]
    if local_mode == "query_norm_weighted":
        w_q = q_norms / q_norms.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    elif local_mode == "support_norm_gate":
        # Threshold derived strictly from support set feature norm statistics (median).
        thresh = s_norms.detach().median()
        excess = (q_norms - thresh).clamp_min(0.0)
        denom = excess.sum(dim=-1, keepdim=True)
        fallback = q_norms / q_norms.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        w_q = torch.where(denom > 1e-6, excess / denom.clamp_min(1e-12), fallback)
    else:
        w_q = torch.full_like(q_norms, 1.0 / hw)
    return s_unit, q_unit, s_norms, q_norms, w_q


def local_descriptor_scores(
    support: torch.Tensor,
    query: torch.Tensor,
    n_way: int,
    k_shot: int,
    local_k: int = 3,
    local_mode: str = "baseline",
) -> torch.Tensor:
    """Return local matching scores, pooling support patches per class.

    Inputs are [images, channels, height, width]. Each query patch retrieves its
    k nearest descriptors from all support images of a candidate class.
    Supported single-factor modes:
    - ``baseline``: uniform average over HW query patches of top-k cosine similarities.
    - ``query_norm_weighted``: weight query patches by normalized L2 activation norm.
    - ``support_centered``: subtract support-set mean descriptor before L2 normalization.
    - ``support_norm_gate``: suppress query patches below support-set median L2 norm.
    """
    count = _validate_local_inputs(support, query, n_way, k_shot, local_k, local_mode)
    s_unit, q_unit, _, _, w_q = _prepare_descriptors(support, query, local_mode)
    classes = s_unit.reshape(n_way, count, s_unit.shape[-1])
    if local_mode in ("baseline", "support_centered"):
        return torch.stack([
            (q_unit @ descriptors.T).topk(local_k, dim=-1).values.mean(dim=(-1, -2))
            for descriptors in classes
        ], dim=-1)
    return torch.stack([
        ((q_unit @ descriptors.T).topk(local_k, dim=-1).values.mean(dim=-1) * w_q).sum(dim=-1)
        for descriptors in classes
    ], dim=-1)


def diagnose_local_episode(
    support: torch.Tensor,
    query: torch.Tensor,
    n_way: int,
    k_shot: int,
    local_k: int = 3,
    local_mode: str = "baseline",
) -> dict[str, torch.Tensor]:
    """Return detailed patch-level similarities, indices, norms and weights for diagnostics."""
    count = _validate_local_inputs(support, query, n_way, k_shot, local_k, local_mode)
    s_unit, q_unit, s_norms, q_norms, w_q = _prepare_descriptors(support, query, local_mode)
    classes = s_unit.reshape(n_way, count, s_unit.shape[-1])
    topk_vals_list = []
    topk_inds_list = []
    patch_scores_list = []
    class_scores_list = []
    for descriptors in classes:
        sim = q_unit @ descriptors.T  # [N_Q, HW, count]
        vals, inds = sim.topk(local_k, dim=-1)  # [N_Q, HW, local_k]
        patch_score = vals.mean(dim=-1)         # [N_Q, HW]
        topk_vals_list.append(vals)
        topk_inds_list.append(inds)
        patch_scores_list.append(patch_score)
        class_scores_list.append((patch_score * w_q).sum(dim=-1))
    return {
        "scores": torch.stack(class_scores_list, dim=-1),           # [N_Q, n_way]
        "patch_class_scores": torch.stack(patch_scores_list, dim=-1),  # [N_Q, HW, n_way]
        "topk_similarities": torch.stack(topk_vals_list, dim=2),    # [N_Q, HW, n_way, local_k]
        "topk_indices": torch.stack(topk_inds_list, dim=2),         # [N_Q, HW, n_way, local_k]
        "query_norms": q_norms,                                     # [N_Q, HW]
        "support_norms": s_norms,                                   # [N_S, HW]
        "query_weights": w_q,                                       # [N_Q, HW]
    }
