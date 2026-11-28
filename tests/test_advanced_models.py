import pytest
import torch
from torch import nn

from pattern_recognition_coursework.models.few_shot import FewShotModel
from pattern_recognition_coursework.models.metrics.local import (
    VALID_LOCAL_MODES,
    diagnose_local_episode,
    local_descriptor_scores,
)
from pattern_recognition_coursework.models.metrics.episode import prototype_scores
from pattern_recognition_coursework.models.backbones.resnet import make_backbone, spatial_features
from pattern_recognition_coursework.engine.experiment import configure_trainable_scope


def test_local_matching_uses_support_class_descriptors():
    support = torch.tensor([[[[1., 1.]], [[0., 0.]]],
                            [[[0., 0.]], [[1., 1.]]]])
    query = torch.tensor([[[[1., 1.]], [[0., 0.]]],
                          [[[0., 0.]], [[1., 1.]]]])
    scores = local_descriptor_scores(support, query, n_way=2, k_shot=1, local_k=1)
    assert scores.argmax(dim=1).tolist() == [0, 1]
    with pytest.raises(ValueError, match="local_k"):
        local_descriptor_scores(support, query, 2, 1, local_k=3)


@pytest.mark.parametrize("shot,queries,k", [(1, 1, 1), (1, 3, 3), (5, 1, 5), (5, 3, 7)])
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_dn4_five_way_spatial_descriptors(shot, queries, k, device):
    # 224px ResNet-18 features: 49 local 512-d descriptors per image.
    base = torch.eye(5, 512, device=device).view(5, 512, 1, 1).expand(-1, -1, 7, 7)
    support = base.repeat_interleave(shot, dim=0)
    query = base.repeat_interleave(queries, dim=0)
    scores = local_descriptor_scores(support, query, 5, shot, k)
    assert scores.shape == (5 * queries, 5)
    assert scores.argmax(dim=1).tolist() == [i for i in range(5) for _ in range(queries)]
    assert torch.isfinite(scores).all()


@pytest.mark.parametrize("local_mode", VALID_LOCAL_MODES)
def test_single_factor_local_modes_and_diagnostics(local_mode):
    torch.manual_seed(0)
    support = torch.rand(5, 32, 7, 7, requires_grad=True)
    query = torch.rand(5, 32, 7, 7, requires_grad=True)
    scores = local_descriptor_scores(support, query, 5, 1, local_k=3, local_mode=local_mode)
    diag = diagnose_local_episode(support, query, 5, 1, local_k=3, local_mode=local_mode)
    assert scores.shape == (5, 5)
    torch.testing.assert_close(scores, diag["scores"])
    assert diag["patch_class_scores"].shape == (5, 49, 5)
    assert diag["topk_similarities"].shape == (5, 49, 5, 3)
    assert diag["topk_indices"].shape == (5, 49, 5, 3)
    assert diag["query_norms"].shape == (5, 49)
    assert diag["support_norms"].shape == (5, 49)
    assert torch.allclose(diag["query_weights"].sum(dim=-1), torch.ones(5), atol=1e-5)
    scores.square().sum().backward()
    assert support.grad is not None and torch.isfinite(support.grad).all()
    assert query.grad is not None and torch.isfinite(query.grad).all()


def test_norm_weighted_and_gated_modes_suppress_low_norm_background_patches():
    # Two classes (n_way=2, k_shot=1, 1x2 spatial grid: patch 0=foreground, patch 1=background)
    # Class 0 has foreground [1, 0] and distracting background [0, 1].
    # Class 1 has foreground [-1, 0] and distracting background [0, 1].
    support = torch.tensor([
        [[[10.0, 0.0]], [[0.0, 0.1]]],   # Class 0: high-norm FG [10,0], low-norm BG [0,0.1]
        [[[-10.0, 0.0]], [[0.0, 0.1]]],  # Class 1: high-norm FG [-10,0], low-norm BG [0,0.1]
    ])  # shape [2, 2, 1, 2]
    # Query from Class 0 has high-norm FG [10, 0] (matches Class 0 FG with cos=1.0)
    # and tiny-norm BG [-0.01, 0.05] (matches Class 1 better at patch 1).
    query = torch.tensor([
        [[[10.0, -0.05]], [[0.0, 0.02]]],
    ])  # shape [1, 2, 1, 2]
    s_norm = local_descriptor_scores(support, query, 2, 1, local_k=1, local_mode="query_norm_weighted")
    s_gate = local_descriptor_scores(support, query, 2, 1, local_k=1, local_mode="support_norm_gate")
    assert s_norm[0, 0] > s_norm[0, 1]
    assert s_gate[0, 0] > s_gate[0, 1]


def test_dn4_rejects_invalid_descriptors():
    support = torch.randn(5, 512, 7, 7)
    query = torch.randn(5, 512, 7, 7)
    with pytest.raises(ValueError, match="local_k"):
        local_descriptor_scores(support, query, 5, 1, 50)
    with pytest.raises(ValueError, match="未知局部匹配模式"):
        local_descriptor_scores(support, query, 5, 1, 3, local_mode="invalid")
    with pytest.raises(ValueError, match="通道数"):
        local_descriptor_scores(support, query[:, :511], 5, 1, 1)
    with pytest.raises(ValueError, match="图像数"):
        local_descriptor_scores(support, query[:0], 5, 1, 1)
    with pytest.raises(ValueError, match="有限"):
        local_descriptor_scores(support, query.fill_(float("nan")), 5, 1, 1)


def test_resnet18_retains_512_by_7_by_7_map():
    backbone = make_backbone(pretrained=False).eval()
    with torch.inference_mode():
        features = spatial_features(backbone, torch.zeros(1, 3, 224, 224))
    assert features.shape == (1, 512, 7, 7)


def test_fusion_aligns_branch_scores_and_preserves_legacy_mode():
    embeddings = torch.randn(10, 512, 2, 2)
    support, query = embeddings[:5], embeddings[5:]
    global_scores = prototype_scores(support.mean((-1, -2)), query.mean((-1, -2)), 5, 1, "cosine")
    local_scores = local_descriptor_scores(support, query, 5, 1, 3)
    raw = FewShotModel("global_local", metric="cosine", local_weight=0.25)
    aligned = FewShotModel("global_local", metric="cosine", local_weight=0.25,
                           fusion_scale="class_zscore")
    torch.testing.assert_close(raw.classify_embeddings(embeddings, 5, 1, 1),
                               0.75 * global_scores + 0.25 * local_scores)
    expected = (0.75 * aligned._align_class_scores(global_scores)
                + 0.25 * aligned._align_class_scores(local_scores))
    torch.testing.assert_close(aligned.classify_embeddings(embeddings, 5, 1, 1), expected)
    assert torch.isfinite(expected).all()
    train_features = embeddings.detach().requires_grad_(True)
    aligned.classify_embeddings(train_features, 5, 1, 1).square().sum().backward()
    assert train_features.grad is not None and torch.isfinite(train_features.grad).all()


def test_global_local_classifier_and_context_have_finite_gradients():
    local = FewShotModel("global_local", metric="cosine", local_k=1, local_weight=0.5)
    spatial = torch.randn(4, 512, 2, 2, requires_grad=True)
    scores = local.classify_embeddings(spatial, n_way=2, k_shot=1, n_query=1)
    assert scores.shape == (2, 2)
    scores.sum().backward()
    assert torch.isfinite(spatial.grad).all()

    context = FewShotModel("matchingnet_fce", fce_steps=2)
    context.backbone = nn.Identity()
    embedded = torch.randn(4, 512, requires_grad=True)
    log_probabilities = context(embedded, 2, 1, 1)
    assert torch.allclose(log_probabilities.exp().sum(dim=1), torch.ones(2), atol=1e-5)
    log_probabilities[:, 0].sum().backward()
    assert torch.isfinite(embedded.grad).all()


def test_linear_adapter_starts_as_identity_and_can_train():
    model = FewShotModel("protonet", adapter=True)
    model.backbone = nn.Identity()
    embedded = torch.randn(4, 512)
    torch.testing.assert_close(model.encode(embedded), embedded)
    loss = model(embedded, 2, 1, 1).square().sum()
    loss.backward()
    assert model.adapter.weight.grad is not None
    assert torch.isfinite(model.adapter.weight.grad).all()


def test_adapter_scope_trains_fce_context_but_freezes_backbone():
    model = FewShotModel("matchingnet_fce", adapter=True, fce_steps=2)
    names = configure_trainable_scope(model, "adapter")
    assert names
    assert all(not name.startswith("backbone.") for name in names)
    assert any(name.startswith("adapter.") for name in names)
    assert any(name.startswith("context.") for name in names)
