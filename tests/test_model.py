"""Kiểm thử nhanh trên CPU cho SquareNet trong chessvision/model.py."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from chessvision.model import (
    ACTIVATIONS,
    BACKBONES,
    ModelConfig,
    SquareNet,
    build_model,
    count_parameters,
)


@pytest.mark.parametrize("backbone", BACKBONES)
@pytest.mark.parametrize("activation", sorted(ACTIVATIONS))
def test_squarenet_forward_shape(backbone: str, activation: str) -> None:
    model = SquareNet(backbone=backbone, activation=activation)
    x = torch.randn(2, 3, 64, 64)
    logits = model(x)
    assert logits.shape == (2, 3)


@pytest.mark.parametrize("backbone", BACKBONES)
def test_freeze_policies_and_parameter_count(backbone: str) -> None:
    model = SquareNet(backbone=backbone, freeze="none")
    total = count_parameters(model)
    assert total > 0
    assert count_parameters(model, trainable_only=True) == total

    model.apply_freeze("all_but_head")
    head_params = count_parameters(model.head)
    assert count_parameters(model, trainable_only=True) == head_params
    assert all(not p.requires_grad for p in model.blocks.parameters())
    assert all(p.requires_grad for p in model.head.parameters())

    model.apply_freeze("first_n_blocks", freeze_n=2)
    trainable_partial = count_parameters(model, trainable_only=True)
    assert head_params < trainable_partial < total
    assert all(not p.requires_grad for p in model.blocks[0].parameters())
    assert all(not p.requires_grad for p in model.blocks[1].parameters())
    assert all(p.requires_grad for p in model.blocks[-1].parameters())

    # freeze_n vượt quá số khối vẫn an toàn và giữ nguyên head
    model.apply_freeze("first_n_blocks", freeze_n=99)
    assert count_parameters(model, trainable_only=True) == head_params


def test_build_model_and_init_from(tmp_path: Path) -> None:
    default_model = build_model()
    assert isinstance(default_model, SquareNet)
    assert default_model.backbone_name == "small_cnn"

    cfg_model = build_model(ModelConfig(backbone="small_cnn", activation="gelu"))
    ckpt_path = tmp_path / "weights.pt"
    torch.save({"model_state_dict": cfg_model.state_dict()}, ckpt_path)

    loaded = build_model(
        {
            "model": {
                "backbone": "small_cnn",
                "activation": "gelu",
                "freeze": "all_but_head",
                "init_from": str(ckpt_path),
            }
        }
    )
    for k, v in cfg_model.state_dict().items():
        assert torch.equal(loaded.state_dict()[k], v)
    assert count_parameters(loaded, trainable_only=True) == count_parameters(loaded.head)


def test_validation_errors() -> None:
    with pytest.raises(ValueError, match="Unknown backbone"):
        SquareNet(backbone="unknown")
    with pytest.raises(ValueError, match="Unknown activation"):
        SquareNet(activation="unknown")
    with pytest.raises(ValueError, match="Unknown freeze policy"):
        SquareNet(freeze="unknown")
    with pytest.raises(ValueError, match="freeze_n"):
        SquareNet(freeze="first_n_blocks", freeze_n=-1)
    with pytest.raises(ValueError, match="Expected input tensor"):
        SquareNet()(torch.randn(2, 1, 64, 64))


def test_pretrained_default_and_model_config_persistence() -> None:
    cfg = ModelConfig()
    assert cfg.pretrained is False

    model = build_model()
    assert model.pretrained is False
    assert model.model_config["pretrained"] is False
    assert model.model_config == {
        "backbone": "small_cnn",
        "activation": "relu",
        "freeze": "none",
        "freeze_n": 0,
        "num_classes": 3,
        "pretrained": False,
    }

    model_true = build_model({"model": {"backbone": "small_cnn", "pretrained": True}})
    assert model_true.pretrained is True
    assert model_true.model_config["pretrained"] is True


@pytest.mark.parametrize(
    ("backbone", "weights_attr"),
    [
        ("mobilenet_v3_small", "MobileNet_V3_Small_Weights"),
        ("resnet18", "ResNet18_Weights"),
    ],
)
def test_pretrained_requests_imagenet_weights_before_freezing(
    monkeypatch: pytest.MonkeyPatch,
    backbone: str,
    weights_attr: str,
) -> None:
    from types import SimpleNamespace

    import chessvision.model as model_mod

    seen_weights: list[object] = []
    sentinel_mobilenet = object()
    sentinel_resnet = object()

    class _FakeMobileNet(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.features = torch.nn.Sequential(
                torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3, padding=1), torch.nn.ReLU()),
                torch.nn.Sequential(torch.nn.Conv2d(8, 16, 3, padding=1), torch.nn.ReLU()),
            )
            self.classifier = torch.nn.Sequential(torch.nn.Linear(16, 10))

    class _FakeResNet(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv1 = torch.nn.Conv2d(3, 8, 3, padding=1)
            self.bn1 = torch.nn.BatchNorm2d(8)
            self.relu = torch.nn.ReLU()
            self.maxpool = torch.nn.MaxPool2d(2)
            self.layer1 = torch.nn.Sequential(torch.nn.Conv2d(8, 8, 3, padding=1), torch.nn.ReLU())
            self.layer2 = torch.nn.Sequential(torch.nn.Conv2d(8, 8, 3, padding=1), torch.nn.ReLU())
            self.layer3 = torch.nn.Sequential(torch.nn.Conv2d(8, 8, 3, padding=1), torch.nn.ReLU())
            self.layer4 = torch.nn.Sequential(torch.nn.Conv2d(8, 16, 3, padding=1), torch.nn.ReLU())
            self.fc = torch.nn.Linear(16, 10)

    def fake_mobilenet(*, weights: object = None) -> torch.nn.Module:
        seen_weights.append(weights)
        return _FakeMobileNet()

    def fake_resnet(*, weights: object = None) -> torch.nn.Module:
        seen_weights.append(weights)
        return _FakeResNet()

    fake_tv = SimpleNamespace(
        MobileNet_V3_Small_Weights=SimpleNamespace(DEFAULT=sentinel_mobilenet),
        ResNet18_Weights=SimpleNamespace(DEFAULT=sentinel_resnet),
        mobilenet_v3_small=fake_mobilenet,
        resnet18=fake_resnet,
    )
    monkeypatch.setattr(model_mod, "_tv_models", fake_tv)
    expected_weights = getattr(fake_tv, weights_attr).DEFAULT

    unpretrained = build_model({"backbone": backbone, "freeze": "all_but_head"})
    assert seen_weights[-1] is None
    assert unpretrained.model_config["pretrained"] is False

    pretrained = build_model(
        {
            "backbone": backbone,
            "freeze": "all_but_head",
            "pretrained": True,
        }
    )
    assert seen_weights[-1] is expected_weights
    assert pretrained.model_config["pretrained"] is True
    assert all(not p.requires_grad for p in pretrained.blocks.parameters())
    assert all(p.requires_grad for p in pretrained.head.parameters())
    assert count_parameters(pretrained, trainable_only=True) == count_parameters(pretrained.head)
