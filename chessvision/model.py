#AI!: GIải thích code dưới đây;
"""Mô hình SquareNet cấu hình được cho phân loại 3 lớp ô cờ (0=trống, 1=trắng, 2=đen)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch
from torch import nn

try:
    from torchvision import models as _tv_models
except ImportError:  # shortcut: fallback thuần PyTorch khi chưa cài torchvision
    _tv_models = None

ACTIVATIONS: dict[str, type[nn.Module]] = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "silu": nn.SiLU,
    "leaky_relu": nn.LeakyReLU,
    "mish": nn.Mish,
}

BACKBONES: tuple[str, ...] = ("small_cnn", "mobilenet_v3_small", "resnet18")
FREEZE_POLICIES: tuple[str, ...] = ("none", "all_but_head", "first_n_blocks")

_REPLACEABLE_ACTS = (
    nn.ReLU,
    nn.ReLU6,
    nn.Hardswish,
    nn.SiLU,
    nn.GELU,
    nn.LeakyReLU,
    nn.Mish,
)


@dataclass(frozen=True)
class ModelConfig:
    """Cấu hình khởi tạo SquareNet đọc từ YAML hoặc truyền trực tiếp."""

    backbone: str = "small_cnn"
    activation: str = "relu"
    freeze: str = "none"
    freeze_n: int = 0
    num_classes: int = 3
    pretrained: bool = False
    imagenet_norm: bool | None = None
    init_from: str | None = None


def _make_activation(name: str) -> nn.Module:
    if name not in ACTIVATIONS:
        raise ValueError(f"Unknown activation: {name!r}. Choose from {sorted(ACTIVATIONS)}")
    return ACTIVATIONS[name]()


def _replace_activations(module: nn.Module, activation: str) -> None:
    """Thay thế các lớp kích hoạt mặc định trong backbone bằng activation cấu hình."""
    for child_name, child in module.named_children():
        if isinstance(child, _REPLACEABLE_ACTS):
            setattr(module, child_name, _make_activation(activation))
        else:
            _replace_activations(child, activation)


class _ResidualBlock(nn.Module):
    """Khối cơ bản cho nhánh fallback ResNet-18 thuần PyTorch."""

    def __init__(self, in_ch: int, out_ch: int, activation: str, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act1 = _make_activation(activation)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act2 = _make_activation(activation)
        self.downsample: nn.Module = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if stride != 1 or in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act2(out + self.downsample(x))


class _InvertedResidual(nn.Module):
    """Khối tách chiều sâu cho nhánh fallback MobileNetV3-Small thuần PyTorch."""

    def __init__(
        self, in_ch: int, hidden_ch: int, out_ch: int, activation: str, stride: int = 1
    ) -> None:
        super().__init__()
        self.use_res = stride == 1 and in_ch == out_ch
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, hidden_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_ch),
            _make_activation(activation),
            nn.Conv2d(
                hidden_ch,
                hidden_ch,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=hidden_ch,
                bias=False,
            ),
            nn.BatchNorm2d(hidden_ch),
            _make_activation(activation),
            nn.Conv2d(hidden_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        return x + out if self.use_res else out


def _build_small_cnn(activation: str) -> tuple[nn.ModuleList, int]:
    blocks = nn.ModuleList(
        [
            nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(16),
                _make_activation(activation),
                nn.MaxPool2d(2),
            ),
            nn.Sequential(
                nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                _make_activation(activation),
                nn.MaxPool2d(2),
            ),
            nn.Sequential(
                nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(64),
                _make_activation(activation),
            ),
        ]
    )
    return blocks, 64


def _build_mobilenet_v3_small(activation: str, pretrained: bool = False) -> tuple[nn.ModuleList, int]:
    if _tv_models is not None:
        weights = _tv_models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        net = _tv_models.mobilenet_v3_small(weights=weights)
        _replace_activations(net.features, activation)
        blocks = nn.ModuleList(list(net.features.children()))
        out_ch = int(net.classifier[0].in_features)
        return blocks, out_ch

    if pretrained:
        raise RuntimeError("torchvision is required to load pretrained weights for mobilenet_v3_small")

    # Fallback thuần PyTorch giữ cấu trúc khối tách chiều sâu tương đương
    blocks = nn.ModuleList(
        [
            nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(16),
                _make_activation(activation),
            ),
            _InvertedResidual(16, 16, 16, activation, stride=2),
            _InvertedResidual(16, 48, 24, activation, stride=2),
            _InvertedResidual(24, 72, 24, activation, stride=1),
            _InvertedResidual(24, 96, 48, activation, stride=2),
            _InvertedResidual(48, 144, 96, activation, stride=1),
        ]
    )
    return blocks, 96


def _build_resnet18(activation: str, pretrained: bool = False) -> tuple[nn.ModuleList, int]:
    if _tv_models is not None:
        weights = _tv_models.ResNet18_Weights.DEFAULT if pretrained else None
        net = _tv_models.resnet18(weights=weights)
        _replace_activations(net, activation)
        stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        blocks = nn.ModuleList([stem, net.layer1, net.layer2, net.layer3, net.layer4])
        return blocks, int(net.fc.in_features)

    if pretrained:
        raise RuntimeError("torchvision is required to load pretrained weights for resnet18")

    # Fallback thuần PyTorch giữ đủ 5 khối: stem + 4 tầng residual
    stem = nn.Sequential(
        nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(64),
        _make_activation(activation),
        nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
    )
    layer1 = nn.Sequential(
        _ResidualBlock(64, 64, activation, stride=1),
        _ResidualBlock(64, 64, activation, stride=1),
    )
    layer2 = nn.Sequential(
        _ResidualBlock(64, 128, activation, stride=2),
        _ResidualBlock(128, 128, activation, stride=1),
    )
    layer3 = nn.Sequential(
        _ResidualBlock(128, 256, activation, stride=2),
        _ResidualBlock(256, 256, activation, stride=1),
    )
    layer4 = nn.Sequential(
        _ResidualBlock(256, 512, activation, stride=2),
        _ResidualBlock(512, 512, activation, stride=1),
    )
    return nn.ModuleList([stem, layer1, layer2, layer3, layer4]), 512


class SquareNet(nn.Module):
    """Mạng phân loại ô cờ 3x64x64 -> 3 lớp logits với backbone, activation và freeze cấu hình được."""

    def __init__(
        self,
        backbone: str = "small_cnn",
        activation: str = "relu",
        freeze: str = "none",
        freeze_n: int = 0,
        num_classes: int = 3,
        pretrained: bool = False,
        imagenet_norm: bool | None = None,
    ) -> None:
        super().__init__()
        if backbone not in BACKBONES:
            raise ValueError(f"Unknown backbone: {backbone!r}. Choose from {BACKBONES}")
        if activation not in ACTIVATIONS:
            raise ValueError(f"Unknown activation: {activation!r}. Choose from {sorted(ACTIVATIONS)}")
        if freeze not in FREEZE_POLICIES:
            raise ValueError(f"Unknown freeze policy: {freeze!r}. Choose from {FREEZE_POLICIES}")
        if freeze_n < 0:
            raise ValueError(f"freeze_n must be >= 0, got {freeze_n}")
        if num_classes <= 0:
            raise ValueError(f"num_classes must be > 0, got {num_classes}")

        self.backbone_name = backbone
        self.activation_name = activation
        self.freeze_policy = freeze
        self.freeze_n = freeze_n
        self.num_classes = num_classes
        self.pretrained = bool(pretrained)
        self.imagenet_norm = bool(self.pretrained if imagenet_norm is None else imagenet_norm)
        self.register_buffer(
            "_imgnet_mean",
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "_imgnet_std",
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

        if backbone == "small_cnn":
            self.blocks, out_channels = _build_small_cnn(activation)
        elif backbone == "mobilenet_v3_small":
            self.blocks, out_channels = _build_mobilenet_v3_small(activation, pretrained=self.pretrained)
        else:
            self.blocks, out_channels = _build_resnet18(activation, pretrained=self.pretrained)

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(out_channels, num_classes)
        self.apply_freeze(freeze, freeze_n)

    @property
    def model_config(self) -> dict[str, Any]:
        """Trả về cấu hình mô hình để lưu kèm checkpoint."""
        cfg: dict[str, Any] = {
            "backbone": self.backbone_name,
            "activation": self.activation_name,
            "freeze": self.freeze_policy,
            "freeze_n": self.freeze_n,
            "num_classes": self.num_classes,
            "pretrained": self.pretrained,
        }
        if self.imagenet_norm:
            cfg["imagenet_norm"] = True
        return cfg

    def apply_freeze(self, freeze: str = "none", freeze_n: int = 0) -> None:
        """Áp dụng chính sách đóng băng tham số lên các khối backbone và lớp head."""
        if freeze not in FREEZE_POLICIES:
            raise ValueError(f"Unknown freeze policy: {freeze!r}. Choose from {FREEZE_POLICIES}")
        if freeze_n < 0:
            raise ValueError(f"freeze_n must be >= 0, got {freeze_n}")

        self.freeze_policy = freeze
        self.freeze_n = freeze_n

        # Mở khóa toàn bộ trước khi áp dụng chính sách mới
        for param in self.parameters():
            param.requires_grad = True

        if freeze == "all_but_head":
            for param in self.blocks.parameters():
                param.requires_grad = False
        elif freeze == "first_n_blocks":
            limit = min(freeze_n, len(self.blocks))
            for block in self.blocks[:limit]:
                for param in block.parameters():
                    param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(f"Expected input tensor of shape (N, 3, H, W), got {tuple(x.shape)}")
        if self.imagenet_norm:
            mean = self._imgnet_mean.to(dtype=x.dtype, device=x.device)
            std = self._imgnet_std.to(dtype=x.dtype, device=x.device)
            x = (x - mean) / std
        for block in self.blocks:
            x = block(x)
        return self.head(self.pool(x).flatten(1))


def build_model(config: ModelConfig | Mapping[str, Any] | None = None) -> SquareNet:
    """Khởi tạo SquareNet từ ModelConfig hoặc dict cấu hình (hỗ trợ cả dict có khóa 'model')."""
    if config is None:
        cfg = ModelConfig()
    elif isinstance(config, ModelConfig):
        cfg = config
    elif isinstance(config, Mapping):
        section = config["model"] if "model" in config and isinstance(config["model"], Mapping) else config
        pretrained_val = bool(section.get("pretrained", False))
        raw_inorm = section.get("imagenet_norm")
        cfg = ModelConfig(
            backbone=str(section.get("backbone", "small_cnn")),
            activation=str(section.get("activation", "relu")),
            freeze=str(section.get("freeze", "none")),
            freeze_n=int(section.get("freeze_n", 0)),
            num_classes=int(section.get("num_classes", 3)),
            pretrained=pretrained_val,
            imagenet_norm=None if raw_inorm is None else bool(raw_inorm),
            init_from=section.get("init_from"),
        )
    else:
        raise TypeError(f"Unsupported config type: {type(config).__name__}")

    model = SquareNet(
        backbone=cfg.backbone,
        activation=cfg.activation,
        freeze=cfg.freeze,
        freeze_n=cfg.freeze_n,
        num_classes=cfg.num_classes,
        pretrained=cfg.pretrained,
        imagenet_norm=cfg.imagenet_norm,
    )
    if cfg.init_from:
        raw_state = torch.load(cfg.init_from, map_location="cpu", weights_only=True)
        if isinstance(raw_state, Mapping):
            if cfg.imagenet_norm is None and isinstance(raw_state.get("model_config"), Mapping):
                model.imagenet_norm = bool(raw_state["model_config"].get("imagenet_norm", False))
            state = raw_state.get("model_state_dict", raw_state.get("state_dict", raw_state))
        else:
            state = raw_state
        model.load_state_dict(state)
        model.apply_freeze(cfg.freeze, cfg.freeze_n)
    return model


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    """Đếm tổng số tham số (hoặc chỉ tham số có requires_grad=True) của mô hình."""
    return sum(p.numel() for p in model.parameters() if not trainable_only or p.requires_grad)
