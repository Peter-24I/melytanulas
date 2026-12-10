from pathlib import Path

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

VEHICLE_CLASSES = (
    "Személyautó",
    "Furgon",
    "Teherautó",
    "Autóbusz",
    "Motorkerékpár",
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class CustomVehicleCNN(nn.Module):
    """5 konvolúciós blokkból álló saját CNN (BatchNorm, GAP, Dropout, Kaiming init)."""

    def __init__(self, num_classes: int = 5, dropout: float = 0.35):
        super().__init__()

        def conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
            )

        self.block1 = conv_block(3, 32)
        self.block2 = conv_block(32, 64)
        self.block3 = conv_block(64, 128)
        self.block4 = conv_block(128, 256)
        self.block5 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        return self.pool(x).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.pool(x)
        return self.classifier(x)


def create_vehicle_model(
    arch: str,
    num_classes: int = len(VEHICLE_CLASSES),
    pretrained: bool = True,
    dropout: float = 0.3,
) -> nn.Module:
    if arch == "custom_cnn":
        return CustomVehicleCNN(num_classes=num_classes, dropout=dropout)
    return timm.create_model(
        arch,
        pretrained=pretrained,
        num_classes=num_classes,
        drop_rate=dropout,
    )


def build_eval_transform(img_size: int = 224, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


def get_gradcam_target_layer(model: nn.Module, arch: str) -> nn.Module:
    """Visszaadja az utolsó térbeli konvolúciós réteget a Grad-CAM-hez."""
    if arch == "custom_cnn":
        return model.block5
    if hasattr(model, "conv_head"):
        return model.conv_head
    if hasattr(model, "stages"):
        return model.stages[-1]
    if hasattr(model, "layer4"): 
        return model.layer4

    last_conv = None
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
    if last_conv is None:
        raise ValueError(f"Nem található konvolúciós réteg a Grad-CAM-hez: {arch}")
    return last_conv


def predict_with_gradcam(
    model: nn.Module,
    arch: str,
    rgb_image: np.ndarray,
    class_names: tuple[str, ...],
    transform,
    device: torch.device,
) -> tuple[str, dict[str, float], np.ndarray]:
    """Osztályozás + natív PyTorch Grad-CAM hőtérkép előállítása egyetlen RGB képre."""
    from PIL import Image

    model.eval()
    pil_img = Image.fromarray(rgb_image)
    tensor = transform(pil_img).unsqueeze(0).to(device)

    activations = []
    gradients = []
    target_layer = get_gradcam_target_layer(model, arch)

    def fwd_hook(_, __, output):
        activations.append(output.detach())

    def bwd_hook(_, __, grad_output):
        gradients.append(grad_output[0].detach())

    h_fwd = target_layer.register_forward_hook(fwd_hook)
    h_bwd = target_layer.register_full_backward_hook(bwd_hook)

    try:
        with torch.enable_grad():
            tensor.requires_grad_(True)
            model.zero_grad(set_to_none=True)
            logits = model(tensor)
            probs = F.softmax(logits, dim=1)[0]
            pred_idx = int(probs.argmax().item())
            logits[0, pred_idx].backward()

        act = activations[0]
        grad = gradients[0]
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * act).sum(dim=1, keepdim=True))[0, 0].cpu().numpy()

        cam_min, cam_max = cam.min(), cam.max()
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        h, w = rgb_image.shape[:2]
        cam_resized = cv2.resize(cam, (w, h), interpolation=cv2.INTER_CUBIC)
        heatmap_bgr = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(rgb_image, 0.58, heatmap_rgb, 0.42, 0)

        prob_dict = {
            name: float(probs[i].item())
            for i, name in enumerate(class_names)
        }
        return class_names[pred_idx], prob_dict, overlay
    finally:
        h_fwd.remove()
        h_bwd.remove()


def load_trained_checkpoint(checkpoint_path: Path, device: torch.device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    arch = ckpt["arch"]
    class_names = tuple(ckpt["class_names"])
    img_size = int(ckpt.get("img_size", 224))
    mean = tuple(ckpt.get("mean", IMAGENET_MEAN))
    std = tuple(ckpt.get("std", IMAGENET_STD))

    model = create_vehicle_model(arch=arch, num_classes=len(class_names), pretrained=False, dropout=0.0)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()

    transform = build_eval_transform(img_size=img_size, mean=mean, std=std)
    return model, arch, class_names, transform