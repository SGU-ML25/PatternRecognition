"""Model pose: backbone + head -> 17 heatmap 64x64. Cùng dữ liệu, loss, giải mã cho mọi backbone để so sánh.

  resnet18/34/50  SimpleBaseline (Xiao et al., ECCV 2018): ResNet + 3 lớp deconv
  hrnet_w32       HRNet (Sun et al., CVPR 2019): giữ nhánh độ phân giải cao, head chỉ là conv 1x1
  mobileone_s1    MobileOne-S1 (Vasu et al., CVPR 2023) + 3 lớp deconv 128 kênh, cho độ trễ thấp;
                  train nhiều nhánh, khi suy luận gộp nhánh (reparameterize)
  vit_s           kiểu ViTPose (Xu et al., NeurIPS 2022): ViT-S/16 (trọng số DeiT-S) + 2 lớp deconv

Mọi backbone khởi tạo từ ImageNet-1k và dùng chung chuẩn hoá ảnh ImageNet (pose_utils.MEAN/STD).
hrnet_w32, mobileone_s1 và vit_s cần thư viện timm.
"""
import torch
import torch.nn as nn
import torchvision

from pose_utils import INPUT_SIZE, NUM_KPTS

RESNETS = {
    "resnet18": (torchvision.models.resnet18, torchvision.models.ResNet18_Weights.IMAGENET1K_V1, 512),
    "resnet34": (torchvision.models.resnet34, torchvision.models.ResNet34_Weights.IMAGENET1K_V1, 512),
    "resnet50": (torchvision.models.resnet50, torchvision.models.ResNet50_Weights.IMAGENET1K_V1, 2048),
}
BACKBONES = [*RESNETS, "hrnet_w32", "mobileone_s1", "vit_s"]
VIT_PATCH = 16


def _deconv(in_ch, n, ch=256):
    layers = []
    for _ in range(n):  # mỗi lớp phóng to x2
        layers += [nn.ConvTranspose2d(in_ch, ch, 4, 2, 1, bias=False), nn.BatchNorm2d(ch), nn.ReLU(inplace=True)]
        in_ch = ch
    return nn.Sequential(*layers)


class _HRNet(nn.Module):
    def __init__(self, pretrained):
        super().__init__()
        import timm
        # feature_location="" -> đầu ra gốc của HRNet (không qua phần tăng kênh dành cho phân loại)
        self.net = timm.create_model("hrnet_w32.ms_in1k", pretrained=pretrained, features_only=True,
                                     feature_location="", out_indices=(1,))

    def forward(self, x):
        return self.net(x)[0]  # (N, 32, 64, 64)


class _MobileOne(nn.Module):
    def __init__(self, pretrained):
        super().__init__()
        import timm
        self.net = timm.create_model("mobileone_s1.apple_in1k", pretrained=pretrained, features_only=True,
                                     out_indices=(-1,))

    def forward(self, x):
        return self.net(x)[0]  # (N, 1280, 8, 8)


class _ViT(nn.Module):
    def __init__(self, pretrained):
        super().__init__()
        import timm
        # img_size=256 -> timm tự nội suy position embedding từ 224
        self.net = timm.create_model("deit_small_patch16_224.fb_in1k", pretrained=pretrained, img_size=INPUT_SIZE,
                                     num_classes=0, drop_path_rate=0.1)

    def forward(self, x):
        t = self.net.forward_features(x)[:, self.net.num_prefix_tokens:]  # bỏ class token
        g = INPUT_SIZE // VIT_PATCH
        return t.transpose(1, 2).reshape(x.shape[0], -1, g, g)           # (N, 384, 16, 16)


class PoseNet(nn.Module):
    def __init__(self, backbone="resnet18", pretrained=True, deconv_ch=256):
        super().__init__()
        if backbone in RESNETS:
            fn, weights, out_ch = RESNETS[backbone]
            net = fn(weights=weights if pretrained else None)
            self.backbone = nn.Sequential(*list(net.children())[:-2])  # bỏ avgpool + fc, stride 32
            self.deconv = _deconv(out_ch, 3, deconv_ch)                # 8x8 -> 64x64
            head_ch = deconv_ch
        elif backbone == "hrnet_w32":
            self.backbone, self.deconv, head_ch = _HRNet(pretrained), nn.Identity(), 32  # đã là 64x64
        elif backbone == "mobileone_s1":
            self.backbone = _MobileOne(pretrained)
            self.deconv = _deconv(1280, 3, 128)                        # 8x8 -> 64x64, head hẹp cho nhẹ
            head_ch = 128
        elif backbone == "vit_s":
            self.backbone = _ViT(pretrained)
            self.deconv = _deconv(384, 2, deconv_ch)                   # 16x16 -> 64x64
            head_ch = deconv_ch
        else:
            raise ValueError(f"backbone không hỗ trợ: {backbone} (chọn trong {BACKBONES})")
        self.head = nn.Conv2d(head_ch, NUM_KPTS, 1)
        for m in self.deconv.modules():
            if isinstance(m, nn.ConvTranspose2d):
                nn.init.normal_(m.weight, std=0.001)
        nn.init.normal_(self.head.weight, std=0.001)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        return self.head(self.deconv(self.backbone(x)))


def reparameterize(model):
    """Gộp các nhánh song song của MobileOne thành một conv (chỉ để suy luận, đầu ra không đổi).
    Gọi sau load_state_dict; model khác không bị ảnh hưởng."""
    for m in model.modules():
        if hasattr(m, "reparameterize"):
            m.reparameterize()
    return model


def vit_param_groups(model, lr, weight_decay=0.1, layer_decay=0.75):
    """Nhóm tham số cho ViT như ViTPose: lr giảm dần về các tầng đầu; không weight decay cho bias/norm/embedding."""
    n_layers = len(model.backbone.net.blocks)
    groups = {}
    for name, p in model.named_parameters():
        if not name.startswith("backbone."):
            layer = n_layers + 1                      # head: lr đầy đủ
        elif ".blocks." in name:
            layer = int(name.split(".blocks.")[1].split(".")[0]) + 1
        elif ".norm." in name:
            layer = n_layers + 1
        else:
            layer = 0                                 # patch embed, cls token, pos embed
        no_wd = p.ndim <= 1 or name.endswith(("pos_embed", "cls_token"))
        g = groups.setdefault((layer, no_wd), {"params": [], "lr": lr * layer_decay ** (n_layers + 1 - layer),
                                               "weight_decay": 0.0 if no_wd else weight_decay})
        g["params"].append(p)
    return list(groups.values())


if __name__ == "__main__":
    for name in BACKBONES:
        m = PoseNet(name, pretrained=False).eval()
        n = sum(p.numel() for p in m.parameters()) / 1e6
        with torch.no_grad():
            print(name, f"{n:.1f}M params", tuple(m(torch.zeros(1, 3, 256, 256)).shape))
