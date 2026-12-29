import torch
import torch.nn as nn
import torchvision

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

TORCHVISION = {
    "resnet18": ("resnet18", "ResNet18_Weights"),
    "densenet121": ("densenet121", "DenseNet121_Weights"),
    "efficientnet_b0": ("efficientnet_b0", "EfficientNet_B0_Weights"),
    "convnext_tiny": ("convnext_tiny", "ConvNeXt_Tiny_Weights"),
}

# last conv stage of each backbone, for Grad-CAM
CAM_LAYER = {
    "resnet18": "layer4",
    "densenet121": "features.norm5",
    "efficientnet_b0": "features.8",
    "convnext_tiny": "features.7",
}


def conv_bn_relu(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class SmallCNN(nn.Module):
    # 5 vgg-ish blocks (2x conv3x3 + maxpool), GAP, dropout, linear. ~2.4M params at width 32
    # takes the single grey channel directly

    def __init__(self, width=32, dropout=0.3):
        super().__init__()
        self.config = {"width": width, "dropout": dropout}
        chans = [width, width * 2, width * 4, width * 8, width * 8]
        blocks, c = [], 1
        for f in chans:
            blocks.append(nn.Sequential(conv_bn_relu(c, f), conv_bn_relu(f, f), nn.MaxPool2d(2)))
            c = f
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(c, 2))

    def cam_layer(self):
        return self.blocks[-1][1]

    def forward(self, x):
        x = (x/255.0 - 0.5) * 4.0  # ~zero mean, unit-ish std for 0-255 xrays
        return self.head(self.blocks(x))


class KeepCopy(nn.Module):
    # densenet does an inplace relu right after norm5 which overwrites the activation
    # grad-cam hooks on. the clone keeps norm5 output intact
    def forward(self, x):
        return x.clone()


class TransferNet(nn.Module):
    # torchvision backbone + new dropout/linear head. input: 0-255 grey, NCHW

    def __init__(self, arch, pretrained=True, dropout=0.2):
        super().__init__()
        self.arch = arch
        self.config = {"arch": arch, "dropout": dropout}
        fn, weights_enum = TORCHVISION[arch]
        weights = getattr(torchvision.models, weights_enum).DEFAULT if pretrained else None
        self.net = getattr(torchvision.models, fn)(weights=weights)

        # last nn.Linear is the classifier in all 4 archs
        name = [n for n, m in self.net.named_modules() if isinstance(m, nn.Linear)][-1]
        old = self.net.get_submodule(name)
        parent = self.net.get_submodule(name.rsplit(".", 1)[0]) if "." in name else self.net
        setattr(parent, name.rsplit(".", 1)[-1], nn.Sequential(nn.Dropout(dropout), nn.Linear(old.in_features, 2)))
        self.head_name = name

        if arch == "densenet121":
            self.net.features.add_module("keep_copy", KeepCopy())

        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1) * 255)

    def head_parameters(self):
        return self.net.get_submodule(self.head_name).parameters()

    def cam_layer(self):
        return self.net.get_submodule(CAM_LAYER[self.arch])

    def forward(self, x):
        x = x.expand(-1, 3, -1, -1)
        return self.net((x - self.mean) / self.std)


def build(config):
    # rebuild from the config saved w/ the weights. pretrained=False so no imagenet download
    if config.get("arch") is None:
        return SmallCNN(**config)
    return TransferNet(config["arch"], pretrained=False, dropout=config["dropout"])
