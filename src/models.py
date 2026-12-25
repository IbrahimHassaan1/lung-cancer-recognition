# models.py
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
#   SIMPLE 3D CNN (Your original network)
# ============================================================
class Simple3DCNN(nn.Module):
    def __init__(self, in_channels=1, base_filters=16, dropout=0.3):
        super().__init__()
        f = base_filters

        self.enc = nn.Sequential(
            nn.Conv3d(in_channels, f, kernel_size=3, padding=1),
            nn.BatchNorm3d(f),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(2),

            nn.Conv3d(f, f * 2, kernel_size=3, padding=1),
            nn.BatchNorm3d(f * 2),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(2),

            nn.Conv3d(f * 2, f * 4, kernel_size=3, padding=1),
            nn.BatchNorm3d(f * 4),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(2),
        )

        self.global_pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(f * 4, f * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(f * 2, 1)
        )

    def forward(self, x):
        x = self.enc(x)
        x = self.global_pool(x)
        x = self.fc(x)
        return x.squeeze(1)



# ============================================================
#               RESNET 3D — BASIC BLOCK
# ============================================================
class BasicBlock3D(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()

        self.conv1 = nn.Conv3d(in_planes, planes,
                               kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(planes)

        self.conv2 = nn.Conv3d(planes, planes,
                               kernel_size=3, stride=1,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_planes, planes, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm3d(planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out, inplace=True)



# ============================================================
#                     RESNET 18 (3D)
# ============================================================
class ResNet3D(nn.Module):
    def __init__(self, block, layers, num_classes=1, in_channels=1):
        super().__init__()
        self.in_planes = 64

        self.conv1 = nn.Conv3d(in_channels, 64, kernel_size=7,
                               stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm3d(64)
        self.relu = nn.ReLU(inplace=True)
        self.pool1 = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(block, 64, layers[0], stride=1)
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(self, block, planes, blocks, stride):
        layers = [block(self.in_planes, planes, stride)]
        self.in_planes = planes * block.expansion
        layers += [block(self.in_planes, planes) for _ in range(1, blocks)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)       # (B,64,...)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.pool1(x)

        x = self.layer1(x)      # 64
        x = self.layer2(x)      # 128
        x = self.layer3(x)      # 256
        x = self.layer4(x)      # 512

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)



# ============================================================
#               PUBLIC FACTORY: ResNet3D18
# ============================================================
def ResNet3D18(in_channels=1):
    return ResNet3D(BasicBlock3D, [2, 2, 2, 2], num_classes=1, in_channels=in_channels)
