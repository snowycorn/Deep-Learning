import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_channels)
        )
        self.downsample = downsample
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.conv1(x)
        out = self.conv2(out)

        if self.downsample is not None:
            x = self.downsample(x)
        
        out += x
        out = self.relu(out)
        return out

# ─────────────────────────────────────────────
# CBAM: Convolutional Block Attention Module
# ─────────────────────────────────────────────
class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        out = self.sigmoid(avg_out + max_out)
        return out.unsqueeze(-1).unsqueeze(-1)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size,
                              padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_out, max_out], dim=1)
        out = self.conv(out)
        return self.sigmoid(out)


class CBAM(nn.Module):
    def __init__(self, in_channels, reduction=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.channel_att = ChannelAttention(in_channels, reduction)
        self.spatial_att = SpatialAttention(kernel_size)

    def forward(self, x):
        x = x * self.channel_att(x)
        x = x * self.spatial_att(x)
        return x
        

class DecoderBlock(nn.Module):
    def __init__(self, in_channels, up_channels, skip_channels, out_channels):
        super(DecoderBlock, self).__init__()

        def double_conv(in_c, out_c):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True)
            )
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = double_conv(out_channels + skip_channels, out_channels)
        self.cbam = CBAM(out_channels)

    def forward(self, x, skip=None):
        x = self.up(x)
        # skip = self.crop_tensor(skip, x) # Crop encoder map
        if skip is not None:
            x = torch.cat([skip, x], dim=1)
        x = self.conv(x)
        out = self.cbam(x)
        return out

class ResNet34_UNet(nn.Module):
    def _make_layer(self, in_channels, out_channels, blocks):
        layers = []

        # 第ㄧ個可能有 downsample
        if in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=2, bias=False),
                nn.BatchNorm2d(out_channels)
            )
            layers.append(ResidualBlock(in_channels, out_channels, 2, downsample))
        else:
            layers.append(ResidualBlock(in_channels, out_channels))

        # 沒有 downsample
        for i in range(1, blocks):
            layers.append(ResidualBlock(out_channels, out_channels))

        return nn.Sequential(*layers)

    def __init__(self, in_channels=3, out_channels=1):
        super(ResNet34_UNet, self).__init__()

        # ResNet34 Encoder
        self.down_conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.down_conv2 = self._make_layer(64, 64, 3)
        self.down_conv3 = self._make_layer(64, 128, 4)
        self.down_conv4 = self._make_layer(128, 256, 6)
        self.down_conv5 = self._make_layer(256, 512, 3)

        # UNet Decoder
        self.decoder5 = DecoderBlock(in_channels=512, up_channels=32, skip_channels=256, out_channels=256)
        self.decoder4 = DecoderBlock(in_channels=256, up_channels=32, skip_channels=128, out_channels=128)
        self.decoder3 = DecoderBlock(in_channels=128, up_channels=32, skip_channels=64, out_channels=64)
        self.decoder2 = DecoderBlock(in_channels=64, up_channels=64, skip_channels=0, out_channels=64)
        self.decoder1 = DecoderBlock(in_channels=64, up_channels=32, skip_channels=0, out_channels=32)

        # Output Layer
        self.final_conv = nn.Conv2d(32, out_channels, kernel_size=1)


    def forward(self, x):
        # Resnet34 Encoder
        c1 = self.down_conv1(x)     # 112x112
        p1 = self.maxpool(c1)

        c2 = self.down_conv2(p1)    # 56x56
        c3 = self.down_conv3(c2)    # 28x28
        c4 = self.down_conv4(c3)    # 14x14
        c5 = self.down_conv5(c4)    # 7x7

        # Decoder
        d5 = self.decoder5(c5, c4)
        d4 = self.decoder4(d5, c3)
        d3 = self.decoder3(d4, c2)
        d2 = self.decoder2(d3)   
        d1 = self.decoder1(d2)  

        # output
        out = self.final_conv(d1)
        return out

    

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResNet34_UNet().to(device)

    # 建立一個測試輸入（模擬一個 224x224 的 RGB 影像）
    test_input = torch.randn(1, 3, 224, 224).to(device)  # Batch size 1

    # 執行前向傳播
    output = model(test_input)

    # 打印結果
    print(f"輸入尺寸: {test_input.shape}")
    print(f"輸出尺寸: {output.shape}")

    # 確保輸出和輸入尺寸一致 (語義分割的要求)
    assert test_input.shape[2:] == output.shape[2:]
    print("模型已成功建立，輸入和輸出尺寸一致。")