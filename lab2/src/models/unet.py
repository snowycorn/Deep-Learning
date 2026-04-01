import torch
import torch.nn as nn
import torch.nn.functional as F

def crop_tensor(tensor, target_tensor):
    tH, tW = target_tensor.shape[-2:]
    cH, cW = tensor.shape[-2:]
    delta_h = (cH - tH) // 2
    delta_w = (cW - tW) // 2

    return tensor[:, :, delta_h:delta_h+tH, delta_w:delta_w+tW]

def double_conv(in_c, out_c):
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, kernel_size=3),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_c, out_c, kernel_size=3),
        nn.ReLU(inplace=True)
    )

class DecoderBlock(nn.Module):
    def __init__(self, skip_channels, in_channels, out_channels):
        super(DecoderBlock, self).__init__()

        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = double_conv(out_channels + skip_channels, out_channels)

    def forward(self, x, skip=None):
        # up-conv 2x2
        x = self.up(x)
        # crop and copy
        skip = crop_tensor(skip, x)
        x = torch.cat([skip, x], dim=1)
        # conv 3x3, ReLU
        return self.conv(x)

class UNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=2):
        super(UNet, self).__init__()

        # Encoder (Downsampling)
        self.down_conv1 = double_conv(in_channels, 64)
        self.down_conv2 = double_conv(64, 128)
        self.down_conv3 = double_conv(128, 256)
        self.down_conv4 = double_conv(256, 512)
        
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Bottleneck
        self.bottleneck = double_conv(512, 1024)

        # Decoder (Upsampling)
        self.decoder4 = DecoderBlock(in_channels=1024, skip_channels=512, out_channels=512)
        self.decoder3 = DecoderBlock(in_channels=512, skip_channels=256, out_channels=256)
        self.decoder2 = DecoderBlock(in_channels=256, skip_channels=128, out_channels=128)
        self.decoder1 = DecoderBlock(in_channels=128, skip_channels=64, out_channels=64)

        # Output Layer
        self.final_conv = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x):
        # Encoder
        c1 = self.down_conv1(x)
        p1 = self.maxpool(c1)
        
        c2 = self.down_conv2(p1)
        p2 = self.maxpool(c2)
        
        c3 = self.down_conv3(p2)
        p3 = self.maxpool(c3)
        
        c4 = self.down_conv4(p3)
        p4 = self.maxpool(c4)

        # Bottleneck
        b = self.bottleneck(p4)

        # Decoder
        d4 = self.decoder4(b, c4)
        d3 = self.decoder3(d4, c3)
        d2 = self.decoder2(d3, c2)
        d1 = self.decoder1(d2, c1)

        return self.final_conv(d1)


if __name__ == "__main__":
    model = UNet()
    test_input = torch.randn(1, 1, 444, 444) # 572

    output = model(test_input)

    # 打印結果
    print(f"輸入尺寸: {test_input.shape}")
    print(f"輸出尺寸: {output.shape}")

    assert output.shape[2:] == torch.Size([260, 260]) # 388
    print("模型已成功建立")