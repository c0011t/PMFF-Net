import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init


class conv_block(nn.Module):
    def __init__(self, ch_in, ch_out):
        super(conv_block, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(ch_in, ch_out, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch_out, ch_out, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x = self.conv(x)
        return x

class atrous_conv_block(nn.Module):
    def __init__(self, in_channel, out_channel, pad, dil):
        super(atrous_conv_block, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channel, out_channel, kernel_size=3, stride=1, padding=pad, dilation=dil, bias=True),
            nn.BatchNorm2d(out_channel),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x = self.conv(x)
        return x

class up_conv(nn.Module):
    def __init__(self, ch_in, ch_out):
        super(up_conv, self).__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2),
            nn.Conv2d(ch_in, ch_out, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x = self.up(x)
        return x

class Hybird_conv_block(nn.Module):
    def __init__(self, ch_in, ch_out):
        super(Hybird_conv_block, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(ch_in, ch_out, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True)
        )
        self.conv2= nn.Conv2d(ch_out, ch_out // 4, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(ch_out // 4)
        self.relu1 = nn.ReLU()
        self.sconv1 = nn.Conv2d(ch_out // 4, ch_out // 4, (1, 9), padding=(0, 4))
        self.sconv2 = nn.Conv2d(ch_out // 4, ch_out // 4, (9, 1), padding=(4, 0))
        self.sconv3 = nn.Conv2d(ch_out // 4, ch_out // 4, (9, 1), padding=(4, 0))
        self.sconv4 = nn.Conv2d(ch_out // 4, ch_out // 4, (1, 9), padding=(0, 4))
        self.bn2 = nn.BatchNorm2d(ch_out)
        self.relu2 = nn.ReLU()

    def forward(self, x):
        x5 = x
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x1 = self.sconv1(x)
        x2 = self.sconv2(x)
        x3 = self.inv_h_transform(self.sconv3(self.h_transform(x)))
        x4 = self.inv_v_transform(self.sconv4(self.v_transform(x)))
        x = torch.cat((x1, x2, x3, x4), dim=1)
        x = self.bn2(x)
        x = self.relu2(x)
        x = x5 + x
        return x

    def h_transform(self, x):
        shape = x.size()
        x = torch.nn.functional.pad(x, (0, shape[-1]))
        x = x.reshape(shape[0], shape[1], -1)[..., :-shape[-1]]
        x = x.reshape(shape[0], shape[1], shape[2], 2 * shape[3] - 1)
        return x

    def inv_h_transform(self, x):
        shape = x.size()
        x = x.reshape(shape[0], shape[1], -1).contiguous()
        x = torch.nn.functional.pad(x, (0, shape[-2]))
        x = x.reshape(shape[0], shape[1], shape[-2], 2 * shape[-2])
        x = x[..., 0: shape[-2]]
        return x

    def v_transform(self, x):
        x = x.permute(0, 1, 3, 2)
        shape = x.size()
        x = torch.nn.functional.pad(x, (0, shape[-1]))
        x = x.reshape(shape[0], shape[1], -1)[..., :-shape[-1]]
        x = x.reshape(shape[0], shape[1], shape[2], 2 * shape[3] - 1)
        return x.permute(0, 1, 3, 2)

    def inv_v_transform(self, x):
        x = x.permute(0, 1, 3, 2)
        shape = x.size()
        x = x.reshape(shape[0], shape[1], -1)
        x = torch.nn.functional.pad(x, (0, shape[-2]))
        x = x.reshape(shape[0], shape[1], shape[-2], 2 * shape[-2])
        x = x[..., 0: shape[-2]]
        return x.permute(0, 1, 3, 2)

class Hybird_conv_block_two(nn.Module):
    def __init__(self, ch_in, ch_out):
        super(Hybird_conv_block_two, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(ch_in, ch_out, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True)
        )
        self.conv2= nn.Conv2d(ch_out, ch_out // 4, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(ch_out // 4)
        self.relu1 = nn.ReLU()
        self.sconv1 = nn.Conv2d(ch_out // 4, ch_out // 8, (1, 9), padding=(0, 4))
        self.sconv2 = nn.Conv2d(ch_out // 4, ch_out // 8, (9, 1), padding=(4, 0))
        self.sconv3 = nn.Conv2d(ch_out // 4, ch_out // 8, (9, 1), padding=(4, 0))
        self.sconv4 = nn.Conv2d(ch_out // 4, ch_out // 8, (1, 9), padding=(0, 4))
        self.bn2 = nn.BatchNorm2d(ch_out // 2)
        self.relu2 = nn.ReLU()
        self.conv3 = nn.Conv2d(ch_out // 2, ch_out, kernel_size=1, stride=1, padding=0)
        self.bn3= nn.BatchNorm2d(ch_out)
        self.relu3 = nn.ReLU()

    def forward(self, x):
        x5 = x
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x1 = self.sconv1(x)
        x2 = self.sconv2(x)
        x3 = self.inv_h_transform(self.sconv3(self.h_transform(x)))
        x4 = self.inv_v_transform(self.sconv4(self.v_transform(x)))
        x = torch.cat((x1, x2, x3, x4), dim=1)
        x = self.bn2(x)
        x = self.relu2(x)
        x = x5 + x
        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu3(x)
        return x

    def h_transform(self, x):
        shape = x.size()
        x = torch.nn.functional.pad(x, (0, shape[-1]))
        x = x.reshape(shape[0], shape[1], -1)[..., :-shape[-1]]
        x = x.reshape(shape[0], shape[1], shape[2], 2 * shape[3] - 1)
        return x

    def inv_h_transform(self, x):
        shape = x.size()
        x = x.reshape(shape[0], shape[1], -1).contiguous()
        x = torch.nn.functional.pad(x, (0, shape[-2]))
        x = x.reshape(shape[0], shape[1], shape[-2], 2 * shape[-2])
        x = x[..., 0: shape[-2]]
        return x

    def v_transform(self, x):
        x = x.permute(0, 1, 3, 2)
        shape = x.size()
        x = torch.nn.functional.pad(x, (0, shape[-1]))
        x = x.reshape(shape[0], shape[1], -1)[..., :-shape[-1]]
        x = x.reshape(shape[0], shape[1], shape[2], 2 * shape[3] - 1)
        return x.permute(0, 1, 3, 2)

    def inv_v_transform(self, x):
        x = x.permute(0, 1, 3, 2)
        shape = x.size()
        x = x.reshape(shape[0], shape[1], -1)
        x = torch.nn.functional.pad(x, (0, shape[-2]))
        x = x.reshape(shape[0], shape[1], shape[-2], 2 * shape[-2])
        x = x[..., 0: shape[-2]]
        return x.permute(0, 1, 3, 2)

class SpatialAttention(nn.Module):
    def __init__(self):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(1),
            nn.ReLU(inplace=True),
            nn.Conv2d(1, 1, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(1)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        x = self.conv(x_cat)
        return self.sigmoid(x)

class ChannelAttention(nn.Module):
    def __init__(self, ch_in, reduction_ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        hidden_ch = max(1, ch_in // reduction_ratio)
        self.fc = nn.Sequential(
            nn.Conv2d(ch_in, hidden_ch, kernel_size=1, stride=1, padding=0, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_ch, ch_in, kernel_size=1, stride=1, padding=0, bias=True)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.avg_pool(x)
        max_out = self.max_pool(x)
        out = avg_out + max_out
        out = self.fc(out)
        return self.sigmoid(out)

class UnetDsv3(nn.Module):
    def __init__(self, in_size, out_size, scale_factor):
        super(UnetDsv3, self).__init__()
        self.up = nn.Sequential(
            nn.Conv2d(in_size, out_size, kernel_size=1, stride=1, padding=0),
            nn.Upsample(size=scale_factor, mode='bilinear', align_corners=False)
        )

    def forward(self, input):
        x = self.up(input)
        return x

class DFF(nn.Module):
    def __init__(self, in_ch=64, reduction=8):
        super(DFF, self).__init__()
        self.total_ch = in_ch * 3

        self.weight_generator = nn.Sequential(
            nn.Conv2d(self.total_ch, self.total_ch // reduction, kernel_size=1, stride=1, padding=0, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.total_ch // reduction, self.total_ch, kernel_size=1, stride=1, padding=0, bias=True),
            nn.Sigmoid()
        )

    def forward(self, f4, f3, f2):

        x_cat = torch.cat([f2, f3, f4], dim=1) # [B, 3*C, H, W]
        
        avg_pool = torch.mean(x_cat, dim=[2, 3], keepdim=True)
        max_pool = torch.max(x_cat, dim=2, keepdim=True)[0]
        
        fused_weights = avg_pool + max_pool # [B, 3*C, 1, 1]
        
        attention_weights = self.weight_generator(fused_weights) # [B, 3*C, 1, 1]
        
        w_f2, w_f3, w_f4 = torch.chunk(attention_weights, 3, dim=1)
        
        out = f2 * w_f2 + f3 * w_f3 + f4 * w_f4
        
        return out


class Low_U_Net(nn.Module):
    def __init__(self, img_ch, output_ch):
        super(Low_U_Net, self).__init__()

        self.out_size = (64, 64)
        self.Maxpool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.Conv0 = conv_block(ch_in=img_ch, ch_out=64)

        self.atrous_block1 = atrous_conv_block(in_channel=64, out_channel=64, pad=1, dil=1)
        self.atrous_block2 = atrous_conv_block(in_channel=64, out_channel=64, pad=2, dil=2)
        self.atrous_block3 = atrous_conv_block(in_channel=64, out_channel=64, pad=4, dil=4)

        self.Conv1 = Hybird_conv_block(ch_in=64, ch_out=64)
        self.Conv2 = Hybird_conv_block_two(ch_in=64, ch_out=128)
        self.Conv3 = Hybird_conv_block_two(ch_in=128, ch_out=256)
        self.Conv4 = Hybird_conv_block_two(ch_in=256, ch_out=512)

        self.Up4 = up_conv(ch_in=512, ch_out=256)
        self.Up_conv4 = conv_block(ch_in=512, ch_out=256)

        self.Up3 = up_conv(ch_in=256, ch_out=128)
        self.Up_conv3 = conv_block(ch_in=256, ch_out=128)

        self.Up2 = up_conv(ch_in=128, ch_out=64)
        self.Up_conv2 = conv_block(ch_in=128, ch_out=64)

        self.Conv1_B = Hybird_conv_block(ch_in=64+64, ch_out=64)
        self.Conv2_B = Hybird_conv_block_two(ch_in=64+128, ch_out=128)
        self.Conv3_B = Hybird_conv_block_two(ch_in=128+256, ch_out=256)
        self.Conv4_B = Hybird_conv_block_two(ch_in=256+512, ch_out=512)

        self.Up_conv4_B = conv_block(ch_in=256+512, ch_out=256)
        self.Up_conv3_B = conv_block(ch_in=128+256, ch_out=128)
        self.Up_conv2_B = conv_block(ch_in=64+128, ch_out=64)
        
        self.SA1 = SpatialAttention()
        self.SA2 = SpatialAttention()
        self.SA3 = SpatialAttention()
        self.SA4 = SpatialAttention()
        
        self.CA4 = ChannelAttention(ch_in=256+512)
        self.CA3 = ChannelAttention(ch_in=128+256)
        self.CA2 = ChannelAttention(ch_in=64+128)

        self.dsv3 = UnetDsv3(in_size=256, out_size=64, scale_factor=self.out_size)
        self.dsv2 = UnetDsv3(in_size=128, out_size=64, scale_factor=self.out_size)
        self.dsv1 = nn.Conv2d(in_channels=64, out_channels=64, kernel_size=1)

        self.DFF = DFF(in_ch=64, reduction=8)

        self.Conv_1x1_1 = nn.Conv2d(64, output_ch, kernel_size=1, stride=1, padding=0)
        self.Conv_1x1_2 = nn.Conv2d(64, output_ch, kernel_size=1, stride=1, padding=0)
        self.Conv_1x1 = nn.Conv2d(192, output_ch, kernel_size=1, stride=1, padding=0)

    def forward(self, x, prev_dec_feats=None, prev_enc_feats=None):
        x = self.Conv0(x)

        x_base = x
        
        z = self.atrous_block3(x_base)
        
        y = self.atrous_block2(x_base)
        
        x = self.atrous_block1(x_base)

        use_bidirectional = (prev_dec_feats is not None) and (prev_enc_feats is not None)

        if use_bidirectional:
            cat_enc1 = torch.cat([z, prev_dec_feats[0]], dim=1)
            sa_map1 = self.SA1(cat_enc1)
            z1 = self.Conv1_B(cat_enc1 * sa_map1)
        else:
            z1 = self.Conv1(z)

        z2 = self.Maxpool(z1)
        if use_bidirectional:
            cat_enc2 = torch.cat([z2, prev_dec_feats[1]], dim=1)
            sa_map2 = self.SA2(cat_enc2)
            z2 = self.Conv2_B(cat_enc2 * sa_map2)
        else:
            z2 = self.Conv2(z2)

        z3 = self.Maxpool(z2)
        if use_bidirectional:
            cat_enc3 = torch.cat([z3, prev_dec_feats[2]], dim=1)
            sa_map3 = self.SA3(cat_enc3)
            z3 = self.Conv3_B(cat_enc3 * sa_map3)
        else:
            z3 = self.Conv3(z3)

        z4 = self.Maxpool(z3)
        if use_bidirectional:
            cat_enc4 = torch.cat([z4, prev_dec_feats[3]], dim=1)
            sa_map4 = self.SA4(cat_enc4)
            z4 = self.Conv4_B(cat_enc4 * sa_map4)
        else:
            z4 = self.Conv4(z4)

        
        f4 = self.Up4(z4)
        if use_bidirectional:
            cat_dec4 = torch.cat([f4, prev_enc_feats[3]], dim=1)
            ca_map4 = self.CA4(cat_dec4)
            f4 = self.Up_conv4_B(cat_dec4 * ca_map4)
        else:
            f4 = torch.cat((z3, f4), dim=1)
            f4 = self.Up_conv4(f4)

        f3 = self.Up3(f4)
        if use_bidirectional:
            cat_dec3 = torch.cat([f3, prev_enc_feats[2]], dim=1)
            ca_map3 = self.CA3(cat_dec3)
            f3 = self.Up_conv3_B(cat_dec3 * ca_map3)
        else:
            f3 = torch.cat((z2, f3), dim=1)
            f3 = self.Up_conv3(f3)

        f2 = self.Up2(f3)
        if use_bidirectional:
            cat_dec2 = torch.cat([f2, prev_enc_feats[1]], dim=1)
            ca_map2 = self.CA2(cat_dec2)
            f2 = self.Up_conv2_B(cat_dec2 * ca_map2)
        else:
            f2 = torch.cat((z1, f2), dim=1)
            f2 = self.Up_conv2(f2)

        F4 = self.dsv3(f4)
        F3 = self.dsv2(f3)
        F2 = self.dsv1(f2)
        
        f2_out = self.DFF(F4, F3, F2)
        
        f1 = self.Conv_1x1_1(f2_out)

        current_dec_feats = [f2, f3, f4]
        current_enc_feats = [z1, z2, z3, z4]
        
        return f1

if __name__ == '__main__':
    net = Low_U_Net(1, 2)
    in1 = torch.randn((2, 1, 64, 64))
    
    # Unet 3
    out1, dec1, enc1 = net(in1, None, None)
    print("Unet 3:", out1.size())
    
    # Unet 2
    out2, dec2, enc2 = net(in1, dec1, enc1)
    print("Unet 2:", out2.size())
    
    # Unet 1
    out3, _, _ = net(in1, dec2, enc2)
    print("Unet 1:", out3.size())
