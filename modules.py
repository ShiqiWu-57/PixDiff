
import torch
import torch.nn as nn
import torch.nn.functional as F


class EMA:
    def __init__(self, beta):
        super().__init__()
        self.beta = beta
        self.step = 0

    def update_model_average(self, ma_model, current_model):
        for current_params, ma_params in zip(current_model.parameters(), ma_model.parameters()):
            old_weight, up_weight = ma_params.data, current_params.data
            ma_params.data = self.update_average(old_weight, up_weight)

    def update_average(self, old, new):
        if old is None:
            return new
        return old * self.beta + (1 - self.beta) * new

    def step_ema(self, ema_model, model, step_start_ema=2000):
        if self.step < step_start_ema:
            self.reset_parameters(ema_model, model)
            self.step += 1
            return
        self.update_model_average(ema_model, model)
        self.step += 1

    def reset_parameters(self, ema_model, model):
        ema_model.load_state_dict(model.state_dict())


class SelfAttention(nn.Module):
    def __init__(self, channels, size):
        super(SelfAttention, self).__init__()
        self.channels = channels
        self.size = size
        self.mha = nn.MultiheadAttention(channels, 4, batch_first=True)
        self.ln = nn.LayerNorm([channels])
        self.ff_self = nn.Sequential(
            nn.LayerNorm([channels]),
            nn.Linear(channels, channels),
            nn.GELU(),
            nn.Linear(channels, channels),
        )

    def forward(self, x):
        x = x.view(-1, self.channels, self.size * self.size).swapaxes(1, 2)
        x_ln = self.ln(x)
        attention_value, _ = self.mha(x_ln, x_ln, x_ln)
        attention_value = attention_value + x
        attention_value = self.ff_self(attention_value) + attention_value
        return attention_value.swapaxes(2, 1).view(-1, self.channels, self.size, self.size)


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels=None, residual=False):
        super().__init__()
        self.residual = residual
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(1, mid_channels),
            nn.GELU(),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(1, out_channels),
        )

    def forward(self, x):
        if self.residual:
            return F.gelu(x + self.double_conv(x))
        else:
            return self.double_conv(x)


class Down(nn.Module):
    def __init__(self, in_channels, out_channels, emb_dim=256):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, in_channels, residual=True),
            DoubleConv(in_channels, out_channels),
        )

        self.emb_layer = nn.Sequential(
            nn.SiLU(),
            nn.Linear(
                emb_dim,
                out_channels
            ),
        )

    def forward(self, x, t):
        x = self.maxpool_conv(x)
        emb = self.emb_layer(t)[:, :, None, None].repeat(1, 1, x.shape[-2], x.shape[-1])
        return x + emb


class Up(nn.Module):
    def __init__(self, in_channels, out_channels, emb_dim=256):
        super().__init__()

        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.conv = nn.Sequential(
            DoubleConv(in_channels, in_channels, residual=True),
            DoubleConv(in_channels, out_channels, in_channels // 2),
        )

        self.emb_layer = nn.Sequential(
            nn.SiLU(),
            nn.Linear(
                emb_dim,
                out_channels
            ),
        )

    def forward(self, x, skip_x, t):
        x = self.up(x)
        x = torch.cat([skip_x, x], dim=1)
        # x = skip_x + x
        # x = torch.cat([x, x], dim=1)
        x = self.conv(x)
        emb = self.emb_layer(t)[:, :, None, None].repeat(1, 1, x.shape[-2], x.shape[-1])
        return x + emb


class UNet(nn.Module):
    def __init__(self, c_in=3, c_out=3, time_dim=256, device="cuda:1"):
        super().__init__()
        self.device = device
        self.time_dim = time_dim
        self.inc = DoubleConv(c_in, 64)
        self.down1 = Down(64, 128)
        self.sa1 = SelfAttention(128, 32)
        self.down2 = Down(128, 256)
        self.sa2 = SelfAttention(256, 16)
        self.down3 = Down(256, 256)
        self.sa3 = SelfAttention(256, 8)

        self.bot1 = DoubleConv(256, 512)
        self.bot2 = DoubleConv(512, 512)
        self.bot3 = DoubleConv(512, 256)

        self.up1 = Up(512, 128)
        self.sa4 = SelfAttention(128, 16)
        self.up2 = Up(256, 64)
        self.sa5 = SelfAttention(64, 32)
        self.up3 = Up(128, 64)
        self.sa6 = SelfAttention(64, 64)
        self.outc = nn.Conv2d(64, c_out, kernel_size=1)

        self.m_up1 = Up(512, 128)
        self.m_sa4 = SelfAttention(128, 16)
        self.m_up2 = Up(256, 64)
        self.m_sa5 = SelfAttention(64, 32)
        self.m_up3 = Up(128, 64)
        self.m_sa6 = SelfAttention(64, 64)
        self.m_outc = nn.Conv2d(64, c_out, kernel_size=1)
        
        self.n_up1 = Up(512, 128)
        self.n_sa4 = SelfAttention(128, 16)
        self.n_up2 = Up(256, 64)
        self.n_sa5 = SelfAttention(64, 32)
        self.n_up3 = Up(128, 64)
        self.n_sa6 = SelfAttention(64, 64)
        self.n_outc = nn.Conv2d(64, c_out, kernel_size=1)
        '''
        self.m_fusion1 = DoubleConv(256, 128)
        self.m_fusion2 = DoubleConv(128, 64)
        self.m_fusion3 = DoubleConv(128, 64)
        self.n_fusion1 = DoubleConv(256, 128)
        self.n_fusion2 = DoubleConv(128, 64)
        self.n_fusion3 = DoubleConv(128, 64)'''

    def pos_encoding(self, t, channels):
        inv_freq = 1.0 / (
            10000
            ** (torch.arange(0, channels, 2, device=self.device).float() / channels)
        )
        pos_enc_a = torch.sin(t.repeat(1, channels // 2) * inv_freq)
        pos_enc_b = torch.cos(t.repeat(1, channels // 2) * inv_freq)
        pos_enc = torch.cat([pos_enc_a, pos_enc_b], dim=-1)
        return pos_enc

    def forward(self, x, t):
        t = t.unsqueeze(-1).type(torch.float)
        t = self.pos_encoding(t, self.time_dim)

        x1 = self.inc(x)
        x2 = self.down1(x1, t)
        x2 = self.sa1(x2)
        x3 = self.down2(x2, t)
        x3 = self.sa2(x3)
        x4 = self.down3(x3, t)
        x4 = self.sa3(x4)

        x4 = self.bot1(x4)
        x4 = self.bot2(x4)
        x4 = self.bot3(x4)
        '''
        x = self.up1(x4, x3, t)
        x = self.sa4(x)
        x = self.up2(x, x2, t)
        x = self.sa5(x)
        x = self.up3(x, x1, t)
        x = self.sa6(x)
        output = self.outc(x)'''
        
        org = x4[0, :, :, :].unsqueeze(0)
        m4 = x4[1, :, :, :].unsqueeze(0)
        n4 = x4[2, :, :, :].unsqueeze(0)
        '''
        x1 = torch.sum(x1, dim=0, keepdim=True)
        x1 = self.fusion1(x1)
        x2 = torch.sum(x2, dim=0, keepdim=True)
        x2 = self.fusion2(x2)
        x3 = torch.sum(x3, dim=0, keepdim=True)
        x3 = self.fusion3(x3)'''

        org3 = self.up1(org, x3[0, :, :, :].unsqueeze(0), t)
        org3 = self.sa4(org3)
        org2 = self.up2(org3, x2[0, :, :, :].unsqueeze(0), t)
        org2 = self.sa5(org2)
        org1 = self.up3(org2, x1[0, :, :, :].unsqueeze(0), t)
        org1 = self.sa6(org1)
        output = self.outc(org1)

        
        m3 = self.m_up1(m4, x3[1, :, :, :].unsqueeze(0), t)
        m3 = self.m_sa4(m3)
        # m3 = m3 + org3
        # m3 = torch.cat([m3, org3], dim=1)
        # m3 = self.m_fusion1(m3)
        m2 = self.m_up2(m3, x2[1, :, :, :].unsqueeze(0), t)
        m2 = self.m_sa5(m2)
        # m2 = m2 + org2
        # m2 = torch.cat([m2, org2], dim=1)
        # m2 = self.m_fusion2(m2)
        m1 = self.m_up3(m2, x1[1, :, :, :].unsqueeze(0), t)
        m1 = self.m_sa6(m1)
        # m1 = m1 + org1
        # m1 = torch.cat([m1, org1], dim=1)
        # m1 = self.m_fusion3(m1)
        m_output = self.m_outc(m1)

        n3 = self.n_up1(n4, x3[2, :, :, :].unsqueeze(0), t)
        n3 = self.n_sa4(n3)
        # n3 = n3 + m3
        # n3 = torch.cat([n3, m3], dim=1)
        # n3 = self.n_fusion1(n3)
        n2 = self.n_up2(n3, x2[2, :, :, :].unsqueeze(0), t)
        n2 = self.n_sa5(n2)
        # n2 = n2 + m2
        # n2 = torch.cat([n2, m2], dim=1)
        # n2 = self.n_fusion2(n2)
        n1 = self.n_up3(n2, x1[2, :, :, :].unsqueeze(0), t)
        n1 = self.n_sa6(n1)
        # n1 = n1 + m1
        # n1 = torch.cat([n1, m1], dim=1)
        # n1 = self.n_fusion3(n1)
        n_output = self.n_outc(n1)

        output = torch.cat([output, m_output, n_output], dim=0)

        return output


class UNet_conditional(nn.Module):
    def __init__(self, c_in=3, c_out=3, time_dim=256, num_classes=None, device="cuda:1"):
        super().__init__()
        self.device = device
        self.time_dim = time_dim
        self.inc = DoubleConv(c_in, 64)
        self.down1 = Down(64, 128)
        self.sa1 = SelfAttention(128, 32)
        self.down2 = Down(128, 256)
        self.sa2 = SelfAttention(256, 16)
        self.down3 = Down(256, 256)
        self.sa3 = SelfAttention(256, 8)

        self.bot1 = DoubleConv(256, 512)
        self.bot2 = DoubleConv(512, 512)
        self.bot3 = DoubleConv(512, 256)

        self.up1 = Up(512, 128)
        self.sa4 = SelfAttention(128, 16)
        self.up2 = Up(256, 64)
        self.sa5 = SelfAttention(64, 32)
        self.up3 = Up(128, 64)
        self.sa6 = SelfAttention(64, 64)
        self.outc = nn.Conv2d(64, c_out, kernel_size=1)

        if num_classes is not None:
            self.label_emb = nn.Embedding(num_classes, time_dim)

    def pos_encoding(self, t, channels):
        inv_freq = 1.0 / (
            10000
            ** (torch.arange(0, channels, 2, device=self.device).float() / channels)
        )
        pos_enc_a = torch.sin(t.repeat(1, channels // 2) * inv_freq)
        pos_enc_b = torch.cos(t.repeat(1, channels // 2) * inv_freq)
        pos_enc = torch.cat([pos_enc_a, pos_enc_b], dim=-1)
        return pos_enc

    def forward(self, x, t, y):
        t = t.unsqueeze(-1).type(torch.float)
        t = self.pos_encoding(t, self.time_dim)

        if y is not None:
            t += self.label_emb(y)

        x1 = self.inc(x)
        x2 = self.down1(x1, t)
        x2 = self.sa1(x2)
        x3 = self.down2(x2, t)
        x3 = self.sa2(x3)
        x4 = self.down3(x3, t)
        x4 = self.sa3(x4)

        x4 = self.bot1(x4)
        x4 = self.bot2(x4)
        x4 = self.bot3(x4)

        x = self.up1(x4, x3, t)
        x = self.sa4(x)
        x = self.up2(x, x2, t)
        x = self.sa5(x)
        x = self.up3(x, x1, t)
        x = self.sa6(x)
        output = self.outc(x)
        return output
    

class Loss_SAM(nn.Module):
    def __init__(self):
        super(Loss_SAM, self).__init__()
        #一个正则项，添加到分母和分子中，以防止除以零或对接近 1 的值取反余弦函数。
        self.eps = 2.2204e-16

    def forward(self, im1, im2):
        assert im1.shape == im2.shape
        core = torch.multiply(im1, im2)
        mole = torch.sum(core, dim=-3)
        im1_norm = torch.sqrt(torch.sum(torch.square(im1), dim=-3))
        im2_norm = torch.sqrt(torch.sum(torch.square(im2), dim=-3))
        deno = torch.multiply(im1_norm, im2_norm)
        sam = torch.rad2deg(torch.arccos(((mole + self.eps) / (deno + self.eps)).clip(-1, 1)))
        return sam
    

if __name__ == '__main__':
    # net = UNet(device="cpu")
    net = UNet_conditional(num_classes=10, device="cpu")
    print(sum([p.numel() for p in net.parameters()]))
    x = torch.randn(3, 3, 64, 64)
    t = x.new_tensor([500] * x.shape[0]).long()
    y = x.new_tensor([1] * x.shape[0]).long()
    print(net(x, t, y).shape)
