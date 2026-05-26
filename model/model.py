import torch
import torch.nn as nn
import torch.nn.functional as F

class RamanAttention(nn.Module):
    def __init__(self, kernel_size=3):
        super(RamanAttention, self).__init__()
        assert kernel_size in (3, 7)
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv1d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([max_out, avg_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)

class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=2):
        super(ChannelAttention, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # AdaptiveAvgPool1d(1) 提取通道特征
        avg_out = self.mlp(F.adaptive_avg_pool1d(x, 1).squeeze(2))
        return self.sigmoid(avg_out).unsqueeze(2)

class DualAttention(nn.Module):
    def __init__(self, in_dim, out_dim, patch_size):
        super().__init__()
        self.spec_emb = nn.Sequential(
            nn.Conv1d(in_dim, out_dim, kernel_size=patch_size, stride=patch_size),
            nn.BatchNorm1d(out_dim),
            nn.GELU(),
        )
        self.channel_attn = nn.Sequential(
            nn.AdaptiveAvgPool1d(1), 
            nn.Conv1d(out_dim, out_dim//2, kernel_size=1),  
            nn.GELU(),
            nn.Conv1d(out_dim//2, out_dim, kernel_size=1),  
            nn.Sigmoid()
        )
        self.pos_attn = nn.Sequential(
            nn.Conv1d(out_dim, out_dim, kernel_size=3, padding=1, groups=out_dim),  
            nn.BatchNorm1d(out_dim),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.spec_emb(x) 
        x = x * self.channel_attn(x) 
        x = x * self.pos_attn(x)  
        return x

class BasicBlock(nn.Module):
    def __init__(self, dim, kernel_size=9):
        super().__init__()
        self.Resnet = nn.Sequential(
            nn.Conv1d(dim, dim, kernel_size=kernel_size, groups=dim, padding='same'),
            nn.BatchNorm1d(dim),
            nn.GELU(),
        )
        self.Conv_1x1 = nn.Sequential(
            nn.Conv1d(dim, dim, kernel_size=1),
            nn.BatchNorm1d(dim),
        )
        self.identity = nn.Identity()

    def forward(self, x):
        id = self.identity(x)
        out = self.Resnet(x)
        out = self.Conv_1x1(out)
        return F.gelu(out + id)

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, use_se=False, use_sa=False):
        super(ResidualBlock, self).__init__()
        self.use_se = use_se
        self.use_sa = use_sa
        
        self.conv1 = nn.Conv1d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)

        if self.use_se: self.se = ChannelAttention(out_channels)
        if self.use_sa: self.sa = RamanAttention()

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.use_se: out = out * self.se(out)
        if self.use_sa: out = out * self.sa(out)
        out += self.shortcut(x)
        return F.relu(out)

class ResNet(nn.Module):
    def __init__(self, hidden_sizes, num_blocks, input_dim=256, in_channels=64, n_classes=30, use_se=False, use_sa=False):
        super(ResNet, self).__init__()
        self.input_dim = input_dim
        self.curr_channels = in_channels
        
        self.conv1 = nn.Conv1d(1, in_channels, kernel_size=5, stride=1, padding=2, bias=False)
        self.bn1 = nn.BatchNorm1d(in_channels)
        
        layers = []
        strides = [1] + [2] * (len(hidden_sizes) - 1)
        for i, h_size in enumerate(hidden_sizes):
            layers.append(self._make_layer(h_size, num_blocks[i], stride=strides[i], use_se=use_se, use_sa=use_sa))
        
        self.encoder = nn.Sequential(*layers)
        # 自动计算展平后的维度
        self.z_dim = self._get_encoding_size()
        self.linear = nn.Linear(self.z_dim, n_classes)

    def _make_layer(self, out_channels, num_blocks, stride, use_se, use_sa):
        layers = [ResidualBlock(self.curr_channels, out_channels, stride, use_se, use_sa)]
        self.curr_channels = out_channels
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock(out_channels, out_channels, 1, use_se, use_sa))
        return nn.Sequential(*layers)

    def _get_encoding_size(self):
        with torch.no_grad():
            temp = torch.zeros(1, 1, self.input_dim)
            z = self.encoder(F.relu(self.bn1(self.conv1(temp))))
            return z.view(1, -1).size(1)

    def forward(self, x):
        x = F.adaptive_avg_pool1d(x, self.input_dim)
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.encoder(x)
        return self.linear(x.view(x.size(0), -1))

class Pace(nn.Module):
    def __init__(self, dim=1024, depth=4, kernel_size=9, patch_size=16, pool_dim=256, n_classes=30, overlapped=False, use_attention=False):
        super().__init__()
        self.pool_dim = pool_dim
        self.use_attention = use_attention
        stride = patch_size // 2 if overlapped else patch_size
        
        self.spec_emb = nn.Sequential(
            nn.Conv1d(1, dim, kernel_size=patch_size, stride=stride),
            nn.BatchNorm1d(dim),
            nn.GELU()
        )
        
        if use_attention:
            self.channel_attn = ChannelAttention(dim)
            self.pos_attn = RamanAttention()

        self.dropout = nn.Dropout(p=0.2)
        self.backbone = nn.ModuleList([BasicBlock(dim, kernel_size) for _ in range(depth)])
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(dim, n_classes))

    def forward(self, x):
        x = F.adaptive_avg_pool1d(x, self.pool_dim)
        x = self.spec_emb(x)
        if self.use_attention:
            x = x * self.channel_attn(x)
            x = x * self.pos_attn(x)
        x = self.dropout(x)
        for block in self.backbone:
            x = block(x)
        return self.head(x)

class PGDANet(nn.Module):
    def __init__(self, dim=1024, depth=4, kernel_size=9, pool_dim=256, n_classes=30):
        super().__init__()
        self.pool_dim = pool_dim
        self.empbone = nn.ModuleList([
            DualAttention(1, 128, 2),
            DualAttention(128, 256, 2),
            DualAttention(256, 512, 2),
            DualAttention(512, 1024, 2)
        ])
        self.dropout = nn.Dropout(p=0.2)
        self.backbone = nn.ModuleList([BasicBlock(dim, kernel_size) for _ in range(depth)])
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(dim, n_classes)
        )

    def forward(self, x):
        x = F.adaptive_avg_pool1d(x, self.pool_dim)
        for block in self.empbone:
            x = block(x)
        x = self.dropout(x)
        for block in self.backbone:
            x = block(x)
        return self.head(x)


