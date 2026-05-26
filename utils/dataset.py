import os
import random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split as tts
from scipy import signal
from torchvision import transforms
from config import ATCC_GROUPINGS

# --- 1. 数据增强类实现 ---

class SpecSmooth:
    """使用 Savitzky-Golay 滤波器平滑光谱"""
    def __call__(self, x):
        return signal.savgol_filter(x, 7, 3)

class SpecGaussianNoise:
    """添加高斯噪声"""
    def __call__(self, x):
        var = random.random() * 0.04 + 0.01
        noise = np.random.normal(0, var, x.shape)
        return np.clip(x + noise, 0, 1)

class SpecRandomBlur:
    """随机均值模糊"""
    def __call__(self, x):
        size = random.randint(1, 5)
        return np.convolve(x, np.ones(size) / size, mode='same')

class SpecRandomScale:
    """随机缩放系数"""
    def __call__(self, x):
        scale = np.random.uniform(0.9, 1.1, x.shape)
        return np.clip(x * scale, 0, 1)

class SpecRandomMask:
    """随机区域遮盖"""
    def __init__(self, region=8):
        self.region = region
    def __call__(self, x):
        # 确保输入是 torch.Tensor 且形状为 (1, L)
        start = torch.randint(0, x.shape[-1], (1,))
        length = torch.randint(0, self.region, (1,))
        x[:, start : start + length] = 0
        return x

class SpecToTensor:
    """转换数据为 Tensor 并统一形状为 (1, L)"""
    def __call__(self, x):
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x.copy()).float()
        if x.ndim == 1:
            x = x.unsqueeze(0)
        return x

# 训练集 Transform
train_transform = transforms.Compose([
    SpecSmooth(),
    transforms.RandomApply([
        transforms.RandomChoice([SpecRandomBlur(), SpecGaussianNoise()])
    ], p=0.5),
    transforms.RandomApply([SpecRandomScale()], p=0.5),
    SpecToTensor(),
    transforms.RandomApply([SpecRandomMask(8)], p=0.5)
])

# 验证/测试集 Transform
valid_transform = transforms.Compose([
    SpecSmooth(),
    SpecToTensor()
])

# --- 2. 修改后的 Dataset 类 ---

class SpectraDataset(Dataset):
    def __init__(self, x, y, transform=None, pool_dim=None, is_binary=False):
        self.x = x
        self.transform = transform
        self.pool_dim = pool_dim  # 记录目标池化维度
        self.is_binary = is_binary
        
        # 二分类必须是 (N, 1) 的 FloatTensor
        if is_binary:
            self.y = torch.FloatTensor(y).view(-1, 1)
        else:
            self.y = torch.LongTensor(y.flatten())

    def __len__(self): 
        return len(self.x)

    def __getitem__(self, i):
        x = self.x[i]
        
        # 1. 执行数据增强变换 (包含 Smooth, Noise, ToTensor 等)
        if self.transform:
            x = self.transform(x)
            
        # 2. 执行自适应池化对齐长度
        if self.pool_dim:
            # 确保 x 至少是 3 维 (Batch, Channel, Length) 以便进行池化
            if x.ndim == 2: # (1, L)
                x = F.adaptive_avg_pool1d(x.unsqueeze(0), self.pool_dim).squeeze(0)
            else:
                x = F.adaptive_avg_pool1d(x, self.pool_dim)
                
        return x, self.y[i]

# --- 3. 标签处理与加载器 ---

def process_labels(x, y, task):
    if task == 2:
        # 筛选特定菌株并重映射为 0(MSSA) 和 1(MRSA)
        mask = np.isin(y, [14, 15, 18, 16, 17])
        x, y = x[mask], y[mask]
        y = np.where(np.isin(y.flatten(), [16, 17]), 1, 0)
    elif task == 8:
        # 使用配置中的映射进行 8 分类
        y = np.vectorize(ATCC_GROUPINGS.get)(y)
    return x, y

def get_dataloaders(args):
    is_binary = (args.task == 2)

    # 根据运行模式确定文件路径
    train_x_path = os.path.join(args.data_dir, 'X_finetune.npy' if args.mode == 'tune' else 'X_reference.npy')
    train_y_path = os.path.join(args.data_dir, 'y_finetune.npy' if args.mode == 'tune' else 'y_reference.npy')
    test_x_path = os.path.join(args.data_dir, 'X_test.npy')
    test_y_path = os.path.join(args.data_dir, 'y_test.npy')
    
    if args.mode in ['train', 'tune']:
        x, y = process_labels(np.load(train_x_path), np.load(train_y_path), args.task)
        tx, vx, ty, vy = tts(x, y, train_size=0.8, stratify=y, random_state=args.seed)
        
        # 传入 args.pool_dim
        train_loader = DataLoader(
            SpectraDataset(tx, ty, transform=train_transform, pool_dim=args.pool_dim, is_binary=is_binary), 
            batch_size=args.batch_size, shuffle=True
        )
        val_loader = DataLoader(
            SpectraDataset(vx, vy, transform=valid_transform, pool_dim=args.pool_dim, is_binary=is_binary), 
            batch_size=args.batch_size, shuffle=False
        )
    else:
        train_loader = val_loader = None

    xt, yt = process_labels(np.load(test_x_path), np.load(test_y_path), args.task)
    test_loader = DataLoader(
        SpectraDataset(xt, yt, transform=valid_transform, pool_dim=args.pool_dim, is_binary=is_binary), 
        batch_size=args.batch_size, shuffle=False
    )
    
    return train_loader, val_loader, test_loader