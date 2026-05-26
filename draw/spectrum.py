import os
import sys
import re
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.font_manager import FontProperties, fontManager
from scipy.signal import savgol_filter

# 修正导入路径：确保能导入根目录下的 model, utils, config
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(ROOT_DIR)

from model.model import PGDANet, ResNet, Pace
from utils.dataset import get_dataloaders
from utils.utils import seed_everything
from config import get_args, STRAINS, STRAIN_ORDER as ORDER

# =====================================================
# 🔧 1. 全局配置 
# =====================================================
FONT_PATH = os.path.join(ROOT_DIR, "Arial.ttf")
BASE_FONT_SIZE = 8
SAVE_ROOT = os.path.join(ROOT_DIR, "img/spectrum_vis")
CHECKPOINT_ROOT = os.path.join(ROOT_DIR, "checkpoints/spectrum")

ORDER = [16, 17, 14, 18, 15, 20, 21, 24, 23, 26, 27, 28, 29, 25, 6, 7, 5, 3, 4,
         9, 10, 2, 8, 11, 22, 19, 12, 13, 0, 1]

STRAINS = {
    0: "C. albicans", 1: "C. glabrata", 2: "K. aerogenes", 3: "E. coli 1", 4: "E. coli 2",
    5: "E. faecium", 6: "E. faecalis 1", 7: "E. faecalis 2", 8: "E. cloacae",
    9: "K. pneumoniae 1", 10: "K. pneumoniae 2", 11: "P. mirabilis",
    12: "P. aeruginosa 1", 13: "P. aeruginosa 2", 14: "MSSA 1", 15: "MSSA 3",
    16: "MRSA 1", 17: "MRSA 2", 18: "MSSA 2", 19: "S. enterica", 20: "S. epidermidis",
    21: "S. lugdunensis", 22: "S. marcescens", 23: "S. pneumoniae 2",
    24: "S. pneumoniae 1", 25: "S. sanguinis", 26: "Group A Strep.",
    27: "Group B Strep.", 28: "Group C Strep.", 29: "Group G Strep."
}

WAVENUMBERS = np.linspace(381.98, 1792.4, num=256)
WINDOW_WIDTH = 10
STEP_SIZE = 5

# =====================================================
# 🎯 2. 核心计算逻辑 (完全还原自 spectrum copy.py)
# =====================================================
def calculate_metrics_and_influence(model, device, strain_idx, samples):
    """计算单个模型对单个菌株的平均特征影响值"""
    model.eval()
    num_points = samples.shape[-1]
    
    spectral_influence = np.zeros_like(samples)
    coverage_count = np.ones(num_points)
    correct_count = 0
    
    # 1. 计算原始概率
    with torch.no_grad():
        inputs = torch.from_numpy(samples).unsqueeze(1).float().to(device)
        outputs = model(inputs)
        probs = F.softmax(outputs, dim=1).cpu().numpy()[:, strain_idx]
        preds = torch.argmax(outputs, dim=1).cpu().numpy()
        correct_count = np.sum(preds == strain_idx)

    # 2. 滑动窗口逻辑
    for start in range(0, num_points, STEP_SIZE):
        end = min(start + WINDOW_WIDTH, num_points)
        if start >= end: continue
        
        covered_samples = samples.copy()
        covered_samples[:, start:end] = 0
        
        with torch.no_grad():
            c_inputs = torch.from_numpy(covered_samples).unsqueeze(1).float().to(device)
            c_probs = F.softmax(model(c_inputs), dim=1).cpu().numpy()[:, strain_idx]
            
        influence = probs - c_probs # 原始概率 - 遮盖后概率
        spectral_influence[:, start:end] += influence[:, np.newaxis]
        coverage_count[start:end] += 1

    # 3. 归一化 (第一遍：样本平均后)
    avg_influence = np.mean(spectral_influence / coverage_count[np.newaxis, :], axis=0)
    if (avg_influence.max() - avg_influence.min()) < 1e-8:
        avg_influence = np.zeros_like(avg_influence)
    else:
        avg_influence = (avg_influence - avg_influence.min()) / (avg_influence.max() - avg_influence.min())
        
    return correct_count / len(samples), avg_influence

# =====================================================
# 📊 3. 绘图与保存逻辑
# =====================================================
def main():
    args = get_args()
    if not os.path.exists(args.data_dir):
        args.data_dir = os.path.join(ROOT_DIR, "data")
    seed_everything(args.seed)
    device = torch.device(args.device)
    os.makedirs(SAVE_ROOT, exist_ok=True)
    
    # 字体加载
    if os.path.exists(FONT_PATH):
        fontManager.addfont(FONT_PATH)
        font_p = FontProperties(fname=FONT_PATH, size=BASE_FONT_SIZE)
    else:
        font_p = FontProperties(size=BASE_FONT_SIZE)

    # 1. 加载数据
    _, _, test_loader = get_dataloaders(args)

    # 2. 模型列表 
    res_p = {"hidden_sizes": [64, 128, 256, 512], "num_blocks": [2, 2, 2, 2], "n_classes": 30}
    model_configs = [
        ("ResNet", ResNet(**res_p), "ResNet.pth"),
        ("SE-ResNet", ResNet(**res_p, use_se=True), "SE-ResNet.pth"),
        ("SA-ResNet", ResNet(**res_p, use_sa=True), "SA-ResNet.pth"),
        ("RCBAM-ResNet", ResNet(**res_p, use_se=True, use_sa=True), "RCBAM-ResNet.pth"),
        ("PACE", Pace(dim=1024, depth=4, n_classes=30), "PACE.pth"),
        ("PGDA-Net", PGDANet(dim=1024, depth=4, n_classes=30), "PGDA-Net.pth")
    ]

    active_models = []
    for name, model, ckpt in model_configs:
        path = os.path.join(CHECKPOINT_ROOT, ckpt)
        if os.path.exists(path):
            model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
            model.to(device).eval()
            active_models.append((name, model))
            print(f"✅ Loaded: {ckpt}")
        else:
            print(f"❌ Missing: {path}")

    # 3. 按菌株循环
    for strain_idx in ORDER:
        strain_name = STRAINS.get(strain_idx, f"Strain_{strain_idx}")
        print(f"Rendering: {strain_name}")
        
        samples = []
        for data, target in test_loader:
            mask = (target == strain_idx)
            if mask.any(): samples.append(data[mask])
        if not samples: continue
        all_samples = torch.cat(samples, dim=0)[:100].cpu().numpy().squeeze()
        avg_spec = np.mean(all_samples, axis=0)

        # 绘图设置
        fig, ax = plt.subplots(figsize=(4, 4))
        cmap = plt.get_cmap("rainbow")
        current_offset = 0
        avg_spec_rev = avg_spec[::-1] 

        for i, (name, model) in enumerate(active_models):
            acc, influence = calculate_metrics_and_influence(model, device, strain_idx, all_samples)
            
            # 平滑并进行第二轮绘图前的归一化，解决颜色不区分的问题
            smoothed = savgol_filter(influence, 30, 2)
            norm_inf = (smoothed - smoothed.min()) / (smoothed.max() - smoothed.min() + 1e-8)
            
            y_pos = avg_spec_rev - current_offset
            points = np.c_[WAVENUMBERS, y_pos].reshape(-1, 1, 2)
            segments = np.concatenate([points[:-1], points[1:]], axis=1)
            lc = LineCollection(segments, cmap=cmap, linewidth=1)
            lc.set_array(norm_inf)
            ax.add_collection(lc)

            # 绘制标签 (带黑色方块 ■)
            ax.text(0.02, 0.96 - i*0.16, f'■ {name} ({acc*100:.1f}%)',
                    transform=ax.transAxes, fontproperties=font_p, weight='bold', va='top')
            current_offset += 1.0

        # 坐标轴外观设置
        for spine in ax.spines.values():
            spine.set_color('black')
            spine.set_linewidth(1)
        ax.tick_params(axis='y', which='both', length=0)
        ax.set_yticklabels([])
        ax.set_xlabel(r'Raman Shift (cm$^{-1}$)', fontproperties=font_p, fontsize=BASE_FONT_SIZE)
        ax.tick_params(axis='x', labelsize=BASE_FONT_SIZE)
        ax.set_xticks([500, 750, 1000, 1250, 1500, 1750]) 
        ax.set_xlim(WAVENUMBERS.min(), WAVENUMBERS.max())
        ax.set_title(strain_name, pad=5, fontproperties=font_p, fontsize=BASE_FONT_SIZE)

        # 还原 Colorbar (Influence Score)
        cbar = fig.colorbar(lc, ax=ax, label='Influence Score (Normalized)', pad=0.02, shrink=0.8)
        cbar.ax.yaxis.label.set_fontproperties(font_p)
        cbar.ax.tick_params(labelsize=BASE_FONT_SIZE)

        ax.set_ylim(-5.2, 1.2)
        plt.margins(0)
        plt.tight_layout(pad=2)

        # 保存结果
        norm_name = re.sub(r'[^a-zA-Z0-9_]', '_', strain_name.strip())
        plt.savefig(os.path.join(SAVE_ROOT, f"spectrum_result_{norm_name}.png"), dpi=300, bbox_inches='tight')
        plt.close()

if __name__ == "__main__":
    main()