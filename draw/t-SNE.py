import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties


# 1. 动态设置路径，确保能导入根目录模块
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(ROOT_DIR)

from model.model import PGDANet
from utils.dataset import get_dataloaders
from utils.utils import seed_everything
from config import get_args, STRAINS, STRAIN_ORDER as ORDER_LIST

# ==========================================
# 0. 基础配置
# ==========================================
# 路径定义
FONT_PATH = os.path.join(ROOT_DIR, "Arial.ttf")
SAVE_DIR = os.path.join(ROOT_DIR, "img/t-SNE")
MODEL_WEIGHT_PATH = os.path.join(ROOT_DIR, "checkpoints/classification/30-87.90%.pth")

os.makedirs(SAVE_DIR, exist_ok=True)
SAVE_FIG_PATH = os.path.join(SAVE_DIR, "tsne.png")

# 字体加载
if os.path.exists(FONT_PATH):
    arial_font = FontProperties(fname=FONT_PATH, size=8)
    arial_bold = FontProperties(fname=FONT_PATH, size=8, weight='bold')
else:
    arial_font = FontProperties(size=8)
    arial_bold = FontProperties(size=8, weight='bold')

# ==========================================
# 🎯 核心逻辑：特征提取函数
# ==========================================
def extract_model_features(model, x):
    """手动提取分类头之前的特征（不改动原始model.py）"""
    # 模拟 forward 流程提取特征
    x = F.adaptive_avg_pool1d(x, model.pool_dim)
    for empblock in model.empbone:
        x = empblock(x)
    x = model.dropout(x)
    for block in model.backbone:
        x = block(x)
    # 对应 head: AdaptiveAvgPool1d(1) -> Flatten
    feature = model.head[0](x)
    feature = model.head[1](feature)
    return feature

# ==========================================
# 🚀 t-SNE 可视化主函数
# ==========================================
def run_tsne_visualization():
    args = get_args()
    seed_everything(args.seed)
    device = torch.device(args.device)

    # 1. 加载测试数据 (复用 dataset.py 的 get_dataloaders)
    print("Loading test dataset...")
    # 强制修正数据目录以适配父目录执行
    if not os.path.exists(args.data_dir):
        args.data_dir = os.path.join(ROOT_DIR, "data")
    
    _, _, test_loader = get_dataloaders(args)
    
    # 提取一批全量测试数据（假设batch_size够大或循环提取）
    all_data, all_labels = [], []
    for data, labels in test_loader:
        all_data.append(data)
        all_labels.append(labels)
    
    test_data = torch.cat(all_data, dim=0).to(device)
    test_labels = torch.cat(all_labels, dim=0).cpu().numpy()

    # 2. 加载模型 & 提特征
    print(f"Loading model from: {MODEL_WEIGHT_PATH}")
    model = PGDANet(n_classes=30, dim=1024, depth=4, kernel_size=9, pool_dim=256).to(device)
    model.load_state_dict(torch.load(MODEL_WEIGHT_PATH, map_location=device, weights_only=True))
    model.eval()

    with torch.no_grad():
        model_features = extract_model_features(model, test_data).cpu().numpy()
    
    raw_data = test_data.cpu().numpy().reshape(len(test_labels), -1)

    # 3. t-SNE 计算 (保留原始参数)
    print("Running t-SNE (Raw & Features)...")
    tsne_params = dict(n_components=2, random_state=42, perplexity=40, init='pca', learning_rate='auto')
    
    raw_emb = TSNE(**tsne_params).fit_transform(raw_data)
    feat_emb = TSNE(**tsne_params).fit_transform(model_features)

    # 4. 绘图 (严格按照 Arial 8pt, 原始布局)
    print("Plotting results...")
    cmap1 = plt.get_cmap('tab20b')
    cmap2 = plt.get_cmap('tab20c')
    colors = [cmap1(i) for i in np.linspace(0, 1, 20)] + [cmap2(i) for i in np.linspace(0, 1, 10)]
    markers = ['o', 'v', '^', '<', '>', 's', 'p', '*', 'h', 'D'] * 3

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), dpi=300)

    def style_axis(ax, title_text):
        ax.set_title(title_text, fontproperties=arial_bold, pad=10)
        ax.set_xlabel("t-SNE Dimension 1", fontproperties=arial_font)
        ax.set_ylabel("t-SNE Dimension 2", fontproperties=arial_font)
        ax.set_xticks([]); ax.set_yticks([])

    def plot_scatter(ax, embedding):
        for i, cls_idx in enumerate(ORDER_LIST):
            mask = test_labels == cls_idx
            if not np.any(mask): continue
            ax.scatter(
                embedding[mask, 0], embedding[mask, 1],
                color=colors[i], label=STRAINS.get(cls_idx, f"C{cls_idx}"),
                marker=markers[i % len(markers)], s=10, alpha=0.5, linewidths=0
            )

    plot_scatter(axes[0], raw_emb)
    style_axis(axes[0], "Raw Input Spectra")

    plot_scatter(axes[1], feat_emb)
    style_axis(axes[1], "PGDA-Net Features")

    # 单列图例布局
    handles, labels = axes[1].get_legend_handles_labels()
    plt.subplots_adjust(left=0.06, right=0.78, bottom=0.12, top=0.9, wspace=0.25)
    
    fig.legend(handles, labels, loc='center left', bbox_to_anchor=(0.79, 0.5),
               ncol=1, frameon=False, prop=arial_font, labelspacing=0.4, handletextpad=0.2)

    plt.savefig(SAVE_FIG_PATH, dpi=300, bbox_inches='tight')
    print(f"✅ Success! Figure saved at: {SAVE_FIG_PATH}")

if __name__ == "__main__":
    run_tsne_visualization()