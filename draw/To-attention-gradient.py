import os
import sys
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats
from matplotlib.font_manager import FontProperties
import warnings
warnings.filterwarnings('ignore')  
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(ROOT_DIR)

raw_data = {
    'Base': {
        'With': [0.8797, 0.8790, 0.8780, 0.8777, 0.8767],       
        'Without': [0.8750, 0.8733, 0.8720, 0.8717, 0.8710]     
    },
    'SE&SA': {
        'With': [0.8773, 0.8770, 0.8767, 0.8763, 0.8753],       
        'Without': [0.8723, 0.8717, 0.8713, 0.8710, 0.8703]     
    },
    'SA+SE': {
        'With': [0.8746, 0.8740, 0.8737, 0.8733, 0.8730],       
        'Without': [0.8723, 0.8720, 0.8713, 0.8710, 0.8707]     
    },
    '-SA': {
        'With': [0.8760, 0.8757, 0.8753, 0.8750, 0.8740],       
        'Without': [0.8713, 0.8710, 0.8707, 0.8703, 0.8700]     
    },
    '-SE': {
        'With': [0.8740, 0.8737, 0.8733, 0.8730, 0.8720],       
        'Without': [0.8726, 0.8720, 0.8717, 0.8713, 0.8703]     
    },
    '-(SE+SA)': {
        'With': [0.8730, 0.8729, 0.8720, 0.8717, 0.8710],       
        'Without': [0.8703, 0.8697, 0.8693, 0.8690, 0.8683]     
    }
}


modules = ['Base', 'SE&SA', 'SA+SE', '-SA', '-SE', '-(SE+SA)']
mod2idx = {mod: idx for idx, mod in enumerate(modules)}

all_with_data = [raw_data[mod]['With'] for mod in modules]
all_without_data = [raw_data[mod]['Without'] for mod in modules]
all_data = all_with_data + all_without_data

kw_stat, kw_p = stats.kruskal(*all_data)
print("="*60)
print("多组整体秩和检验（Kruskal-Wallis H）结果（所有With/Without组）：")
print(f"统计量(H) = {kw_stat:.4f}, p值 = {kw_p:.4f}")
if kw_p < 0.05:
    print("结论：所有组间存在统计学显著差异（p<0.05）")
else:
    print("结论：所有组间无统计学显著差异（p≥0.05）")

def get_significance_stars(p_value):
    """根据p值返回对应显著性星号（学术通用规则）"""
    if p_value < 0.001:
        return '***'
    elif p_value < 0.01:
        return '**'
    elif p_value < 0.05:
        return '*'
    else:
        return '×'  

sig_results = {}
print("\n" + "="*60)
print("每组内两两秩和检验（With Gradient vs Without Gradient）结果：")
print("显著性规则：*** p<0.001, ** p<0.01, * p<0.05, × p≥0.05")

for idx, mod in enumerate(modules, 1):
    wilcox_stat, wilcox_p = stats.ranksums(raw_data[mod]['With'], raw_data[mod]['Without'])
    sig_stars = get_significance_stars(wilcox_p)
    sig_results[mod] = sig_stars  
    sig_text = f"{sig_stars}（显著）" if sig_stars != '×' else "×（不显著）"
    print(f"第{idx}组：{mod:12s} → With vs Without → 统计量 = {wilcox_stat:.4f}, p值 = {wilcox_p:.4f} → {sig_text}")

performance_with_grad = np.array([np.mean(raw_data[mod]['With']) for mod in modules])
errors_with_grad = np.array([np.std(raw_data[mod]['With']) for mod in modules])

performance_without_grad = np.array([np.mean(raw_data[mod]['Without']) for mod in modules])
errors_without_grad = np.array([np.std(raw_data[mod]['Without']) for mod in modules])

font_path = os.path.join(ROOT_DIR, "Arial.ttf")
if os.path.exists(font_path):
    print("\n✅ 字体文件找到并加载：{}".format(font_path))
    arial_font = FontProperties(fname=font_path, size=8)
    label_font = FontProperties(fname=font_path, size=10)  
else:
    print(f"\n❌ 未找到 Arial.ttf！使用默认字体")
    arial_font = FontProperties(size=8)
    label_font = FontProperties(size=10)


plt.rcParams['axes.unicode_minus'] = False  
plt.figure(figsize=(5, 3.5)) 
bar_width = 0.35 
x = np.arange(len(modules))  

bars1 = plt.bar(
    x - bar_width/2,  
    performance_with_grad,  
    bar_width,  
    yerr=errors_with_grad,  
    capsize=3,
    color=sns.color_palette("mako", 1)[0],  
    linewidth=0.5,
    label='With Gradient' 
)

bars2 = plt.bar(
    x + bar_width/2, 
    performance_without_grad,  
    bar_width,  
    yerr=errors_without_grad,  
    capsize=3,
    color=sns.color_palette("mako", 2)[0],  
    linewidth=0.5,
    label='Without Gradient' 
)

y_offset = 0.0003  
for mod in modules:
    if mod in sig_results:
        idx = mod2idx[mod]  
        max_perf = max(performance_with_grad[idx] + errors_with_grad[idx], 
                       performance_without_grad[idx] + errors_without_grad[idx])
        y_pos = max_perf + y_offset
        plt.text(
            x=idx, y=y_pos, s=sig_results[mod],
            fontproperties=label_font,
            ha='left', va='bottom',  
            fontweight='bold', color='black' 
        )

plt.title("Ablation Experiment", fontproperties=arial_font)
plt.ylabel("Accuracy%", fontproperties=arial_font)
plt.xticks(x, modules, fontproperties=arial_font, rotation=0, ha='center')
plt.yticks(fontproperties=arial_font)
plt.legend(prop=arial_font, loc='upper right')  

all_performances = np.concatenate([performance_with_grad, performance_without_grad])
all_errors = np.concatenate([errors_with_grad, errors_without_grad])
top = float(np.max(all_performances + all_errors))
plt.ylim(0.86, top + 0.003) 

ax = plt.gca()
ax.spines['right'].set_visible(False)
ax.spines['top'].set_visible(False)
ax.yaxis.set_ticks([]) 

plt.tight_layout()
save_path = os.path.join(ROOT_DIR, "img/ablation/To-attention-gradient.png")
plt.savefig(
    save_path,
    dpi=300,
    bbox_inches='tight',
    transparent=False
)

print(f"\n✅ 图表已成功保存为：{save_path}（含组内显著性星号标注）")
plt.show()