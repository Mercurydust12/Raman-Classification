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
    'Base': [0.8777, 0.8780, 0.8767, 0.8790, 0.8797],             
    'SE&SA': [0.8753, 0.8763, 0.8767, 0.8770, 0.8773],
    'SA+SE': [0.8737, 0.8740, 0.8746, 0.8730, 0.8733],      
    '-SA': [0.8750, 0.8753, 0.8760, 0.8740, 0.8757],        
    '-SE': [0.8733, 0.8730, 0.8737, 0.8740, 0.8720],        
    '-(SE+SA)': [0.8720, 0.8730, 0.8726, 0.8717, 0.8710]    
}

modules = ['Base', 'SE&SA', 'SA+SE', '-SA', '-SE', '-(SE+SA)']
mod2idx = {mod: idx for idx, mod in enumerate(modules)}

data_values = [raw_data[mod] for mod in modules]
kw_stat, kw_p = stats.kruskal(*data_values)
print("="*60)
print("多组整体秩和检验（Kruskal-Wallis H）结果：")
print(f"统计量(H) = {kw_stat:.4f}, p值 = {kw_p:.4f}")
if kw_p < 0.05:
    print("结论：6组间存在统计学显著差异（p<0.05）")
else:
    print("结论：6组间无统计学显著差异（p≥0.05）")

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

compare_pairs = [
    ('Base', 'SE&SA'),       
    ('SE&SA', 'SA+SE'),     
    ('SA+SE', '-SA'),        
    ('-SA', '-SE'),          
    ('-SE', '-(SE+SA)'),     
    ('-(SE+SA)', 'Base')     
]

sig_results = {}
print("\n" + "="*60)
print("按指定顺序的两两秩和检验（Wilcoxon/Mann-Whitney U）结果：")
print("显著性规则：*** p<0.001, ** p<0.01, * p<0.05, × p≥0.05")  
for idx, (mod1, mod2) in enumerate(compare_pairs, 1):
    wilcox_stat, wilcox_p = stats.ranksums(raw_data[mod1], raw_data[mod2])
    sig_stars = get_significance_stars(wilcox_p)
    sig_results[mod1] = sig_stars 
    sig_text = f"{sig_stars}（显著）" if sig_stars != '×' else "×（不显著）"  
    print(f"第{idx}对：{mod1:12s} vs {mod2:12s} → 统计量 = {wilcox_stat:.4f}, p值 = {wilcox_p:.4f} → {sig_text}")

performance = np.array([np.mean(raw_data[mod]) for mod in modules])
errors = np.array([np.std(raw_data[mod]) for mod in modules])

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
plt.figure(figsize=(4.5, 3)) 

bars = plt.bar(
    modules, performance,
    yerr=errors,
    capsize=3,
    color=sns.color_palette("mako", len(modules)),
    linewidth=0.5
)
ax = plt.gca()  

y_offset = 0.0005  
for mod in modules:
    if mod in sig_results:  
        idx = mod2idx[mod]  
        y_pos = performance[idx] + errors[idx] + y_offset
        plt.text(
            x=idx, y=y_pos, s=sig_results[mod],
            fontproperties=label_font,
            ha='left', va='bottom',  
            fontweight='bold', color='black'  
        )


plt.title("Attention ablation experiment", fontproperties=arial_font)
plt.ylabel("Accuracy%", fontproperties=arial_font)
plt.xticks(rotation=0, ha='center', fontproperties=arial_font)
plt.yticks(fontproperties=arial_font)
plt.ylim(0.86, 0.885) 
ax.spines['right'].set_visible(False)
ax.spines['top'].set_visible(False)
ax.yaxis.set_ticks(np.arange(0.86, 0.881, 0.005))
plt.tight_layout()  

save_path = os.path.join(ROOT_DIR, "img/ablation/To-attention.png")
plt.savefig(
    save_path,
    dpi=300,
    bbox_inches='tight',
    transparent=False
)

print("\n✅ 图表已成功保存为：{}（含多级别显著性星号标注）".format(save_path))
plt.show()