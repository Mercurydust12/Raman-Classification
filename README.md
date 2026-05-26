# 🦠 PGDA-Net: Pre-Gradient Dual Attention Network for Bacterial Raman Spectra Classification

本项目是论文 **《基于拉曼光谱与深度学习的致病菌及耐药性快速识别网络》** 的官方 PyTorch 实现代码库。

我们提出了一种高度鲁棒且轻量化的单模型深度学习架构 —— **PGDA-Net**。利用前置梯度卷积与通道-空间双重注意力机制（Dual Attention），实现了单细胞级别拉曼光谱的特征级重构与精细化多校准，针对临床常见菌株分类、经验性抗生素用药分组及特定的耐药性表型鉴别（MRSA/MSSA）展现出卓越的检测效能与跨队列泛化潜力。

---

## 📑 目录
- [🌟 核心架构设计](#-核心架构设计)
- [🛠️ 环境依赖与安装](#️-环境依赖与安装)
- [📊 数据集准备与规范](#-数据集准备与规范)
- [🚀 快速开始与验证](#-快速开始与验证)
- [💻 模型训练 (Training)](#-模型训练-training)
- [🎯 临床队列微调 (Fine-tuning)](#-临床队列微调-fine-tuning)
- [🎨 论文图表绘制与可视化 (Visualization)](#-论文图表绘制与可视化-visualization)
- [📂 项目目录树](#-项目目录树)
- [📚 参考文献](#-参考文献)

---

## 🌟 核心架构设计

拉曼光谱能够提供单细胞尺度的生物指纹信息，但生物信号微弱且环境背景噪声复杂。PGDA-Net 采用了两阶段的分层提取范式：

1. **梯度前置双校准网络 (Pre-Gradient Dual Attention Module)**
   - 包含四层级联的 `DualAttention` 单元，将 1 维输入特征通过 `1 -> 128 -> 256 -> 512 -> 1024` 阶梯式扩张。
   - 内部集成两阶段注意力机制：**通道注意力 (SE)** 优先解耦并筛选关键的光谱频段权重；**空间注意力 (SA, RamanAttention)** 随后在此基础上精确定位显著的指纹特征峰位。通过“先通道、后空间”的级联拓扑避免噪声干扰。
2. **深度可分离卷积主干 (Lightweight Backbone)**
   - 包含四层 `BasicBlock` 单元。严格遵循“先分后合”的轻量化原则，将传统标准卷积原本一次性完成的“空间+通道”联合映射拆解。首先由逐通道卷积 (Depthwise Conv) 提取局部空间特征，再利用 1x1 点卷积 (Pointwise Conv) 融合通道间特征，平衡局部感受野与参数开销。

---

## 🛠️ 环境依赖与安装

项目基于 Python 3.10 以及 PyTorch 深度学习框架开发。请遵循以下步骤配置完全隔离的 Conda 运行环境。

### 1. 创建并激活虚拟环境
```bash
conda create -n pgda-net python=3.10 -y
conda activate pgda-net
```

### 2. 安装 PyTorch 算力底座
请根据您的 NVIDIA 显卡驱动及 CUDA 版本选择合适的安装指令（推荐使用 CUDA 11.8 或 12.1）：

```bash
# For CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# For CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 3. 安装依赖三方库
项目包含科学计算、信号处理、统计评估以及高分辨率图表绘制脚本，需一键安装以下包：

```bash
pip install numpy scipy scikit-learn matplotlib seaborn pandas tqdm jupyter
```

---

## 📊 数据集准备与规范

本项目未内置原始拉曼光谱数据集。核心基准选用广泛认可的公共数据集 Bacteria-ID（源自 Ho 等人 2019 年发表于 Nature Communications 的工作）。
用户需自行将拉曼数据转换为统一的矩阵格式，并严格按照如下目录放置于 `data/` 下：

```plaintext
data/
├── X_reference.npy     # 训练参考集特征。矩阵形状为 (N_ref, L)，如 (60000, 256) 或原始多维波长点
├── y_reference.npy     # 训练参考集标签。形状为 (N_ref, 1) 或 (N_ref,)，值域范围 0~29
├── X_finetune.npy      # 临床微调集特征。形状为 (N_tune, L)，包含跨设备/跨个体或多患者光谱
├── y_finetune.npy      # 临床微调集标签。形状为 (N_tune, 1)，用于进行跨年份临床域适应性微调
├── X_test.npy          # 独立盲测集特征。形状为 (N_test, L)，用于评估模型最终泛化精度
└── y_test.npy          # 独立盲测集标签。形状为 (N_test, 1)，包含 30 种类致病菌金标准
```

**数据预处理特性说明：**代码在加载数据时内置了完整的预处理和增强流水线 (`utils/dataset.py`)。原始光谱输入后，会自动进行 Savitzky-Golay 滤波器平滑去噪。之后，通过一维自适应平均池化层 (`F.adaptive_avg_pool1d`)，自动将所有不同波长范围的光谱统一重采样并压缩至 256 维固定波长点。因此，用户无需提前对多格式光谱进行手动下采样对齐。

---

## 🚀 快速开始与验证

如果您已经训练完成或下载了最佳权重包（通常保存于 `checkpoints/`），可以直接在独立测试集上进行纯推理与指标评估：

```bash
# 验证 Task 30 (菌株级别 30 分类精细化任务)
python main.py --mode test --task 30 --load_path ./checkpoints/classification/30-87.90%.pth

# 验证 Task 8 (临床经验性抗生素治疗 8 分组任务)
python main.py --mode test --task 8 --load_path ./checkpoints/classification/8-98.07%.pth

# 验证 Task 2 (耐药菌二分类任务: 区分 MRSA 和 MSSA)
python main.py --mode test --task 2 --load_path ./checkpoints/classification/2-93.40%.pth
```

---

## 💻 模型训练 (Training)

通过 `--mode train` 启动基础参考集预训练。在训练期间，数据流水线将自动激活专为拉曼光谱设计的多阶段数据增强策略（包括以 0.5 的概率随机注入高斯噪声、执行均值模糊、幅度轴随机缩放、以及随机零值区域遮蔽 Masking），以迫使网络学习更稳健的生物化学特征并有效抑制过拟合。

### 1. 菌株级别分类预训练 (Task 30)
```bash
python main.py \
  --mode train \
  --task 30 \
  --batch_size 16 \
  --epochs 100 \
  --lr 3e-5 \
  --weight_decay 1e-3 \
  --patience 15
```

### 2. 临床抗生素用药分组预训练 (Task 8)
模型会自动根据 `config.py` 内置的 `ATCC_GROUPINGS` 字典，将 30 类菌株离散标签自动合并映射为 8 类广义治疗组（包含 Vancomycin、Ceftriaxone、Penicillin、Daptomycin、Meropenem、Ciprofloxacin、TZP、Caspofungin）。

```bash
python main.py --mode train --task 8 --epochs 100 --batch_size 32 --lr 1e-4
```

### 3. 耐药性鉴别二分类预训练 (Task 2)
模型会自动过滤数据集，仅提取出耐甲氧西林金黄色葡萄球菌 (MRSA) 与甲氧西林敏感金黄色葡萄球菌 (MSSA) 相关的光谱样本（对应原始标签 14, 15, 18, 16, 17），重映射为耐药(1)和敏感(0)。此时损失函数自动切换为二进制交叉熵 BCELoss，输出层应用 Sigmoid 激活：

```bash
python main.py --mode train --task 2 --epochs 80 --lr 5e-5
```

---

## 🎯 临床队列微调 (Fine-tuning)

为了跨越“实验室基准数据集”与“真实临床患者个体”之间的生物异质性鸿沟，网络支持将 `--mode` 切换为 `tune`。在此模式下，数据加载器将自动读取 `X_finetune.npy` 域内样本。该功能可完美复现论文手稿中跨年份临床微调实验（2018-clinical 与 2019-clinical 验证队列）。

**临床微调操作流程：**
1. **加载预训练底座：**首先指定加载此前在 8 类广义抗生素分组任务上训练达到的最佳模型权重（作为初始化参数）。
2. **域自适应微调：**通过微调少量的患者特异性原始光谱，消除设备基线漂移与异质性干扰，使模型边界快速收敛。

```bash
# 载入 Task 8 预训练权重，对 finetune 数据集进行临床自适应微调
python main.py \
  --mode tune \
  --task 8 \
  --load_path ./checkpoints/train_task8_best.pth \
  --lr 1e-5 \
  --epochs 10
```

---

## 🎨 论文图表绘制与可视化 (Visualization)

为了摆脱“黑盒”模型的属性缺陷，并实现学术图表的高质量输出，我们在 `draw/` 目录下提供了完整的流形解耦、特征显著性以及消融分析可视化工具链。

### 1. 30类致病菌株原始光谱指纹形态绘制
分析光谱的整体趋势与个体高频噪声干扰的对比图（图 2）：
```bash
python draw/spectrum.py
```
*输出热图路径：`./img/spectrum_vis/` 下各个菌株的标准轮廓线。*

### 2. t-SNE 流形流体降维可视化
定性分析未经深度编码的原始光谱向量与经 PGDA-Net 主干网络处理后的高维全局特征向量在二维平面上的类间分离度（图 9）：
```bash
python draw/t-SNE.py
```
*渲染图路径：`./img/t-SNE/tsne.png`*

### 3. 基于滑动窗口局部遮挡法的特征显著性分析
通过计算沿光谱轴方向局部零值掩膜处理后模型置信度的衰减差异，生成光谱热力图，在生化维度上验证模型决策是否真正聚焦于高价值分子振动特征峰（图 8）：
```bash
python draw/To-attention.py
```
*渲染图路径：`./img/spectrum_vis/attention_heatmap.png`*

### 4. 核心组件拓扑与协同效应消融柱状图绘制
生成关于梯度递增金字塔、双注意力串并联拓扑、感受野卷积核大小的性能变动消融图（图 5）：
```bash
python draw/To-gradient.py
python draw/To-attention-gradient.py
python draw/To-patch.py
```
*生成图路径：`./img/ablation/`*

---

## 📂 项目目录树

```plaintext
Raman-Classification/
├── main.py               # 程序总控制入口：统一封装了 train、tune、test 核心管线
├── config.py             # 实验全局配置中心：包含多任务设定、超参数、菌株抗生素组字典映射
├── model/
│   └── model.py          # 核心架构定义：包含 PGDANet, RamanAttention(SA), ChannelAttention(SE)
├── utils/
│   ├── dataset.py        # 数据集容器及拉曼光谱滤波增强器 (Smooth, Blur, Noise, Mask)
│   └── utils.py          # 基础训练引擎 (Engine), 早停机制 (EarlyStopping), 统计器 (AverageMeter)
├── draw/                 # 论文绘图专用代码库：包含完整的可视化实验脚本
│   ├── spectrum.py       # 原始光谱与平均轮廓对比绘图脚本
│   ├── t-SNE.py          # t-分布随机邻域嵌入特征流形降维图绘制
│   ├── To-attention.py   # 滑动窗口特征敏感度分析热力图生成代码
│   ├── To-gradient.py    # 梯度金字塔特征扩张消融分析绘图
│   ├── To-patch.py       # 局部感受野尺寸消融柱状图绘制
│   └── To-attention-gradient.py # 梯度与注意力机制协同效能消融绘图
├── img/                  # 论文成果可视化图片输出总目录
│   ├── matrix/           # 精细分类、广义用药混淆矩阵、二分类 ROC 及 AUC 曲线图
│   ├── ablation/         # 核心消融实验高质量柱状图汇总
│   ├── spectrum_vis/     # 细菌指纹光谱图与关键波段关注度热力图
│   └── t-SNE/            # 特征空间界限分明、紧凑分离的二维流形降维散点图
├── data/                 # 外部拉曼光谱原始 Numpy 数据矩阵存放目录 (.npy 格式)
└── checkpoints/          # 阶段性最优模型权重及权重状态字典映射保存路径 (.pth 格式)
```

---

## 📚 参考文献

如果您在学术研究中使用了本项目的网络模型或数据增强管线，请引用以下经典及前沿文献成果：

* **[基准数据集与1D-ResNet]** Ho, C.-S., Jean, N., Hogan, C. A., et al. "Rapid identification of pathogenic bacteria using Raman spectroscopy and deep learning." *Nature Communications*, 2019, 10, 4927.
* **[多尺度多感受野CNN]** Deng, L., Zhong, Y., Wang, M., Zheng, X., & Zhang, J. "Scale-adaptive deep model for bacterial Raman spectra identification." *IEEE Journal of Biomedical and Health Informatics*, 2022, 26(1), 369-378.
* **[PACE轻量化峰形平衡]** Lu, X.-Y., Wang, C.-Y., Tang, H., et al. "Patch-based convolutional encoder: A deep learning algorithm for spectral classification balancing the local and global information." *Analytical Chemistry*, 2024, 96, 2866-2873.
* **[CM-Net多架构协同互学习]** Chen, J., Hu, J., Xue, C., et al. "Combined mutual learning net for Raman spectral microbial strain identification." *Analytical Chemistry*, 2024, 96, 5824-5831.
* **[RamanNet单滤波器大核设计]** Zhou, B., Tong, Y.-K., Zhang, R., & Ye, A. "RamanNet: a lightweight convolutional neural network for bacterial identification based on Raman spectra." *RSC Advances*, 2022, 12, 26463-26469.
