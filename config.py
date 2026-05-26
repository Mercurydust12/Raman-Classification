import argparse
import torch

def get_args():
    parser = argparse.ArgumentParser(description="PGDA-Net Spectra Classification")
    
    # 实验设置
    parser.add_argument('--task', type=int, default=30, choices=[2, 8, 30])
    parser.add_argument('--mode', type=str, default='test', choices=['train', 'tune', 'test'])
    parser.add_argument('--device', type=str, default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--seed', type=int, default=2024)
    
    # 路径设置
    parser.add_argument('--data_dir', type=str, default='./data')
    parser.add_argument('--save_dir', type=str, default='./checkpoints')
    parser.add_argument('--load_path', type=str, default=None)
    
    # 超参数 (适配原始代码)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--lr', type=float, default=3e-5)
    parser.add_argument('--weight_decay', type=float, default=1e-3)
    parser.add_argument('--patience', type=int, default=50)
    
    # 模型架构
    parser.add_argument('--dim', type=int, default=1024)
    parser.add_argument('--depth', type=int, default=4)
    parser.add_argument('--pool_dim', type=int, default=256)

    args = parser.parse_args()
    # 关键：2分类必须输出1维 logits 才能适配 BCELoss 和 Sigmoid
    args.n_classes = 1 if args.task == 2 else args.task
    return args


# --- 菌株信息映射 ---
STRAINS = {
    0: "C. albicans", 1: "C. glabrata", 2: "K. aerogenes", 3: "E. coli 1",
    4: "E. coli 2", 5: "E. faecium", 6: "E. faecalis 1", 7: "E. faecalis 2",
    8: "E. cloacae", 9: "K. pneumoniae 1", 10: "K. pneumoniae 2", 11: "P. mirabilis",
    12: "P. aeruginosa 1", 13: "P. aeruginosa 2", 14: "MSSA 1", 15: "MSSA 3",
    16: "MRSA 1", 17: "MRSA 2", 18: "MSSA 2", 19: "S. enterica",
    20: "S. epidermidis", 21: "S. lugdunensis", 22: "S. marcescens", 23: "S. pneumoniae 2",
    24: "S. pneumoniae 1", 25: "S. sanguinis", 26: "Group A Strep.", 27: "Group B Strep.",
    28: "Group C Strep.", 29: "Group G Strep."
}

# --- 绘图排列顺序 ---
STRAIN_ORDER = [16, 17, 14, 18, 15, 20, 21, 24, 23, 26, 27, 28, 29, 25, 6, 7, 5, 3, 4,
                9, 10, 2, 8, 11, 22, 19, 12, 13, 0, 1]

                
ATCC_GROUPINGS = {
    3: 0, 4: 0, 9: 0, 10: 0, 2: 0, 8: 0, 11: 0, 22: 0, 12: 2, 13: 2,
    14: 3, 18: 3, 15: 3, 20: 3, 21: 3, 16: 3, 17: 3, 23: 4, 24: 4,
    26: 5, 27: 5, 28: 5, 29: 5, 25: 5, 6: 5, 7: 5, 5: 6, 19: 1, 0: 7, 1: 7
}