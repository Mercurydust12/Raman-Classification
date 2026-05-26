import os
import torch
from config import get_args
from model.model import PGDANet
from utils.utils import seed_everything, EarlyStopping, Engine
from utils.dataset import get_dataloaders

def main():
    args = get_args()
    seed_everything(args.seed)
    
    # 1. 加载 DataLoader
    train_loader, val_loader, test_loader = get_dataloaders(args)

    # 2. 初始化模型
    model = PGDANet(dim=args.dim, depth=args.depth, pool_dim=args.pool_dim, n_classes=args.n_classes)
    
    # 3. 载入权重
    if args.load_path and os.path.exists(args.load_path):
        print(f"--- 载入权重: {args.load_path} ---")
        model.load_state_dict(torch.load(args.load_path, map_location=args.device, weights_only=True))
    
    engine = Engine(model, args)
    save_path = os.path.join(args.save_dir, f"{args.mode}_task{args.task}_best.pth")

    if args.mode in ['train', 'tune']:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        stopper = EarlyStopping(patience=args.patience)
        print(f"--- 开始 {args.mode} 模式训练 ---")
        
        for epoch in range(args.epochs):
            # 获取 Engine 返回的准确率和损失
            _, _, _, t_acc, t_loss = engine.run_epoch(train_loader, optimizer)
            _, _, _, v_acc, v_loss = engine.run_epoch(val_loader)
            
            print(f"Epoch {epoch:03d} | Train Acc: {t_acc:.4f} Loss: {t_loss:.6f} | Val Acc: {v_acc:.4f} Loss: {v_loss:.6f}")
            
            stopper(v_acc, model, save_path)
            if stopper.stop: 
                print("--- 已触发早停，停止训练 ---")
                break

        print(f"--- 训练完成，加载最佳模型进行最终评估 ---")
        model.load_state_dict(torch.load(save_path, map_location=args.device, weights_only=True))

    # 4. 最终评估
    _, _, _, final_acc, final_loss = engine.run_epoch(test_loader)
    print(f"\n[最终结果] 任务类型:{args.task} | 运行模式:{args.mode} | 测试集准确率:{final_acc:.5f} | 测试集损失:{final_loss:.6f}")

if __name__ == "__main__":
    main()

#python main.py --task 30 --load_path ./checkpoints/classification/30-87.90%.pth
#python main.py --task 8 --load_path ./checkpoints/classification/8-98.07%.pth
#python main.py --task 2 --load_path ./checkpoints/classification/2-93.40%.pth