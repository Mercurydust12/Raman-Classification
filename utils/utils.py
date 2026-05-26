import os
import random
import numpy as np
import torch
from sklearn.metrics import accuracy_score

def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

class AverageMeter:
    def __init__(self): self.reset()
    def reset(self): self.avg = self.sum = self.cnt = 0
    def update(self, val, n=1):
        self.sum += val * n; self.cnt += n; self.avg = self.sum / self.cnt

class EarlyStopping:
    def __init__(self, patience=10):
        self.patience = patience; self.counter = 0; self.best = None; self.stop = False
    def __call__(self, score, model, path):
        if self.best is None:
            self.best = score; self.save(model, path)
        elif score < self.best + 1e-4:
            self.counter += 1
            if self.counter >= self.patience: self.stop = True
        else:
            self.best = score; self.save(model, path); self.counter = 0
    def save(self, model, path):
        if not os.path.exists(os.path.dirname(path)): os.makedirs(os.path.dirname(path))
        torch.save(model.state_dict(), path)

class Engine:
    def __init__(self, model, args):
        self.model = model.to(args.device)
        self.args = args
        self.is_binary = (args.task == 2)
        # 根据任务类型选择损失函数
        self.criterion = torch.nn.BCELoss() if self.is_binary else torch.nn.CrossEntropyLoss()

    def run_epoch(self, loader, optimizer=None):
        """
        统一的运行函数。
        返回: (probs, preds, trues, accuracy, loss)
        """
        if optimizer: self.model.train()
        else: self.model.eval()
        
        loss_m = AverageMeter()
        all_probs, all_preds, all_trues = [], [], []
        
        for x, y in loader:
            x, y = x.to(self.args.device), y.to(self.args.device)
            
            if optimizer:
                optimizer.zero_grad()
                out = self.model(x)
                if self.is_binary: out = torch.sigmoid(out)
                loss = self.criterion(out, y)
                loss.backward()
                optimizer.step()
            else:
                with torch.no_grad():
                    out = self.model(x)
                    if self.is_binary: out = torch.sigmoid(out)
                    loss = self.criterion(out, y)

            # 保存概率、预测和真实值
            prob_batch = out.detach().cpu().numpy()
            all_probs.append(prob_batch)
            
            if self.is_binary:
                # 二分类预测逻辑
                pred = (out >= 0.5).float().cpu().numpy().flatten()
                true = y.cpu().numpy().flatten()
            else:
                # 多分类预测逻辑
                pred = torch.argmax(out, dim=1).cpu().numpy().flatten()
                true = y.cpu().numpy().flatten()
            
            all_preds.extend(pred)
            all_trues.extend(true)
            loss_m.update(loss.item(), x.size(0))

        # 整理返回格式
        final_probs = np.concatenate(all_probs, axis=0) if not self.is_binary else np.concatenate(all_probs).flatten()
        final_preds = np.array(all_preds)
        final_trues = np.array(all_trues)
        acc = accuracy_score(final_trues, final_preds)
        
        return final_probs, final_preds, final_trues, acc, loss_m.avg