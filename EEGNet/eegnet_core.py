"""EEGNet-8,2 (Lawhern et al. 2018, J. Neural Eng. 15:056013) for the 8-channel x 50-step epochs of the frozen pipeline.
Pure model + training code; no data handling. Hyper-parameters are fixed in PLAN_eegnet.md BEFORE any held-out result is seen."""
import math, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score

# ---- fixed hyper-parameters (see PLAN_eegnet.md); nothing here is tuned
HP = dict(F1=8, D=2, F2=16, kern=32, sep_kern=8, pool1=2, pool2=4, dropout=0.5,
          maxnorm_dw=1.0, maxnorm_fc=0.25, lr=1e-3, batch=64, max_epochs=100, patience=10, pos_weight="sqrt(n_neg/n_pos)")

class EEGNet(nn.Module):
    def __init__(self, n_ch=8, T=50, hp=HP):
        super().__init__()
        F1, D, F2 = hp["F1"], hp["D"], hp["F2"]
        self.conv1 = nn.Conv2d(1, F1, (1, hp["kern"]), padding="same", bias=False)
        self.bn1 = nn.BatchNorm2d(F1)
        self.dw = nn.Conv2d(F1, F1 * D, (n_ch, 1), groups=F1, bias=False)
        self.bn2 = nn.BatchNorm2d(F1 * D)
        self.p1 = nn.AvgPool2d((1, hp["pool1"])); self.d1 = nn.Dropout(hp["dropout"])
        self.sep_dw = nn.Conv2d(F1 * D, F1 * D, (1, hp["sep_kern"]), groups=F1 * D, padding="same", bias=False)
        self.sep_pw = nn.Conv2d(F1 * D, F2, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(F2)
        self.p2 = nn.AvgPool2d((1, hp["pool2"])); self.d2 = nn.Dropout(hp["dropout"])
        n_flat = F2 * ((T // hp["pool1"]) // hp["pool2"])
        self.fc = nn.Linear(n_flat, 1)
        self.hp = hp
    def forward(self, x):                       # x: (B, 1, C, T)
        x = self.d1(self.p1(F.elu(self.bn2(self.dw(self.bn1(self.conv1(x)))))))
        x = self.d2(self.p2(F.elu(self.bn3(self.sep_pw(self.sep_dw(x))))))
        return self.fc(x.flatten(1)).squeeze(-1)
    @torch.no_grad()
    def apply_maxnorm(self):
        self.dw.weight.copy_(torch.renorm(self.dw.weight, 2, 0, self.hp["maxnorm_dw"]))
        self.fc.weight.copy_(torch.renorm(self.fc.weight, 2, 0, self.hp["maxnorm_fc"]))

def to_input(Z):                                # (N, T, C) float -> (N, 1, C, T)
    return np.ascontiguousarray(np.transpose(Z, (0, 2, 1))[:, None], dtype=np.float32)

@torch.no_grad()
def predict(model, X, device, bs=1024):
    model.eval(); out = []
    for i in range(0, len(X), bs): out.append(model(X[i:i + bs].to(device)).float().cpu())
    return torch.cat(out).numpy().astype(np.float64)

def train_eegnet(Xtr, ytr, Xes, yes, seed, device, hp=HP, max_epochs=None):
    """Xtr/Xes numpy (N,1,C,T) float32, y numpy {0,1}. Early stopping and checkpoint choice on validation AUC (es split only)."""
    torch.manual_seed(seed); np.random.seed(seed)
    model = EEGNet(Xtr.shape[2], Xtr.shape[3], hp).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=hp["lr"])
    n_pos, n_neg = float((ytr == 1).sum()), float((ytr == 0).sum())
    pw = torch.tensor(math.sqrt(n_neg / n_pos), device=device)
    Xt, yt = torch.tensor(Xtr, device=device), torch.tensor(ytr, dtype=torch.float32, device=device)
    Xe = torch.tensor(Xes); best, best_state, bad, best_ep, ep = -1.0, None, 0, 0, 0
    for ep in range(1, (max_epochs or hp["max_epochs"]) + 1):
        model.train(); perm = torch.randperm(len(Xt), device=device)
        for i in range(0, len(perm), hp["batch"]):
            idx = perm[i:i + hp["batch"]]
            if len(idx) < 2: continue                      # BatchNorm needs >1 sample
            loss = F.binary_cross_entropy_with_logits(model(Xt[idx]), yt[idx], pos_weight=pw)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); model.apply_maxnorm()
        auc = roc_auc_score(yes, predict(model, Xe, device))
        if auc > best + 1e-4:
            best, bad, best_ep = auc, 0, ep; best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= hp["patience"]: break
    model.load_state_dict(best_state)
    return model, best, ep, best_ep
