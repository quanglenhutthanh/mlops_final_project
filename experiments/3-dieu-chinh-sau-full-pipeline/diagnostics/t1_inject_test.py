"""T1: chèn dòng giả CTGAN vào val/test theo đúng cách code tác giả làm với train, rồi chấm lại
bằng mô hình đã lưu. Chỉ suy luận, không huấn luyện, không ghi gì vào repo."""
import sys, json, yaml, torch, numpy as np, pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "tat-ctgan"; PROC = CODE / "data" / "processed"
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))

import data.dataset as DS
from data import preprocessing as PP
from data.dataset import FraudSequenceDataset, collate_fn
from models.ctgan import CTGANFraud
from models.tat_ctgan import TATCTGANFramework
from utils.metrics import compute_all_metrics
from torch.utils.data import DataLoader

P = PP.load_processed(str(PROC))
FC = [c for c in P["feature_cols"] if c != "card_key"]
MU = P["train_df"][FC].mean()
SD = P["train_df"][FC].std().replace(0, 1).fillna(1)
del P["train_df"]

def loader(df):
    df = df.copy()
    df[FC] = ((df[FC] - MU[FC]) / SD[FC]).astype(np.float32)
    f, d, l = DS.build_sequence_dataset(df, FC, 3, 50)
    return DataLoader(FraudSequenceDataset(f, d, l, 50), batch_size=128, shuffle=False,
                      collate_fn=collate_fn, num_workers=0)

ctgan = CTGANFraud.load(str(ROOT / "artifacts" / "ctgan_author_e300" / "ctgan.pkl"))

def balanced(df, rho, seed):
    """Công thức n_syn của tác giả, áp cho phần df (val hoặc test)."""
    nf = int(df["isFraud"].sum()); nl = len(df) - nf
    n = int(max(0, (rho * nl - (1 - rho) * nf) / (1 - rho)))
    if n == 0:
        return df, 0
    np.random.seed(seed); torch.manual_seed(seed)
    synth = ctgan.sample(n_samples=n, reference_df=df)
    for c in FC:
        if c not in synth.columns:
            synth[c] = 0.0
    keep = [c for c in df.columns if c in synth.columns]
    return pd.concat([df, synth[keep]], ignore_index=True), n

MODELS = {"03c (train có CTGAN tác giả)": "stage2_scaled",
          "03h (train có CTGAN thư viện)": "stage2_ctgan_lib",
          "03g (train không CTGAN)": "stage2_no_ctgan"}
sets = {}
for rho in [0.0, 0.10, 0.20, 0.40]:
    v, nv = balanced(P["val_df"], rho, 42)
    t, nt = balanced(P["test_df"], rho, 43)
    sets[rho] = (loader(v), loader(t), nv, nt)
    print(f"rho={rho}: dòng giả val={nv}, test={nt}", flush=True)

rows = []
for name, art in MODELS.items():
    A = ROOT / "artifacts" / art
    cfg = yaml.safe_load(open(A / "config.yaml"))
    fw = TATCTGANFramework(cfg, n_features=len(FC)); fw.build_transformer()
    fw.transformer.load_state_dict(torch.load(A / "transformer.pt", map_location=fw.device)); fw.transformer.eval()
    for rho, (vl, tl, nv, nt) in sets.items():
        vp, vy = fw.predict(vl); tp, ty = fw.predict(tl)
        m = compute_all_metrics(ty, tp, val_labels=vy, val_probs=vp)
        rows.append({"mô hình": name, "tỷ lệ gian lận đích ở val/test": rho, "dòng giả trong test": nt,
                     "chuỗi test": len(ty), "chuỗi dương": int(ty.sum()),
                     **{k: round(float(m[k]), 4) for k in ["auc_roc", "auc_pr", "precision", "recall", "f1", "fpr_at_90pct_recall"]}})
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(OUT / "t1_results.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False))
