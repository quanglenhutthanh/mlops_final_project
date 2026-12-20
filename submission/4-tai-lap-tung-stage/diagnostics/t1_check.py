"""Kiểm tra T1: không dùng mô hình. Chuỗi dương ở test đã chèn có bao nhiêu dòng giả, và một luật tầm thường cho AUC bao nhiêu."""
import sys, numpy as np, pandas as pd, torch
from pathlib import Path
from sklearn.metrics import roc_auc_score
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT/"tat-ctgan"))
from data import preprocessing as PP
from models.ctgan import CTGANFraud
P = PP.load_processed(str(ROOT/"tat-ctgan/data/processed"))
FC = [c for c in P["feature_cols"] if c != "card_key"]
tr = P["train_df"]; nonneg = [c for c in FC if tr[c].min() >= 0]; del tr
ctgan = CTGANFraud.load(str(ROOT/"artifacts/ctgan_author_e300/ctgan.pkl"))
df = P["test_df"].copy(); df["is_fake"] = 0
for rho in [0.1, 0.2, 0.4]:
    nf = int(df.isFraud.sum()); nl = len(df) - nf
    n = int((rho*nl - (1-rho)*nf)/(1-rho))
    np.random.seed(43); torch.manual_seed(43)
    s = ctgan.sample(n_samples=n, reference_df=df); s["is_fake"] = 1
    m = pd.concat([df, s[[c for c in df.columns if c in s.columns]]], ignore_index=True).sort_values(["card_key","TransactionDT"])
    m["neg"] = (m[nonneg].min(axis=1) < 0).astype(int)
    rows = []
    for k, g in m.groupby("card_key"):
        if len(g) < 3: continue
        t = g.tail(50)
        rows.append((int(g.isFraud.any()), t.is_fake.mean(), t.is_fake.sum(), t.neg.mean(), len(t), int((g.is_fake==0).sum())))
    r = pd.DataFrame(rows, columns=["y","fake_share","fake_n","neg_share","len","real_n"])
    pos, neg = r[r.y==1], r[r.y==0]
    print(f"\nrho={rho}: {n} dòng giả; chuỗi {len(r)}, dương {len(pos)}")
    print(f"  chuỗi dương có ≥1 dòng giả trong 50 dòng cuối: {(pos.fake_n>0).mean():.1%}; chuỗi âm có dòng giả: {(neg.fake_n>0).mean():.1%}")
    print(f"  tỷ lệ dòng giả trong đầu vào chuỗi dương: trung vị {pos.fake_share.median():.0%}, TB {pos.fake_share.mean():.0%}; chuỗi dương toàn dòng giả: {(pos.fake_share==1).mean():.1%}")
    print(f"  độ dài đầu vào: dương trung vị {pos.len.median():.0f} (đủ 50: {(pos.len==50).mean():.0%}), âm trung vị {neg.len.median():.0f} (đủ 50: {(neg.len==50).mean():.0%})")
    print(f"  AUC luật 'có dòng giả' (biết trước): {roc_auc_score(r.y, r.fake_share):.4f}")
    print(f"  AUC luật 'tỷ lệ dòng có giá trị âm ở {len(nonneg)} cột không âm', không mô hình: {roc_auc_score(r.y, r.neg_share):.4f}")
    print(f"  AUC luật 'độ dài đầu vào', không mô hình: {roc_auc_score(r.y, r.len):.4f}")
    print(f"  dòng thật có giá trị âm ở cột không âm: {m.loc[m.is_fake==0,'neg'].mean():.2%}; dòng giả: {m.loc[m.is_fake==1,'neg'].mean():.2%}")
