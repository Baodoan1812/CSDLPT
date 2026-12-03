"""PHASE 2 — Đánh giá GIÁ TRỊ THÔNG TIN của các đặc trưng
 1. Kiểm tra f0 ước lượng so với nhãn nốt (tỉ lệ đúng / sai quãng tám)
 2. Điểm Fisher từng đặc trưng (khả năng tách nhạc cụ, tách gỗ/đồng)
 3. Precision@5 (cosine, bỏ chính nó) cho từng nhóm và từng tổ hợp, có/không trọng số,
    kèm phiên bản LOẠI các file cùng nhạc cụ + cùng nốt (tránh kết quả cao ảo)
 4. Ma trận tương quan, boxplot, PCA
 5. Lưu tham số chuẩn hoá (mean, std, trọng số, giá trị điền) cho Phase 3–4"""
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity
from config import *

feat = pd.read_csv(OUT_DIR / "features.csv")
meta = pd.read_csv(DATASET_DIR / "metadata.csv")[["id", "midi", "pitch", "dynamics_group"]]
feat = feat.merge(meta, on="id", how="left")
cols = [c for c in feat.columns if c[:2] in ("T_", "S_", "H_", "M_", "C_")]
grp = np.array([c[0] for c in cols])
d = FIG_DIR / "dac_trung"; d.mkdir(parents=True, exist_ok=True)
y_inst = feat.instrument.to_numpy(dtype=str)
y_fam = feat.family.to_numpy(dtype=str)
y_midi = feat.midi.to_numpy()

# ---------- 1. Kiểm tra f0
diff = feat.H_f0_midi - feat.midi
kind = np.select([feat.f0_missing, diff.abs() <= 1, (diff.abs() - 12).abs() <= 1, (diff.abs() - 24).abs() <= 1],
                 ["khong_uoc_luong_duoc", "dung", "lech_1_quang_tam", "lech_2_quang_tam"], "sai_khac")
f0chk = feat[["id", "file_path", "instrument", "pitch", "midi", "H_f0_midi"]].assign(chenh_lech_nua_cung=diff.round(2), ket_qua=kind)
f0chk.to_csv(OUT_DIR / "f0_check.csv", index=False, encoding="utf-8-sig")
f0_tab = pd.crosstab(f0chk.instrument, f0chk.ket_qua, margins=True, margins_name="TỔNG")
f0_tab.to_csv(OUT_DIR / "f0_check_tong_hop.csv", encoding="utf-8-sig")
print("=== 1. f0 ước lượng so với nhãn (sai số ≤ 1 nửa cung là 'dung') ===")
print(f0_tab.to_string()); print(f"Tỉ lệ đúng: {(kind == 'dung').mean():.1%}\n")

# ---------- chuẩn hoá + trọng số theo nhóm
mean, std = feat[cols].mean(), feat[cols].std(ddof=0).replace(0, 1)
Z = ((feat[cols] - mean) / std).to_numpy()
dims = {g: int((grp == g).sum()) for g in "TSHMC"}
w = np.array([1 / np.sqrt(dims[g]) for g in grp])          # mỗi nhóm đóng góp ngang nhau
fill = pd.read_csv(OUT_DIR / "feature_fill_values.csv", index_col=0).iloc[:, 0]
pd.DataFrame({"dac_trung": cols, "nhom": grp, "mean": mean.values, "std": std.values,
              "trong_so": w, "gia_tri_dien_khi_thieu": fill.reindex(cols).values}
             ).to_csv(OUT_DIR / "scaler_params.csv", index=False, encoding="utf-8-sig")

# ---------- 2. Fisher
def fisher(X, y):
    mu = X.mean(0); num = np.zeros(X.shape[1]); den = np.zeros(X.shape[1])
    for c in np.unique(y):
        Xc = X[y == c]; num += len(Xc) * (Xc.mean(0) - mu) ** 2; den += len(Xc) * Xc.var(0)
    return num / (den + 1e-12)
fs = pd.DataFrame({"dac_trung": cols, "nhom": grp, "fisher_nhac_cu": fisher(Z, y_inst),
                   "fisher_go_dong": fisher(Z, y_fam), "fisher_not": fisher(Z, y_midi.astype(str))}
                  ).sort_values("fisher_nhac_cu", ascending=False)
fs.round(4).to_csv(OUT_DIR / "fisher_score.csv", index=False, encoding="utf-8-sig")
top = fs.head(20)[::-1]
plt.figure(figsize=(8, 6)); plt.barh(top.dac_trung, top.fisher_nhac_cu, color="#4C78A8")
plt.xlabel("Điểm Fisher theo nhạc cụ (càng cao càng tách tốt)"); plt.title("20 đặc trưng giàu thông tin nhất về nhạc cụ")
plt.tight_layout(); plt.savefig(d / "01_fisher_top20.png", dpi=150); plt.close()
gsum = fs.groupby("nhom")[["fisher_nhac_cu", "fisher_not"]].mean().reindex(list("TSHMC"))
print("=== 2. Fisher trung bình theo nhóm (nhạc cụ vs nốt) ===\n", gsum.round(3).to_string(), "\n")

# ---------- 3. Precision@5
same_note_same_inst = (y_inst[:, None] == y_inst[None, :]) & (y_midi[:, None] == y_midi[None, :])
def p_at_5(X, exclude_same_note=False):
    sim = cosine_similarity(X); np.fill_diagonal(sim, -np.inf)
    if exclude_same_note: sim[same_note_same_inst] = -np.inf
    nn = np.argsort(-sim, axis=1)[:, :5]
    return dict(P5_nhac_cu=(y_inst[nn] == y_inst[:, None]).mean(),
                P5_go_dong=(y_fam[nn] == y_fam[:, None]).mean(),
                P5_cung_not=(y_midi[nn] == y_midi[:, None]).mean())
TIMBRE = np.isin(grp, list("TSM")) | np.isin(cols, ["H_brightness_log2", "H_odd_even_ratio"])
PITCH = np.isin(cols, ["H_f0_midi"]) | (grp == "C")
CONFIGS = [(f"Nhóm {g}", grp == g, False) for g in "TSHMC"] + [
    ("Âm sắc (T+S+H'+M), không trọng số", TIMBRE, False),
    ("Âm sắc (T+S+H'+M), có trọng số", TIMBRE, True),
    ("Cao độ (f0 + chroma)", PITCH, True),
    ("Tất cả 75 chiều, không trọng số", np.ones(len(cols), bool), False),
    ("Tất cả 75 chiều, có trọng số", np.ones(len(cols), bool), True)]
res = []
for name, m, weighted in CONFIGS:
    X = Z[:, m] * (w[m] if weighted else 1)
    a, b = p_at_5(X), p_at_5(X, exclude_same_note=True)
    res.append(dict(cau_hinh=name, so_chieu=int(m.sum()), P5_nhac_cu=a["P5_nhac_cu"],
                    P5_nhac_cu_loai_cung_not=b["P5_nhac_cu"], P5_go_dong=a["P5_go_dong"], P5_cung_not=a["P5_cung_not"]))
res = pd.DataFrame(res).round(3)
res.to_csv(OUT_DIR / "precision_at_5.csv", index=False, encoding="utf-8-sig")
n = len(feat)
base_inst = sum((y_inst == c).sum() * ((y_inst == c).sum() - 1) for c in np.unique(y_inst)) / (n * (n - 1))
print("=== 3. Precision@5 ===")
print(res.to_string(index=False))
print(f"Mức ngẫu nhiên: đúng nhạc cụ ≈ {base_inst:.3f}\n")
plt.figure(figsize=(11, 4.5)); x = np.arange(len(res))
plt.bar(x - .2, res.P5_nhac_cu, .4, label="đúng nhạc cụ")
plt.bar(x + .2, res.P5_nhac_cu_loai_cung_not, .4, label="đúng nhạc cụ (đã loại file cùng nhạc cụ + cùng nốt)")
plt.axhline(base_inst, ls="--", c="gray", lw=1, label="mức ngẫu nhiên")
plt.xticks(x, res.cau_hinh, rotation=30, ha="right", fontsize=8); plt.ylim(0, 1); plt.ylabel("Precision@5")
plt.title("Tỉ lệ 5 kết quả gần nhất có cùng nhạc cụ với file truy vấn"); plt.legend(fontsize=8)
plt.tight_layout(); plt.savefig(d / "02_precision_at_5.png", dpi=150); plt.close()

# ---------- 4. Tương quan, boxplot, PCA
sub = [c for c in cols if not (c.startswith("M_") and c.endswith("_std")) and not c.startswith("C_")]
corr = feat[sub].corr()
plt.figure(figsize=(12, 10)); plt.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1); plt.colorbar(shrink=.7)
plt.xticks(range(len(sub)), sub, rotation=90, fontsize=6); plt.yticks(range(len(sub)), sub, fontsize=6)
plt.title("Ma trận tương quan giữa các đặc trưng"); plt.tight_layout(); plt.savefig(d / "03_tuong_quan.png", dpi=150); plt.close()
pairs = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack()
pairs = pairs[pairs.abs() > 0.9].sort_values(key=abs, ascending=False)
pairs.round(3).to_csv(OUT_DIR / "cap_tuong_quan_cao.csv", header=["r"], encoding="utf-8-sig")

order = list(INSTRUMENTS)
for c in ["S_centroid_mean", "H_brightness_log2", "T_attack_time", "S_flatness_mean", "H_odd_even_ratio", "M_mfcc2_mean"]:
    plt.figure(figsize=(9, 3.8))
    plt.boxplot([feat[feat.instrument == i][c] for i in order])
    plt.xticks(range(1, len(order) + 1), order, rotation=35, ha="right"); plt.title(f"{c} theo nhạc cụ")
    plt.tight_layout(); plt.savefig(d / f"box_{c}.png", dpi=150); plt.close()
# tỉ lệ lẻ/chẵn phụ thuộc quãng: vẽ theo cao độ cho clarinet so với các nhạc cụ khác
plt.figure(figsize=(8, 4))
for inst, st in [("clarinet", "o"), ("flute", "^"), ("oboe", "s"), ("saxophone", "x")]:
    m = feat.instrument == inst
    plt.scatter(feat.midi[m], feat.H_odd_even_ratio[m], s=14, marker=st, label=inst)
plt.axhline(0, c="gray", lw=.8); plt.xlabel("Nốt (số MIDI)"); plt.ylabel("log10(lẻ/chẵn)")
plt.title("Tỉ lệ hoạ âm lẻ/chẵn theo cao độ"); plt.legend(); plt.tight_layout()
plt.savefig(d / "05_le_chan_theo_cao_do.png", dpi=150); plt.close()

Zt = Z[:, TIMBRE] * w[TIMBRE]
P = PCA(2, random_state=SEED).fit_transform(Zt)
plt.figure(figsize=(8, 6)); cmap = plt.get_cmap("tab10")
for k, i in enumerate(order):
    m = y_inst == i
    plt.scatter(P[m, 0], P[m, 1], s=14, color=cmap(k), label=i, marker="o" if INSTRUMENTS[i] == "woodwind" else "^")
plt.legend(fontsize=8, ncol=2); plt.title("500 file trong không gian âm sắc (PCA 2D, có trọng số nhóm)")
plt.tight_layout(); plt.savefig(d / "04_pca.png", dpi=150); plt.close()
print("Top 10 đặc trưng theo Fisher (nhạc cụ):\n", fs.head(10).round(3).to_string(index=False))
print(f"\nĐã lưu: scaler_params.csv (dùng cho Phase 3–4), f0_check.csv, hình ở {d}")
