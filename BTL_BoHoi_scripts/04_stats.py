"""BƯỚC 4 — Thống kê bộ dữ liệu: bảng + biểu đồ -> output/figures/stats/"""
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, librosa
from config import *

meta = pd.read_csv(DATASET_DIR / "metadata.csv")
d = FIG_DIR / "stats"; d.mkdir(parents=True, exist_ok=True)
order = list(INSTRUMENTS)
col = {"woodwind": "#4C78A8", "brass": "#E45756"}

# 1. Số file / nhạc cụ
cnt = meta.instrument.value_counts().reindex(order)
plt.figure(figsize=(9, 4))
plt.bar(order, cnt.values, color=[col[INSTRUMENTS[i]] for i in order])
plt.xticks(rotation=35, ha="right"); plt.ylabel("Số file"); plt.title("Số file theo nhạc cụ (xanh: hơi gỗ, đỏ: hơi đồng)")
plt.tight_layout(); plt.savefig(d / "01_so_file_nhac_cu.png", dpi=150); plt.close()

# 2. Phân bố độ dài
plt.figure(figsize=(7, 4)); plt.hist(meta.duration_s, bins=30, color="#4C78A8")
plt.xlabel("Độ dài sau tiền xử lý (giây)"); plt.ylabel("Số file"); plt.title("Phân bố độ dài file")
plt.tight_layout(); plt.savefig(d / "02_do_dai.png", dpi=150); plt.close()

# 3. Dải cao độ
plt.figure(figsize=(9, 4.5))
for k, inst in enumerate(order):
    m = meta[meta.instrument == inst].midi
    plt.plot([m.min(), m.max()], [k, k], lw=6, alpha=.35, color=col[INSTRUMENTS[inst]])
    plt.scatter(m, [k] * len(m), s=12, color=col[INSTRUMENTS[inst]])
plt.yticks(range(len(order)), order)
ticks = list(range(24, 109, 12)); plt.xticks(ticks, [librosa.midi_to_note(t, unicode=False) for t in ticks])
plt.xlabel("Cao độ"); plt.title("Dải cao độ của các file đã chọn"); plt.grid(axis="x", alpha=.3)
plt.tight_layout(); plt.savefig(d / "03_dai_cao_do.png", dpi=150); plt.close()

# 4. Nhóm cường độ (cột chồng, nhỏ -> vừa -> to)
dyn_order = ["soft", "medium", "loud"]; dyn_vi = {"soft": "nhỏ", "medium": "vừa", "loud": "to"}
tab = pd.crosstab(meta.instrument, meta.dynamics_group).reindex(index=order, columns=dyn_order, fill_value=0)
tab.rename(columns=dyn_vi).plot(kind="bar", stacked=True, figsize=(10, 4.5), color=["#9ecae1", "#4292c6", "#08519c"])
plt.title("Nhóm cường độ theo nhạc cụ"); plt.ylabel("Số file"); plt.xticks(rotation=35, ha="right")
plt.legend(title="Cường độ", bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
plt.tight_layout(); plt.savefig(d / "04_cuong_do.png", dpi=150); plt.close()
tab.to_csv(OUT_DIR / "bang_dynamics_group.csv", encoding="utf-8-sig")

# 5. Ma trận cường độ × quãng (9 ô) của từng nhạc cụ, so với hạn mức QUOTA
reg_order = ["low", "mid", "high"]; reg_vi = {"low": "thấp", "mid": "trung", "high": "cao"}
cells = [(dg, rg) for dg in dyn_order for rg in reg_order]
mat = pd.DataFrame([[int(((meta.instrument == i) & (meta.dynamics_group == dg) & (meta.register == rg)).sum())
                     for dg, rg in cells] for i in order],
                   index=order, columns=[f"{dg}_{rg}" for dg, rg in cells])
quota_row = pd.DataFrame([[QUOTA[c] for c in cells]], index=["HẠN MỨC"], columns=mat.columns)
pd.concat([quota_row, mat]).to_csv(OUT_DIR / "bang_cuong_do_x_quang.csv", encoding="utf-8-sig")
fig, ax = plt.subplots(figsize=(10, 5.2))
ax.imshow(mat.values, cmap="Blues", vmin=0, vmax=max(10, mat.values.max()), aspect="auto")
for r in range(mat.shape[0]):
    for c in range(mat.shape[1]):
        v, q = mat.iat[r, c], QUOTA[cells[c]]
        ax.text(c, r, str(v), ha="center", va="center", fontsize=9,
                color="white" if v > 7 else "black", fontweight="bold" if v != q else "normal")
ax.set_xticks(range(len(cells)))
ax.set_xticklabels([f"{dyn_vi[dg]}\n{reg_vi[rg]}\n(hạn mức {QUOTA[(dg, rg)]})" for dg, rg in cells], fontsize=8)
ax.set_yticks(range(len(order))); ax.set_yticklabels(order)
for x in (2.5, 5.5): ax.axvline(x, color="white", lw=3)
ax.set_title("Số file theo cường độ × quãng (số in đậm: khác hạn mức, do nhạc cụ thiếu nốt ở ô đó)")
plt.tight_layout(); plt.savefig(d / "05_cuong_do_x_quang.png", dpi=150); plt.close()

summary = meta.groupby(["family", "instrument"]).agg(
    so_file=("id", "count"), so_not=("midi", "nunique"),
    not_thap=("midi", "min"), not_cao=("midi", "max"),
    do_dai_tb=("duration_s", "mean"), do_dai_min=("duration_s", "min"), do_dai_max=("duration_s", "max")).round(2)
summary["not_thap"] = summary.not_thap.apply(lambda m: librosa.midi_to_note(int(m), unicode=False))
summary["not_cao"] = summary.not_cao.apply(lambda m: librosa.midi_to_note(int(m), unicode=False))
summary.to_csv(OUT_DIR / "bang_thong_ke_dataset.csv", encoding="utf-8-sig")
print(summary.to_string()); print(f"\nBiểu đồ đã lưu ở {d}")
