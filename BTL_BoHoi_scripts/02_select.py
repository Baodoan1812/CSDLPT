"""BƯỚC 2 — Chọn 50 file/nhạc cụ theo ma trận CƯỜNG ĐỘ (nhỏ/vừa/to) × QUÃNG (thấp/trung/cao).
Quy tắc:
  - mỗi file 1 nốt: bỏ phrase, trill, tremolo, glissando, slur, cường độ thay đổi (cresc…)
  - chỉ nốt chơi bình thường (tuỳ chọn: thêm tối đa SPECIAL_MAX file kỹ thuật đặc biệt, có gắn cờ)
  - âm thanh thực >= MIN_ACTIVE_SEC
  - bỏ trùng: cùng nốt + cường độ + kỹ thuật -> giữ bản dài nhất
  - trong mỗi ô: trải đều cao độ
Kết quả: output/selected.csv, output/selection_report.csv, output/unseen_query_candidates.csv"""
import pandas as pd, numpy as np
from config import *

cat = pd.read_csv(OUT_DIR / "catalog.csv")
cat = cat[(cat.status == "ok") & cat.midi.notna()].copy()
cat["duration_code"] = cat.duration_code.astype(str)
cat["articulation"] = cat.articulation.fillna("").astype(str)   # vài tên file thiếu phần kỹ thuật (vd. bass-clarinet_Cs2_phrase_mezzo-forte_.mp3)
cat["dynamics_group"] = cat.dynamics.map(DYN_GROUP)
is_normal = cat.articulation.isin(NORMAL_ARTIC)
is_special = ~is_normal & cat.articulation.apply(lambda a: any(k in a for k in SPECIAL_KEYWORDS))
excl = {
    "file trong EXCLUDE_FILES": cat.raw_path.map(lambda p: Path(p).name).isin(EXCLUDE_FILES),
    "câu nhạc (phrase)": cat.duration_code.isin(EXCLUDE_DURATION_CODES),
    "nhiều cao độ (trill/tremolo/gliss/slur)": cat.articulation.apply(lambda a: any(k in a for k in BANNED_ARTIC_KEYWORDS)),
    "cường độ thay đổi trong nốt (cresc…)": cat.dynamics_group.isna(),
    "kỹ thuật không dùng": ~is_normal & ~(is_special & USE_SPECIAL),
}
print("Số file bị loại theo từng lý do (một file có thể thuộc nhiều lý do):")
for k, m in excl.items():
    print(f"  - {k}: {int(m.sum())}")
cat = cat[~np.logical_or.reduce(list(excl.values()))].copy()
cat["articulation_group"] = np.where(cat.articulation.isin(NORMAL_ARTIC), "normal", "special")
cat["special_technique"] = cat.articulation_group == "special"
print(f"Còn lại {len(cat)} file hợp lệ.\n")

def spread_pick(df, k):
    """Chọn k file trải đều theo cao độ (sắp theo nốt rồi lấy cách đều)."""
    if k <= 0 or df.empty: return df.iloc[:0]
    df = df.sort_values(["midi", "active_sec"], ascending=[True, False])
    if len(df) <= k: return df
    idx = np.floor(np.linspace(0, len(df) - 1, k) + 0.5).astype(int)
    return df.iloc[idx]

selected, report = [], []
for inst in INSTRUMENTS:
    c = cat[cat.instrument == inst].copy()
    min_sec = MIN_ACTIVE_SEC
    if ((c.active_sec >= min_sec) & ~c.special_technique).sum() < FILES_PER_INSTRUMENT:
        print(f"[!] {inst}: không đủ {FILES_PER_INSTRUMENT} nốt bình thường >= {MIN_ACTIVE_SEC}s -> hạ ngưỡng {FALLBACK_MIN_SEC}s")
        min_sec = FALLBACK_MIN_SEC
    pool_all = c[(c.active_sec >= min_sec) & (c.active_sec <= MAX_ACTIVE_SEC)].copy()
    # quãng: chia dải cao độ có sẵn của nhạc cụ thành 3 phần bằng nhau
    lo, hi = pool_all.midi.min(), pool_all.midi.max()
    edges = [lo - 0.5, lo + (hi - lo) / 3, lo + 2 * (hi - lo) / 3, hi + 0.5]
    pool_all["register"] = pd.cut(pool_all.midi, edges, labels=["low", "mid", "high"]).astype(str)
    pool = (pool_all.sort_values("active_sec", ascending=False)
                    .drop_duplicates(["midi", "dynamics", "articulation"]))
    normal = pool[~pool.special_technique]
    chosen = pool.iloc[:0]
    if USE_SPECIAL:                                   # vài file đặc biệt, trải đều cao độ
        chosen = spread_pick(pool[pool.special_technique], SPECIAL_MAX)
    n_special = len(chosen)
    # trừ phần đặc biệt khỏi các ô (bớt ô lớn nhất trước) để tổng vẫn là 50
    quota = dict(QUOTA)
    for _ in range(n_special):
        k = max(quota, key=quota.get); quota[k] -= 1
    for (dg, reg), q in quota.items():
        cell = normal[(normal.dynamics_group == dg) & (normal.register == reg)]
        chosen = pd.concat([chosen, spread_pick(cell, q)])
    # bù: cùng quãng khác cường độ -> mọi nốt bình thường -> bản trùng nốt khác độ dài
    deficits = {}
    for (dg, reg), q in quota.items():
        got = int(((chosen.dynamics_group == dg) & (chosen.register == reg) & ~chosen.special_technique).sum())
        if got < q: deficits[reg] = deficits.get(reg, 0) + q - got
    for reg, d in deficits.items():
        cand = normal[normal.register == reg].drop(chosen.index, errors="ignore")
        chosen = pd.concat([chosen, spread_pick(cand, d)])
    for source in (normal, pool_all[~pool_all.special_technique]):
        missing = FILES_PER_INSTRUMENT - len(chosen)
        if missing <= 0: break
        chosen = pd.concat([chosen, spread_pick(source.drop(chosen.index, errors="ignore"), missing)])
    if len(chosen) < FILES_PER_INSTRUMENT:
        print(f"[!] {inst}: chỉ chọn được {len(chosen)} file — cần quyết định bổ sung (ghi Nhật ký)")
    selected.append(chosen)
    row = dict(instrument=inst, family=INSTRUMENTS[inst], so_file=len(chosen), nguong_do_dai_s=min_sec)
    for dg in ("soft", "medium", "loud"):
        for reg in ("low", "mid", "high"):
            row[f"{dg}_{reg}"] = int(((chosen.dynamics_group == dg) & (chosen.register == reg)).sum())
    row.update(dac_biet=int(chosen.special_technique.sum()),
               not_thap=chosen.pitch.loc[chosen.midi.idxmin()], not_cao=chosen.pitch.loc[chosen.midi.idxmax()],
               so_not_khac_nhau=chosen.midi.nunique())
    report.append(row)

sel = pd.concat(selected).reset_index(drop=True)
sel.to_csv(OUT_DIR / "selected.csv", index=False, encoding="utf-8-sig")
rep = pd.DataFrame(report)
rep.to_csv(OUT_DIR / "selection_report.csv", index=False, encoding="utf-8-sig")
print(rep.to_string(index=False))
print(f"\nTỔNG: {len(sel)} file (trong đó {int(sel.special_technique.sum())} file kỹ thuật đặc biệt)")

# File để dành cho Phase 4 (nhạc cụ chưa có trong CSDL) — cùng quy tắc 1 nốt/file
uq = cat[cat.role == "unseen_query"]
uq.to_csv(OUT_DIR / "unseen_query_candidates.csv", index=False, encoding="utf-8-sig")
print(f"File nhạc cụ chưa có trong CSDL (để dành cho Phase 4): {len(uq)}")
