"""PHASE 4c — Đánh giá hệ thống bằng file TRUY VẤN MỚI (không nằm trong CSDL).
  A. Nhạc cụ ĐÃ có: 20 file/nhạc cụ lấy từ phần bộ gốc không được chọn vào CSDL
     (loại các file cùng nhạc cụ + nốt + cường độ + kỹ thuật với file đã có, vì thực chất là bản
     trùng khác độ dài) -> 200 truy vấn.
  B. Nhạc cụ CHƯA có: bass-clarinet, contrabassoon, 30 file mỗi loại -> 60 truy vấn.
Kết quả: output/danh_gia/*.csv  (dùng cho báo cáo câu 4c)"""
import time
import numpy as np, pandas as pd
from config import *
from search_engine import SearchEngine

N_KNOWN, N_UNSEEN = 20, 30
D = OUT_DIR / "danh_gia"; D.mkdir(parents=True, exist_ok=True)
eng = SearchEngine()
cat = pd.read_csv(OUT_DIR / "catalog.csv")
sel = pd.read_csv(OUT_DIR / "selected.csv")
unseen = pd.read_csv(OUT_DIR / "unseen_query_candidates.csv")
rng = np.random.RandomState(SEED)

def valid(df):
    return df[(df.status == "ok") & df.articulation.fillna("").isin(NORMAL_ARTIC) & df.dynamics.isin(list(DYN_GROUP))
              & (df.duration_code.astype(str) != "phrase") & df.active_sec.between(MIN_ACTIVE_SEC, MAX_ACTIVE_SEC)]

key = lambda df: df.instrument + "|" + df.midi.astype(int).astype(str) + "|" + df.dynamics + "|" + df.articulation.fillna("")
known = valid(cat[cat.instrument.isin(INSTRUMENTS)])
known = known[~known.raw_path.isin(sel.raw_path) & ~key(known).isin(set(key(sel)))]
print("Truy vấn ứng viên (nhạc cụ đã có):", len(known))
qs = pd.concat([known[known.instrument == i].sample(N_KNOWN, random_state=SEED) for i in INSTRUMENTS])
qs["loai"] = "da_co"
un = valid(unseen)
qs = pd.concat([qs] + [un[un.instrument == i].sample(N_UNSEEN, random_state=SEED).assign(loai="chua_co")
                        for i in UNSEEN])
qs = qs.reset_index(drop=True)

rows, raws = [], []
for n, r in qs.iterrows():
    t0 = time.perf_counter(); y, raw = eng.features_of(r.raw_path); t1 = time.perf_counter()
    o = eng.search(raw, k=5); t2 = time.perf_counter()
    res = o["result"]
    # so sánh với bộ 75 chiều có trọng số (để minh hoạ lý do chọn bộ âm sắc)
    s75 = (eng.X / np.linalg.norm(eng.X, axis=1, keepdims=True)) @ (o["x"] / np.linalg.norm(o["x"]))
    top75 = np.argsort(-s75)[:5]
    rows.append(dict(
        loai=r.loai, instrument=r.instrument, family=r.family, file=Path(r.raw_path).name, pitch=r.pitch, midi=r.midi,
        dynamics=r.dynamics, dur_s=round(len(y) / TARGET_SR, 2),
        top5_instrument="|".join(res.instrument), top5_cosine="|".join(f"{c:.4f}" for c in res.cosine),
        top5_file="|".join(res.file_path), top5_pitch="|".join(res.pitch),
        top75_instrument="|".join(eng.meta.instrument.iloc[top75]),
        t_extract_s=round(t1 - t0, 3), t_search_ms=round((t2 - t1) * 1000, 2)))
    raws.append(raw)
    if (n + 1) % 20 == 0: print(f"  {n + 1}/{len(qs)}", flush=True)

out = pd.DataFrame(rows)
out.to_csv(D / "ket_qua_truy_van.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(raws, columns=eng.cols).assign(file=out.file).to_csv(D / "dac_trung_truy_van.csv", index=False, encoding="utf-8-sig")
print("Xong ->", D)
