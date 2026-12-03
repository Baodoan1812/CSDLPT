"""BƯỚC 1 — Quét toàn bộ file Philharmonia, đọc thông tin từ tên file,
đo độ dài thực (đã bỏ khoảng lặng). Kết quả:
  output/catalog.csv          thông tin từng file gốc
  output/catalog_summary.csv  thống kê theo nhạc cụ (dùng để chốt quy tắc chọn)
  output/do_dai_theo_ma.csv   độ dài đo thật theo mã độ dài trong tên file
  output/kiem_tra_trung_lap.csv  kết quả so sánh file trùng tên khác (english-horn…)"""
import hashlib
import pandas as pd, librosa, numpy as np
from config import *
from common import parse_name

OUT_DIR.mkdir(parents=True, exist_ok=True)
files = sorted([p for p in RAW_DIR.rglob("*") if p.suffix.lower() in (".mp3", ".wav")])
print(f"Tìm thấy {len(files)} file âm thanh trong {RAW_DIR}")

def role_of(inst):
    if inst in INSTRUMENTS: return "database"
    if inst in UNSEEN: return "unseen_query"
    if inst in DUPLICATE_NAMES: return "trung_lap"
    return "khong_dung"

rows = []
for i, p in enumerate(files, 1):
    info = parse_name(p.stem)
    if info is None:
        rows.append(dict(raw_path=str(p), status="ten_file_la")); continue
    info["raw_path"] = str(p)
    info["role"] = role_of(info["instrument"])
    info["family"] = INSTRUMENTS.get(info["instrument"]) or UNSEEN.get(info["instrument"], "")
    if info["role"] in ("khong_dung", "trung_lap"):     # không giải mã, chỉ ghi nhận
        info["status"] = "bo_qua"; rows.append(info); continue
    try:
        y, sr = librosa.load(p, sr=None, mono=True)
        yt, _ = librosa.effects.trim(y, top_db=TRIM_TOP_DB)
        info["raw_sec"] = round(len(y) / sr, 3)
        info["active_sec"] = round(len(yt) / sr, 3)
        info["status"] = "ok" if len(yt) > 0 and np.max(np.abs(yt)) > 1e-4 else "im_lang"
    except Exception as e:
        info["status"] = f"loi_doc: {e.__class__.__name__}"
    rows.append(info)
    if i % 500 == 0:
        print(f"  đã xử lý {i}/{len(files)}")

df = pd.DataFrame(rows)
df.to_csv(OUT_DIR / "catalog.csv", index=False, encoding="utf-8-sig")
ok = df[df.status == "ok"].copy()
ok["duration_code"] = ok.duration_code.astype(str)
ok["is_normal"] = ok.articulation.isin(NORMAL_ARTIC)
ok["one_note"] = (~ok.duration_code.isin(EXCLUDE_DURATION_CODES)
                  & ~ok.articulation.apply(lambda a: any(k in a for k in BANNED_ARTIC_KEYWORDS))
                  & ok.dynamics.isin(DYN_GROUP))

# 1. Thống kê theo nhạc cụ
def cnt(m): return int(m.sum())
summ = []
for (role, inst), g in ok.groupby(["role", "instrument"]):
    n1 = g[g.one_note & g.is_normal]
    summ.append(dict(role=role, instrument=inst, tong_file=len(g),
        phrase=cnt(g.duration_code.isin(EXCLUDE_DURATION_CODES)),
        nhieu_cao_do=cnt(g.articulation.apply(lambda a: any(k in a for k in BANNED_ARTIC_KEYWORDS))),
        cuong_do_thay_doi=cnt(~g.dynamics.isin(DYN_GROUP)),
        not_don_binh_thuong=len(n1),
        bt_tu_0_5s=cnt(n1.active_sec >= 0.5), bt_tu_0_8s=cnt(n1.active_sec >= 0.8), bt_tu_1_0s=cnt(n1.active_sec >= 1.0),
        dac_biet_tu_0_8s=cnt(g.one_note & ~g.is_normal & (g.active_sec >= 0.8)),
        not_thap=librosa.midi_to_note(int(g.midi.min()), unicode=False),
        not_cao=librosa.midi_to_note(int(g.midi.max()), unicode=False)))
summary = pd.DataFrame(summ)
summary.to_csv(OUT_DIR / "catalog_summary.csv", index=False, encoding="utf-8-sig")
print("\n=== THỐNG KÊ THEO NHẠC CỤ (bt = nốt đơn chơi bình thường) ===")
print(summary.to_string(index=False))

# 2. Mã độ dài trong tên file so với độ dài đo thật
dur = (ok[ok.role == "database"].groupby(["instrument", "duration_code"]).active_sec
       .agg(so_file="count", min="min", trung_vi="median", max="max").round(2).reset_index())
dur.to_csv(OUT_DIR / "do_dai_theo_ma.csv", index=False, encoding="utf-8-sig")
print("\n=== Độ dài đo thật theo mã độ dài (xem để chốt MIN_ACTIVE_SEC) ===")
print(dur.pivot(index="instrument", columns="duration_code", values="trung_vi").to_string())

# 3. Kiểm tra file trùng (english-horn_* so với cor-anglais_*)
def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()
by_name = {Path(p).name: p for p in df.raw_path}
chk = []
for alias, real in DUPLICATE_NAMES.items():
    alias_files = [p for p in df.raw_path if Path(p).name.startswith(alias + "_")]
    for p in alias_files[:40]:
        twin = by_name.get(Path(p).name.replace(alias + "_", real + "_", 1))
        chk.append(dict(file=Path(p).name, file_doi_chieu=Path(twin).name if twin else "",
                        giong_tung_byte=(md5(p) == md5(twin)) if twin else None))
    if alias_files:
        c = pd.DataFrame([x for x in chk if x["file"].startswith(alias)])
        print(f"\n{alias}: {len(alias_files)} file (bỏ qua). So sánh {len(c)} cặp với {real}: "
              f"{int(c.giong_tung_byte.fillna(False).sum())} cặp giống hệt từng byte.")
pd.DataFrame(chk).to_csv(OUT_DIR / "kiem_tra_trung_lap.csv", index=False, encoding="utf-8-sig")

print("\nTrạng thái file:\n", df.status.value_counts().to_string())
print("\nCác kỹ thuật chơi xuất hiện:", sorted(ok.articulation.unique()))
print("Các cường độ xuất hiện:", sorted(ok.dynamics.unique()))
print("Các mã độ dài xuất hiện:", sorted(ok.duration_code.unique()))
