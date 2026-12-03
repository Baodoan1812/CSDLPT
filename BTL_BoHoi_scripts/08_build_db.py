"""PHASE 3 — Xây CSDL SQLite quản trị đặc trưng âm thanh -> output/instruments.db
Bảng:
  audio_files    (id PK, đường dẫn, nhạc cụ, nhóm, nốt, cường độ, độ dài…)  <- dataset/metadata.csv
  features       (id PK/FK -> audio_files, f0_missing, 75 cột đặc trưng T_/S_/H_/M_/C_) <- output/features.csv
  scaler_params  (feature PK, nhóm, mean, std, trọng số, giá trị điền, thuộc bộ âm sắc) <- output/scaler_params.csv
Có thêm VIEW v_feature_summary (thống kê theo nhạc cụ) để minh hoạ truy vấn."""
import sqlite3
import numpy as np, pandas as pd
from config import *

DB_PATH = OUT_DIR / "instruments.db"
TIMBRE_EXTRA = {"H_brightness_log2", "H_odd_even_ratio"}

meta = pd.read_csv(DATASET_DIR / "metadata.csv")
feat = pd.read_csv(OUT_DIR / "features.csv")
sc = pd.read_csv(OUT_DIR / "scaler_params.csv")
sc["in_timbre"] = (sc.nhom.isin(list("TSM")) | sc.dac_trung.isin(TIMBRE_EXTRA)).astype(int)
sc = sc.rename(columns={"dac_trung": "feature", "nhom": "grp", "trong_so": "weight",
                        "gia_tri_dien_khi_thieu": "fill_value"})
fcols = [c for c in feat.columns if c[:2] in ("T_", "S_", "H_", "M_", "C_")]

feature_ddl = ", ".join('"' + c + '" REAL NOT NULL' for c in fcols)   # tên cột có thể chứa "#"
if DB_PATH.exists():
    DB_PATH.unlink()
con = sqlite3.connect(DB_PATH)
con.execute("PRAGMA foreign_keys = ON")
con.executescript(f"""
CREATE TABLE audio_files (
    id INTEGER PRIMARY KEY, file_path TEXT NOT NULL UNIQUE, original_file TEXT,
    instrument TEXT NOT NULL, family TEXT NOT NULL, pitch TEXT, midi INTEGER, pitch_hz REAL,
    dynamics TEXT, dynamics_group TEXT, articulation TEXT, register TEXT,
    duration_code TEXT, duration_s REAL, sample_rate INTEGER, channels INTEGER,
    bit_depth INTEGER, format TEXT, source TEXT, license TEXT);
CREATE TABLE features (
    id INTEGER PRIMARY KEY REFERENCES audio_files(id) ON DELETE CASCADE,
    f0_missing INTEGER NOT NULL,
    {feature_ddl});
CREATE TABLE scaler_params (
    feature TEXT PRIMARY KEY, grp TEXT NOT NULL, mean REAL, std REAL,
    weight REAL, fill_value REAL, in_timbre INTEGER);
CREATE INDEX idx_audio_instrument ON audio_files(instrument);
CREATE INDEX idx_audio_family ON audio_files(family);
CREATE VIEW v_feature_summary AS
    SELECT a.instrument, a.family, COUNT(*) AS n_files,
           ROUND(AVG(f.S_centroid_mean), 1) AS avg_centroid_hz,
           ROUND(AVG(f.T_attack_time), 3) AS avg_attack_s,
           ROUND(AVG(f.H_brightness_log2), 2) AS avg_brightness_log2
    FROM audio_files a JOIN features f ON f.id = a.id
    GROUP BY a.instrument, a.family;
""")
mcols = [r[1] for r in con.execute("PRAGMA table_info(audio_files)")]
meta[mcols].to_sql("audio_files", con, if_exists="append", index=False)
f = feat[["id", "f0_missing"] + fcols].copy()
f["f0_missing"] = f.f0_missing.astype(int)
f.to_sql("features", con, if_exists="append", index=False)
sc[["feature", "grp", "mean", "std", "weight", "fill_value", "in_timbre"]].to_sql(
    "scaler_params", con, if_exists="append", index=False)
con.commit()

print(f"Đã tạo {DB_PATH}")
for t in ("audio_files", "features", "scaler_params"):
    print(f"  {t}: {con.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0]} dòng")
print("\nVí dụ truy vấn — v_feature_summary:")
print(pd.read_sql("SELECT * FROM v_feature_summary", con).to_string(index=False))
con.close()
