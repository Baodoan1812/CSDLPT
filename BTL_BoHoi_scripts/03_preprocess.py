"""BƯỚC 3+4 — Tiền xử lý 500 file (MP3 -> WAV 44.1 kHz mono 16-bit, cắt lặng,
chuẩn hoá đỉnh -1 dBFS), sắp vào thư mục dataset/<family>/<instrument>/,
sinh dataset/metadata.csv và dataset/README.md"""
import pandas as pd, numpy as np, librosa, soundfile as sf
from config import *

sel = pd.read_csv(OUT_DIR / "selected.csv")
peak = 10 ** (PEAK_DBFS / 20)
rows = []
for i, r in sel.iterrows():
    y, _ = librosa.load(r.raw_path, sr=TARGET_SR, mono=True)
    y, _ = librosa.effects.trim(y, top_db=TRIM_TOP_DB)
    y = y / np.max(np.abs(y)) * peak
    rel = Path(r.family) / r.instrument / (Path(r.raw_path).stem + ".wav")
    (DATASET_DIR / rel).parent.mkdir(parents=True, exist_ok=True)
    sf.write(DATASET_DIR / rel, y, TARGET_SR, subtype="PCM_16")
    rows.append(dict(id=i + 1, file_path=rel.as_posix(), original_file=Path(r.raw_path).name,
        instrument=r.instrument, family=r.family, pitch=r.pitch, midi=int(r.midi), pitch_hz=r.pitch_hz,
        dynamics=r.dynamics, dynamics_group=r.dynamics_group,
        articulation=r.articulation, articulation_group=r.articulation_group,
        special_technique=bool(r.special_technique), register=r.register,
        duration_code=r.duration_code, duration_s=round(len(y) / TARGET_SR, 3),
        sample_rate=TARGET_SR, channels=1, bit_depth=16, format="WAV",
        source=SOURCE, license=LICENSE))
    if (i + 1) % 100 == 0: print(f"  {i + 1}/{len(sel)}")

meta = pd.DataFrame(rows)
meta.to_csv(DATASET_DIR / "metadata.csv", index=False, encoding="utf-8-sig")

readme = f"""# Bộ dữ liệu tiếng nhạc cụ bộ hơi
- Số file: {len(meta)} — {meta.instrument.nunique()} nhạc cụ ({', '.join(INSTRUMENTS)})
- Nguồn: {SOURCE}. Giấy phép: {LICENSE}
- Định dạng: WAV PCM 16-bit, {TARGET_SR} Hz, mono
- Tiền xử lý: cắt khoảng lặng (ngưỡng {TRIM_TOP_DB} dB dưới đỉnh), chuẩn hoá đỉnh {PEAK_DBFS} dBFS
- Mỗi file chứa đúng 1 nhạc cụ, 1 nốt (đã loại câu nhạc, trill, tremolo, glissando, slur, cường độ thay đổi)
- Chọn theo ma trận cường độ (nhỏ/vừa/to) × quãng (thấp/trung/cao) của từng nhạc cụ
- Cột special_technique = True: file kỹ thuật đặc biệt (vibrato, mute…), chỉ có khi bật tuỳ chọn
- Không dùng file english-horn_* vì trùng từng byte với cor-anglais_*
- Cấu trúc: <family>/<instrument>/<tên gốc>.wav ; thông tin chi tiết trong metadata.csv
- Tên file gốc: <nhạc cụ>_<nốt>_<mã độ dài>_<cường độ>_<kỹ thuật>
"""
(DATASET_DIR / "README.md").write_text(readme, encoding="utf-8")
print(f"Xong: {len(meta)} file -> {DATASET_DIR}/")
print(f"Độ dài (s): min={meta.duration_s.min()}, TB={meta.duration_s.mean():.2f}, max={meta.duration_s.max()}")
