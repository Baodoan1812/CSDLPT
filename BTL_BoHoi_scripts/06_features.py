"""PHASE 2 — Trích bộ đặc trưng cho 500 file -> output/features.csv
Mỗi file -> 1 vector 75 chiều, gồm 5 nhóm:
  T  (thời gian, 5) : zcr_mean, zcr_std, attack_time, temporal_centroid, rms_cv
  S  (phổ, 15)      : centroid/bandwidth/rolloff/flatness (mean+std) + contrast 7 dải
  H  (hoạ âm, 3)    : f0_midi (cao độ theo thang log), brightness_log2, odd_even_ratio
  M  (MFCC, 40)     : mfcc1..20 mean + std
  C  (chroma, 12)   : năng lượng 12 nốt
Thông số khung: tần số lấy mẫu 44,1 kHz (bằng dữ liệu lưu trữ), cửa sổ 2048 mẫu ≈ 46 ms,
bước nhảy 512 mẫu ≈ 11,6 ms. Riêng thời gian tấn công dùng bước nhảy 64 mẫu ≈ 1,5 ms.
Hàm extract() KHÔNG dùng nhãn, nên dùng lại nguyên vẹn cho file truy vấn ở Phase 3/4."""
import pandas as pd, numpy as np, librosa, warnings
from config import *
from common import attack_time
warnings.filterwarnings("ignore")
SR = FEAT_SR
CHROMA_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

def extract(path):
    y, _ = librosa.load(path, sr=SR, mono=True)
    y, _ = librosa.effects.trim(y, top_db=TRIM_TOP_DB)
    f = {}
    # --- T: miền thời gian
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=N_FFT, hop_length=HOP)[0]
    rms = librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP)[0]
    f["T_zcr_mean"], f["T_zcr_std"] = zcr.mean(), zcr.std()
    f["T_attack_time"] = attack_time(y, SR, ATTACK_HOP, ATTACK_WINDOW_SEC)          # giây
    t = np.arange(len(rms)) * HOP / SR
    f["T_temporal_centroid"] = float((t * rms).sum() / (rms.sum() + 1e-12) / (t[-1] + 1e-12))  # 0..1
    sus = rms[rms > 0.3 * rms.max()]
    f["T_rms_cv"] = sus.std() / (sus.mean() + 1e-12)                              # độ dao động biên độ khi ngân
    # --- S: miền tần số
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP))
    for name, v in [("centroid", librosa.feature.spectral_centroid(S=S, sr=SR)[0]),
                    ("bandwidth", librosa.feature.spectral_bandwidth(S=S, sr=SR)[0]),
                    ("rolloff", librosa.feature.spectral_rolloff(S=S, sr=SR, roll_percent=0.85)[0]),
                    ("flatness", librosa.feature.spectral_flatness(S=S)[0])]:
        f[f"S_{name}_mean"], f[f"S_{name}_std"] = v.mean(), v.std()
    con = librosa.feature.spectral_contrast(S=S, sr=SR, fmin=100.0, n_bands=6)
    for k in range(con.shape[0]):
        f[f"S_contrast_{k + 1}"] = con[k].mean()
    # --- H: hoạ âm. f0 ước lượng bằng pYIN (không dùng nhãn)
    # Khoảng tìm 25–4200 Hz: phủ nốt thấp nhất của tuba (A#0 ≈ 29 Hz) đến nốt cao nhất của flute (≈ E7, 2637 Hz)
    f0, vflag, _ = librosa.pyin(y, fmin=25.0, fmax=4200.0, sr=SR, frame_length=4096, hop_length=HOP)
    f0v = f0[vflag & ~np.isnan(f0)]
    f0m = float(np.median(f0v)) if len(f0v) else np.nan
    f["H_f0_midi"] = float(librosa.hz_to_midi(f0m)) if f0m == f0m else np.nan      # thang log (nửa cung)
    # độ sáng tương đối: trọng tâm phổ nằm cao hơn f0 bao nhiêu quãng tám
    f["H_brightness_log2"] = float(np.log2(f["S_centroid_mean"] / f0m)) if f0m == f0m else np.nan
    if f0m == f0m:
        nfft = 32768
        big = np.abs(librosa.stft(y, n_fft=nfft, hop_length=HOP)).mean(axis=1)
        freqs = librosa.fft_frequencies(sr=SR, n_fft=nfft)
        amp = []
        for h in range(1, 11):
            if h * f0m >= SR / 2: break
            band = (freqs > h * f0m * 0.97) & (freqs < h * f0m * 1.03)
            amp.append(big[band].max() if band.any() else 0.0)
        amp = np.array(amp)
        odd, even = amp[2::2].sum(), amp[1::2].sum()          # bậc 3,5,7,9 so với 2,4,6,8,10
        f["H_odd_even_ratio"] = float(np.log10((odd + 1e-9) / (even + 1e-9)))
    else:
        f["H_odd_even_ratio"] = np.nan
    # --- M: MFCC
    mf = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=20, n_fft=N_FFT, hop_length=HOP)
    for k in range(20):
        f[f"M_mfcc{k + 1}_mean"] = mf[k].mean()
    for k in range(20):
        f[f"M_mfcc{k + 1}_std"] = mf[k].std()
    # --- C: chroma
    ch = librosa.feature.chroma_stft(S=S ** 2, sr=SR, n_fft=N_FFT)
    for k, n in enumerate(CHROMA_NAMES):
        f[f"C_chroma_{n}"] = ch[k].mean()
    return {k: float(v) for k, v in f.items()}

if __name__ == "__main__":
    meta = pd.read_csv(DATASET_DIR / "metadata.csv")
    rows = []
    for i, r in meta.iterrows():
        rows.append({"id": r.id, "file_path": r.file_path, "instrument": r.instrument,
                     "family": r.family, **extract(DATASET_DIR / r.file_path)})
        if (i + 1) % 50 == 0: print(f"  {i + 1}/{len(meta)}")
    feat = pd.DataFrame(rows)
    num = [c for c in feat.columns if c[:2] in ("T_", "S_", "H_", "M_", "C_")]
    feat.insert(4, "f0_missing", feat["H_f0_midi"].isna())     # ghi lại trước khi điền, để báo cáo
    nan = feat[num].isna().sum(); nan = nan[nan > 0]
    # Giá trị thiếu -> trung vị của TOÀN BỘ dữ liệu (không dùng nhãn nhạc cụ, để
    # file truy vấn ở Phase 4 cũng được xử lý y hệt). Lưu lại để dùng khi truy vấn.
    fill = feat[num].median()
    fill.rename("gia_tri_dien").to_csv(OUT_DIR / "feature_fill_values.csv", encoding="utf-8-sig")
    if len(nan):
        print("[!] Đặc trưng bị thiếu (đã điền bằng trung vị toàn bộ):\n", nan.to_string())
    feat[num] = feat[num].fillna(fill)
    feat.to_csv(OUT_DIR / "features.csv", index=False, encoding="utf-8-sig")
    print(f"Xong: {feat.shape[0]} file × {len(num)} đặc trưng -> {OUT_DIR / 'features.csv'}")
