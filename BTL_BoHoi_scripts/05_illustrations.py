"""BƯỚC 6 — Hình minh hoạ cho phần mô tả giống/khác:
 - waveform + spectrogram 1 file đại diện / nhạc cụ
 - đường bao năng lượng (attack/sustain/decay) 10 nhạc cụ chồng lên nhau
 - so sánh từng cặp nhạc cụ cùng (hoặc gần cùng) nốt: spectrogram + phổ trung bình
 - bảng số đo mô tả cho từng nhạc cụ (để viết có số liệu)"""
import pandas as pd, numpy as np, librosa, librosa.display, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import *
from common import attack_time

meta = pd.read_csv(DATASET_DIR / "metadata.csv")
d = FIG_DIR / "mo_ta"; d.mkdir(parents=True, exist_ok=True)
SR = TARGET_SR

def load(fp):
    y, _ = librosa.load(DATASET_DIR / fp, sr=SR); return y

def representative(inst, midi=None):
    m = meta[(meta.instrument == inst)]
    pref = m[(m.articulation_group == "normal") & (m.dynamics_group == "medium")]
    m = pref if len(pref) else m
    target = midi if midi is not None else m.midi.median()
    return m.iloc[(m.midi - target).abs().argsort().iloc[0]]

# 1. Đại diện từng nhạc cụ
for inst in INSTRUMENTS:
    r = representative(inst); y = load(r.file_path)
    fig, ax = plt.subplots(2, 1, figsize=(8, 5.5))
    librosa.display.waveshow(y, sr=SR, ax=ax[0]); ax[0].set_title(f"{inst} — {r.pitch}, {r.dynamics}, {r.articulation}: dạng sóng")
    S = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=4096)), ref=np.max)
    img = librosa.display.specshow(S, sr=SR, x_axis="time", y_axis="log", ax=ax[1], n_fft=4096)
    ax[1].set_ylim(30, 16000); ax[1].set_title("Spectrogram (trục tần số log)")
    fig.colorbar(img, ax=ax[1], format="%+2.0f dB"); fig.tight_layout()
    fig.savefig(d / f"dai_dien_{inst}.png", dpi=150); plt.close(fig)

# 2. Đường bao năng lượng
plt.figure(figsize=(9, 4.5))
for inst in INSTRUMENTS:
    y = load(representative(inst).file_path)
    rms = librosa.feature.rms(y=y, hop_length=256)[0]; rms = rms / rms.max()
    t = librosa.frames_to_time(np.arange(len(rms)), sr=SR, hop_length=256)
    plt.plot(t[t < 1.0], rms[t < 1.0], label=inst, ls="-" if INSTRUMENTS[inst] == "woodwind" else "--")
plt.xlabel("Thời gian (s)"); plt.ylabel("Năng lượng (chuẩn hoá)")
plt.title("Pha tấn công (1 giây đầu) — nét liền: hơi gỗ, nét đứt: hơi đồng")
plt.legend(ncol=2, fontsize=8); plt.tight_layout(); plt.savefig(d / "duong_bao_nang_luong.png", dpi=150); plt.close()

# 3. So sánh cặp
PAIRS = [("flute", "trumpet"), ("flute", "clarinet"), ("oboe", "cor-anglais"),
         ("trumpet", "trombone"), ("saxophone", "clarinet"), ("bassoon", "tuba")]
def avg_spectrum(y):
    S = np.abs(librosa.stft(y, n_fft=8192)).mean(axis=1)
    return librosa.fft_frequencies(sr=SR, n_fft=8192), librosa.amplitude_to_db(S, ref=S.max())
for a, b in PAIRS:
    ma, mb = set(meta[meta.instrument == a].midi), set(meta[meta.instrument == b].midi)
    common = sorted(ma & mb)
    target = common[len(common) // 2] if common else None
    ra = representative(a, target); rb = representative(b, target if target else ra.midi)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for k, r in enumerate([ra, rb]):
        y = load(r.file_path)
        S = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=4096)), ref=np.max)
        librosa.display.specshow(S, sr=SR, x_axis="time", y_axis="log", ax=ax[k], n_fft=4096)
        ax[k].set_ylim(30, 16000); ax[k].set_title(f"{r.instrument} {r.pitch}")
        f, s = avg_spectrum(y); ax[2].plot(f, s, label=f"{r.instrument} {r.pitch}", lw=1)
    ax[2].set_xscale("log"); ax[2].set_xlim(30, 16000); ax[2].set_ylim(-90, 2)
    ax[2].set_xlabel("Hz"); ax[2].set_ylabel("dB"); ax[2].set_title("Phổ trung bình (các đỉnh = hoạ âm)"); ax[2].legend()
    fig.tight_layout(); fig.savefig(d / f"cap_{a}_vs_{b}.png", dpi=150); plt.close(fig)

# 4. Bảng số đo mô tả (trung vị trên 50 file mỗi nhạc cụ)
rows = []
for _, r in meta.iterrows():
    y = load(r.file_path)
    rows.append(dict(instrument=r.instrument,
        do_sang_Hz=float(librosa.feature.spectral_centroid(y=y, sr=SR).mean()),
        do_sang_chia_f0=float(librosa.feature.spectral_centroid(y=y, sr=SR).mean() / r.pitch_hz),
        thoi_gian_tan_cong_ms=attack_time(y, SR, ATTACK_HOP, ATTACK_WINDOW_SEC) * 1000,
        do_phang_pho=float(librosa.feature.spectral_flatness(y=y).mean())))
desc = pd.DataFrame(rows).groupby("instrument").median().reindex(list(INSTRUMENTS)).round(3)
desc.to_csv(OUT_DIR / "bang_so_do_mo_ta.csv", encoding="utf-8-sig")
print(desc.to_string()); print(f"\nHình đã lưu ở {d}")
