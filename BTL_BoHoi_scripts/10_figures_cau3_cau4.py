"""Vẽ các hình cho báo cáo câu 3–4 -> output/figures/he_thong/
Phần không cần kết quả đánh giá: sơ đồ ER (hình 3.1), sơ đồ khối (hình 4.1).
Phần cần 09_evaluate.py: các hình còn lại (chạy sau)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from config import *

D = FIG_DIR / "he_thong"; D.mkdir(parents=True, exist_ok=True)
plt.rcParams["font.family"] = "DejaVu Sans"
BLUE, YEL, GRN, GREY = "#DCE6F5", "#FFF2CC", "#E2F0D9", "#F2F2F2"


def box(ax, x, y, w, h, text, fc=BLUE, fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec="#44546A", lw=1.1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, p, q, text=None, style="-|>", ls="-", off=(0, 0.12)):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=12, lw=1.2, color="#333", linestyle=ls))
    if text:
        ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], text, ha="center", va="bottom", fontsize=7.5, color="#444")


# ---------------------------------------------------------------- hình 4.1: sơ đồ khối
fig, ax = plt.subplots(figsize=(11, 5.6))
ax.set_xlim(0, 11); ax.set_ylim(0, 5.6); ax.axis("off")
ax.text(0.05, 5.3, "A. Giai đoạn xây dựng CSDL (chạy một lần)", fontsize=10.5, fontweight="bold")
ax.text(0.05, 2.55, "B. Giai đoạn truy vấn (mỗi lần tìm kiếm)", fontsize=10.5, fontweight="bold")
w, h = 1.55, 0.95
top = [("M1 Chọn dữ liệu\n9.749 MP3 → 500 file", BLUE), ("M2 Tiền xử lý\nWAV 44,1 kHz mono\ncắt lặng, đỉnh −1 dBFS", BLUE),
       ("M3 Trích đặc trưng\nvector 75 chiều", BLUE), ("M4 Chuẩn hoá\nmean, std,\ntrọng số nhóm", BLUE),
       ("M5 CSDL SQLite\naudio_files · features\nscaler_params", YEL)]
xs = [0.15, 2.3, 4.45, 6.6, 8.75]
for (t, c), x in zip(top, xs):
    box(ax, x, 4.0, w + 0.25, h, t, c, 8.5)
for a, b in zip(xs[:-1], xs[1:]):
    arrow(ax, (a + w + 0.25, 4.47), (b, 4.47))
bot = [("M6 File âm thanh mới\n(tải lên / chọn)", GRN), ("M7 Tiền xử lý\n(giống M2)", BLUE), ("M8 Trích đặc trưng\n(cùng hàm với M3)", BLUE),
       ("M9 Chuẩn hoá + trọng số\n(tham số lấy từ CSDL)", BLUE), ("M10 Cosine với 500 vector\nbộ âm sắc 62 chiều", BLUE),
       ("M11 Top-5 giảm dần\n+ giá trị trung gian", GRN)]
xb = [0.1, 1.95, 3.8, 5.65, 7.5, 9.35]
for (t, c), x in zip(bot, xb):
    box(ax, x, 1.2, 1.55, 1.0, t, c, 8)
for a, b in zip(xb[:-1], xb[1:]):
    arrow(ax, (a + 1.55, 1.7), (b, 1.7))
arrow(ax, (7.2, 4.0), (6.4, 2.2), "tham số\nchuẩn hoá", ls="--", off=(0.55, -0.05))
arrow(ax, (9.7, 4.0), (8.3, 2.2), "500 vector\nđặc trưng", ls="--", off=(0.75, -0.05))
ax.text(5.5, 0.55, "Đường liền: luồng dữ liệu · Đường đứt: dữ liệu đọc từ CSDL", ha="center", fontsize=8, color="#555")
fig.tight_layout(); fig.savefig(D / "so_do_khoi.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------------- hình 3.1: sơ đồ ER
fig, ax = plt.subplots(figsize=(11, 5.4))
ax.set_xlim(0, 11); ax.set_ylim(0, 5.4); ax.axis("off")


def table(x, y, w, title, rows, fc):
    hh = 0.32
    n = len(rows)
    ax.add_patch(FancyBboxPatch((x, y - hh * n), w, hh * n, boxstyle="square,pad=0", fc="white", ec="#44546A", lw=1.1))
    ax.add_patch(FancyBboxPatch((x, y), w, hh, boxstyle="square,pad=0", fc=fc, ec="#44546A", lw=1.1))
    ax.text(x + w / 2, y + hh / 2, title, ha="center", va="center", fontsize=9.5, fontweight="bold")
    for i, r in enumerate(rows):
        ax.text(x + 0.1, y - hh * i - hh / 2, r, va="center", fontsize=8)

table(0.2, 5.0, 3.5, "audio_files", ["id  INTEGER  PK", "file_path  TEXT  UNIQUE", "original_file  TEXT", "instrument  TEXT", "family  TEXT",
      "pitch, midi, pitch_hz", "dynamics, dynamics_group", "articulation, register", "duration_code, duration_s",
      "sample_rate, channels, bit_depth", "format, source, license"], BLUE)
table(4.5, 5.0, 3.0, "features", ["id  INTEGER  PK, FK", "f0_missing  INTEGER", "T_zcr_mean … T_rms_cv  (5)", "S_centroid_mean … S_contrast_7  (15)",
      "H_f0_midi, H_brightness_log2,", "H_odd_even_ratio  (3)", "M_mfcc1_mean … M_mfcc20_std  (40)", "C_chroma_C … C_chroma_B  (12)"], GRN)
table(8.3, 5.0, 2.55, "scaler_params", ["feature  TEXT  PK", "grp  TEXT  (T/S/H/M/C)", "mean  REAL", "std  REAL", "weight  REAL", "fill_value  REAL", "in_timbre  INTEGER"], YEL)
ax.add_patch(FancyArrowPatch((4.5, 3.9), (3.7, 3.9), arrowstyle="-|>", mutation_scale=12, lw=1.2, color="#333"))
ax.text(4.1, 4.02, "1 – 1", ha="center", fontsize=8)
ax.add_patch(FancyArrowPatch((7.5, 3.6), (8.3, 3.6), arrowstyle="<->", mutation_scale=12, lw=1.2, color="#333", linestyle="--"))
ax.text(7.9, 3.72, "tên cột", ha="center", fontsize=8)
box(ax, 4.5, 0.55, 3.0, 0.55, "VIEW v_feature_summary\n(thống kê theo nhạc cụ)", GREY, 8.5)
fig.tight_layout(); fig.savefig(D / "erd.png", dpi=200); plt.close(fig)
print("Đã vẽ so_do_khoi.png, erd.png ->", D)
