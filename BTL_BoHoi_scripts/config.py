# ============================================================
#  CẤU HÌNH CHUNG — chỉ cần sửa file này
# ============================================================
from pathlib import Path

# Thư mục gốc chứa dữ liệu Philharmonia đã giải nén (có thể có thư mục con
# Brass/Woodwind/… và cả file .zip — script chỉ quét .mp3/.wav ở mọi cấp)
_HERE = Path(__file__).resolve().parent
# Ưu tiên thư mục raw/ nằm cạnh script (Brass/, Woodwind/ đặt trong đó);
# nếu không có thì dùng D:\csdldpt. Máy nào để dữ liệu chỗ khác thì sửa dòng dưới.
RAW_DIR = _HERE / "raw" if (_HERE / "raw").is_dir() else Path(r"D:\csdldpt")

# Thư mục đầu ra (tự tạo, nằm cạnh các script)
OUT_DIR      = Path("output")
DATASET_DIR  = Path("dataset")          # 500 file WAV đã chuẩn hoá
FIG_DIR      = OUT_DIR / "figures"

# 10 nhạc cụ đưa vào CSDL  -> nhóm (family)
INSTRUMENTS = {
    "flute": "woodwind", "oboe": "woodwind", "clarinet": "woodwind",
    "bassoon": "woodwind", "saxophone": "woodwind", "cor-anglais": "woodwind",
    "trumpet": "brass", "trombone": "brass", "french-horn": "brass", "tuba": "brass",
}
# Nhạc cụ bộ hơi KHÁC có trong Philharmonia -> KHÔNG đưa vào CSDL,
# giữ lại làm file truy vấn "nhạc cụ chưa có trong dữ liệu" cho Phase 4
UNSEEN = {"bass-clarinet": "woodwind", "contrabassoon": "woodwind"}
# Tên khác của nhạc cụ đã có: KHÔNG dùng (file english-horn_* trùng từng byte với cor-anglais_*)
DUPLICATE_NAMES = {"english-horn": "cor-anglais"}

# File bị loại sau khi nghe duyệt (ghi TÊN FILE GỐC, ví dụ "flute_A4_1_forte_normal.mp3")
EXCLUDE_FILES = [
]

FILES_PER_INSTRUMENT = 50
# Độ dài âm thanh thực tối thiểu (đã bỏ khoảng lặng). Mã độ dài trong tên file
# không đáng tin (file mã "1" của trombone chỉ đo được ~0,95 s), nên dùng số đo.
# CHỐT LẠI sau khi xem bảng "do_dai_theo_ma.csv" của bước 1.
MIN_ACTIVE_SEC = 0.8
MAX_ACTIVE_SEC = 12.0     # bỏ nốt ngân quá dài (> 12 s, tới 70 s): vượt một hơi thổi, chậm và lệch đặc trưng
FALLBACK_MIN_SEC = 0.5    # chỉ dùng khi một nhạc cụ không đủ file

# ---------------- QUY TẮC CHỌN FILE ----------------
# Mỗi file phải là 1 NỐT, 1 cao độ ổn định
EXCLUDE_DURATION_CODES = {"phrase"}                       # câu nhạc nhiều nốt (8–19 s)
BANNED_ARTIC_KEYWORDS = ["trill", "gliss", "tremolo", "slur"]   # nhiều cao độ trong 1 file

# Nhóm cường độ (cresc-decresc, crescendo… không thuộc nhóm nào -> bị loại)
DYN_GROUP = {"pianissimo": "soft", "piano": "soft",
             "mezzo-piano": "medium", "mezzo-forte": "medium",
             "forte": "loud", "fortissimo": "loud"}

# Kỹ thuật được coi là "chơi bình thường"
NORMAL_ARTIC = {"normal", "non-vibrato"}

# Ma trận chọn: (nhóm cường độ, quãng) -> số file. Tổng = 50.
# Quãng = chia dải cao độ CÓ SẴN của từng nhạc cụ thành 3 phần bằng nhau (thấp/trung/cao)
QUOTA = {
    ("soft", "low"): 6,   ("soft", "mid"): 6,   ("soft", "high"): 5,
    ("medium", "low"): 6, ("medium", "mid"): 6, ("medium", "high"): 5,
    ("loud", "low"): 5,   ("loud", "mid"): 6,   ("loud", "high"): 5,
}

# Tuỳ chọn: thêm vài file kỹ thuật đặc biệt (mặc định TẮT). Các file này được
# gắn cờ special_technique = True trong metadata để có thể lọc ra khi phân tích.
USE_SPECIAL = False
SPECIAL_KEYWORDS = ["vibrato", "mute", "con-sord", "slap", "subtone", "flutter"]
SPECIAL_MAX = 5           # tối đa / nhạc cụ

# Tiền xử lý
TARGET_SR = 44100
TRIM_TOP_DB = 40          # cắt khoảng lặng dưới -40 dB so với đỉnh
PEAK_DBFS = -1.0          # chuẩn hoá đỉnh về -1 dBFS

# Trích đặc trưng (Phase 2) — cùng tần số lấy mẫu với dữ liệu lưu trữ
FEAT_SR = 44100
N_FFT = 2048              # cửa sổ ≈ 46 ms
HOP = 512                 # bước nhảy ≈ 11,6 ms
ATTACK_HOP = 64           # bước nhảy ≈ 1,5 ms khi đo thời gian tấn công
ATTACK_WINDOW_SEC = 0.5   # chỉ xét 0,5 s đầu khi đo tấn công

SOURCE = "Philharmonia Orchestra Sound Samples"
LICENSE = "Theo dieu khoan su dung tren philharmonia.co.uk (ghi nguon)"   # TV1 kiem tra va ghi dung ten giay phep
SEED = 42
