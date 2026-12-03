"""Sinh báo cáo câu 3–4 (.docx, cùng định dạng báo cáo câu 1–2) + các hình kết quả.
Chạy sau: 01–09 và 10_figures_cau3_cau4.py.   Kết quả: ../BaoCao_Phan3_Phan4_NhacCuBoHoi.docx"""
import sqlite3, sys, platform
from collections import Counter
import numpy as np, pandas as pd, librosa, librosa.display, sklearn, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import *
from search_engine import SearchEngine
from report_lib import Report

TEMPLATE = Path("..") / "BaoCao_Phan1_Phan2_NhacCuBoHoi.docx"
OUT_DOCX = Path("..") / "BaoCao_Phan3_Phan4_NhacCuBoHoi.docx"
FD = FIG_DIR / "he_thong"; FD.mkdir(parents=True, exist_ok=True)
plt.rcParams["font.family"] = "DejaVu Sans"
INST = list(INSTRUMENTS)
C_Q, C_T = "#4C78A8", "#E45756"


def n(x, d=3):                      # số kiểu Việt Nam: dấu phẩy thập phân
    return f"{x:.{d}f}".replace(".", ",")


def nv(x):                          # giá trị đặc trưng: đủ chữ số có nghĩa
    return n(x, 6) if abs(x) < 0.01 else n(x, 4)


def pct(x, d=0):
    return n(100 * x, d) + "%"


eng = SearchEngine()
meta = eng.meta
cat = pd.read_csv(OUT_DIR / "catalog.csv")
unseen_csv = pd.read_csv(OUT_DIR / "unseen_query_candidates.csv")
res = pd.read_csv(OUT_DIR / "danh_gia" / "ket_qua_truy_van.csv")
p5tab = pd.read_csv(OUT_DIR / "precision_at_5.csv")
known = res[res.loai == "da_co"].copy()
unk = res[res.loai == "chua_co"].copy()
FAM = INSTRUMENTS

# ===================================================================== số liệu đánh giá
sp = lambda s: s.split("|")
known["p5"] = [np.mean([x == i for x in sp(s)]) for s, i in zip(known.top5_instrument, known.instrument)]
known["pf"] = [np.mean([FAM[x] == FAM[i] for x in sp(s)]) for s, i in zip(known.top5_instrument, known.instrument)]
known["p1"] = [sp(s)[0] == i for s, i in zip(known.top5_instrument, known.instrument)]
known["hit5"] = [i in sp(s) for s, i in zip(known.top5_instrument, known.instrument)]
known["p5_75"] = [np.mean([x == i for x in sp(s)]) for s, i in zip(known.top75_instrument, known.instrument)]
per = known.groupby("instrument")[["p1", "p5", "pf", "hit5", "p5_75"]].mean().reindex(INST)
ALL = known[["p1", "p5", "pf", "hit5", "p5_75"]].mean()
conf = pd.crosstab(known.instrument, known.top5_instrument.map(lambda s: sp(s)[0])).reindex(index=INST, columns=INST, fill_value=0)
off = [(a, b, int(conf.loc[a, b])) for a in INST for b in INST if a != b and conf.loc[a, b] > 0]
off.sort(key=lambda t: -t[2])
t_ext, t_srch = res.t_extract_s, res.t_search_ms
corr_t = float(np.corrcoef(res.dur_s, res.t_extract_s)[0, 1])


def unseen_dist(inst):
    c = Counter(x for s in unk[unk.instrument == inst].top5_instrument for x in sp(s))
    tot = sum(c.values())
    return {i: c.get(i, 0) for i in INST}, tot


# ===================================================================== truy vấn minh hoạ
def find_raw(name, df):
    return Path(df[df.raw_path.map(lambda p: Path(p).name) == name].raw_path.iloc[0])


Q1_NAME = known.file.iloc[known.instrument.eq("clarinet").values.argmax()]
Q2_NAME = unk[unk.instrument == "contrabassoon"].file.iloc[0]
Q1_PATH, Q2_PATH = find_raw(Q1_NAME, cat), find_raw(Q2_NAME, unseen_csv)


def run_query(path):
    raw_sec = librosa.get_duration(path=str(path))
    y, raw = eng.features_of(path)
    return dict(path=path, raw_sec=raw_sec, y=y, raw=raw, out=eng.search(raw, k=5))


Q1, Q2 = run_query(Q1_PATH), run_query(Q2_PATH)
Q1["inst"], Q2["inst"] = "clarinet", "contrabassoon"

# ===================================================================== hình
def fig_preproc(q, fname):
    fig, ax = plt.subplots(2, 1, figsize=(7.2, 4.6))
    t = np.arange(len(q["y"])) / TARGET_SR
    ax[0].plot(t, q["y"], lw=.5, color=C_Q); ax[0].set_ylabel("biên độ"); ax[0].set_xlim(0, t[-1])
    D_ = librosa.amplitude_to_db(np.abs(librosa.stft(q["y"], n_fft=N_FFT, hop_length=HOP)), ref=np.max)
    im = librosa.display.specshow(D_, sr=TARGET_SR, hop_length=HOP, x_axis="time", y_axis="log", ax=ax[1], cmap="magma")
    fig.colorbar(im, ax=ax[1], format="%+2.0f dB"); ax[1].set_ylabel("tần số (Hz)")
    fig.tight_layout(); fig.savefig(FD / fname, dpi=170); plt.close(fig)


def fig_cos(q, fname):
    out = q["out"]; sims = out["sims"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1.1, 1]})
    order = np.argsort(-sims)
    cols = [C_T if j in set(out["top"]) else "#B8C2CC" for j in order]
    ax[0].bar(range(len(order)), sims[order], color=cols, width=1.0)
    ax[0].set_xlabel("500 file trong CSDL (xếp giảm dần)"); ax[0].set_ylabel("cosine")
    ax[0].set_title("Điểm tương đồng (đỏ: top-5)", fontsize=10)
    data = [sims[(meta.instrument == i).values] for i in INST]
    bp = ax[1].boxplot(data, vert=False, labels=INST, patch_artist=True, medianprops=dict(color="k"))
    for b, i in zip(bp["boxes"], INST):
        b.set_facecolor("#F4B6B6" if i in set(out["result"].instrument) else "#DCE6F5")
    ax[1].set_xlabel("cosine"); ax[1].invert_yaxis(); ax[1].set_title("Phân bố theo nhạc cụ trong CSDL", fontsize=10)
    ax[1].tick_params(axis="y", labelsize=8)
    fig.tight_layout(); fig.savefig(FD / fname, dpi=170); plt.close(fig)


def fig_feat(q, fname):
    out = q["out"]; j = out["top"][0]; m = eng.timbre
    a, b = out["x"][m], eng.X[j, m]; names = np.array(eng.cols)[m]; g = eng.grp[m]
    fig, ax = plt.subplots(figsize=(10.5, 3.3))
    xs = np.arange(len(a))
    ax.bar(xs - .2, a, .4, color=C_Q, label="truy vấn"); ax.bar(xs + .2, b, .4, color=C_T, label="top-1")
    ax.axhline(0, color="k", lw=.6)
    start = 0
    for gg, lab in zip("TSHM", ["T", "S", "H", "M"]):
        k = int((g == gg).sum())
        ax.axvline(start - .5, color="#888", lw=.8, ls=":")
        ax.text(start + k / 2 - .5, ax.get_ylim()[1] * 0.92, f"nhóm {lab}", ha="center", fontsize=8, color="#444")
        start += k
    ax.set_xticks(xs); ax.set_xticklabels([s.split("_", 1)[1] for s in names], rotation=90, fontsize=5.5)
    ax.set_ylabel("z-score × trọng số"); ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(FD / fname, dpi=170); plt.close(fig)


fig_preproc(Q1, "q1_tien_xu_ly.png"); fig_cos(Q1, "q1_cosine.png"); fig_feat(Q1, "q1_dac_trung.png")
fig_preproc(Q2, "q2_tien_xu_ly.png"); fig_cos(Q2, "q2_cosine.png")

fig, ax = plt.subplots(figsize=(9, 3.6))
x = np.arange(len(INST))
ax.bar(x - .2, per.p5, .4, color=C_Q, label="vector âm sắc 62 chiều (có trọng số)")
ax.bar(x + .2, per.p5_75, .4, color="#B8C2CC", label="toàn bộ 75 chiều (có trọng số)")
ax.axhline(.1, color="k", ls="--", lw=.8); ax.text(len(INST) - .5, .12, "ngẫu nhiên = 0,1", ha="right", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(INST, rotation=30, fontsize=9); ax.set_ylim(0, 1.05); ax.set_ylabel("Precision@5")
ax.legend(fontsize=8, loc="upper left", ncol=1)
fig.tight_layout(); fig.savefig(FD / "p5_theo_nhac_cu.png", dpi=170); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.6, 5.6))
im = ax.imshow(conf.values, cmap="Blues")
ax.set_xticks(range(10)); ax.set_xticklabels(INST, rotation=45, ha="right", fontsize=8)
ax.set_yticks(range(10)); ax.set_yticklabels(INST, fontsize=8)
ax.set_xlabel("nhạc cụ của file hạng 1"); ax.set_ylabel("nhạc cụ thật của file truy vấn")
for i in range(10):
    for j in range(10):
        v = conf.values[i, j]
        if v: ax.text(j, i, v, ha="center", va="center", fontsize=8, color="white" if v > 12 else "black")
fig.tight_layout(); fig.savefig(FD / "ma_tran_nham_lan.png", dpi=170); plt.close(fig)

dist = {i: unseen_dist(i) for i in UNSEEN}
fig, ax = plt.subplots(figsize=(9, 3.6))
for k_, (ui, c_) in enumerate(zip(UNSEEN, ["#4C78A8", "#E45756"])):
    cnt, tot = dist[ui]
    ax.bar(np.arange(10) + (k_ - .5) * .4, [100 * cnt[i] / tot for i in INST], .4, color=c_, label=ui)
ax.set_xticks(range(10)); ax.set_xticklabels(INST, rotation=30, fontsize=9)
ax.set_ylabel("% trong các file top-5"); ax.legend(fontsize=9)
fig.tight_layout(); fig.savefig(FD / "nhac_cu_chua_co.png", dpi=170); plt.close(fig)

# ===================================================================== SQL minh hoạ (chạy thật)
con = sqlite3.connect(OUT_DIR / "instruments.db")
q_view = pd.read_sql("SELECT * FROM v_feature_summary ORDER BY avg_centroid_hz DESC", con)
q_flute = pd.read_sql("SELECT a.file_path, ROUND(f.S_centroid_mean, 1) AS centroid_hz FROM audio_files a "
                      "JOIN features f ON f.id = a.id WHERE a.instrument = 'flute' ORDER BY centroid_hz DESC LIMIT 3", con)
q_fam = pd.read_sql("SELECT a.family, COUNT(*) AS so_file, ROUND(AVG(f.H_brightness_log2), 2) AS do_sang, "
                    "ROUND(AVG(f.T_attack_time), 3) AS tan_cong_s FROM audio_files a JOIN features f ON f.id = a.id "
                    "GROUP BY a.family", con)
n_null = int(pd.read_sql("SELECT COUNT(*) c FROM features WHERE f0_missing = 1", con).c[0])
n_orph = int(pd.read_sql("SELECT COUNT(*) c FROM features WHERE id NOT IN (SELECT id FROM audio_files)", con).c[0])
sqlite_ver = sqlite3.sqlite_version
con.close()
db_kb = (OUT_DIR / "instruments.db").stat().st_size / 1024

# ===================================================================== kiểm tra nhất quán
cons = []
for i in [0, 60, 130, 210, 300, 380, 450]:
    y_, raw_ = eng.features_of(DATASET_DIR / meta.file_path[i])
    o_ = eng.search(raw_, k=5)
    z_ = (np.where(np.isnan(raw_), eng.fill, raw_) - eng.mean) / eng.std
    cons.append((meta.instrument[i], meta.file_path[i].split("/")[-1], float(np.abs(z_ - eng.Z[i]).max()),
                 int(o_["top"][0] == i), float(o_["sims"][i])))

# ===================================================================== dựng báo cáo
R = Report(TEMPLATE)
body = R.body
# --- giữ trang bìa (đoạn 0–13), xoá phần còn lại
paras = R.doc.paragraphs
start = [p.text for p in paras].index("MỤC LỤC")
kill, hit = [], False
for el in list(body):
    if el is paras[start]._p:
        hit = True
    if hit and el is not R.sect:
        kill.append(el)
for el in kill:
    body.remove(el)
sub = paras[6].runs[0]
sub.text = "(Câu 3 – Câu 4: Xây dựng CSDL và hệ thống tìm kiếm)"
# --- bỏ ảnh cũ không còn dùng (giảm dung lượng file)
used = set(body.xpath('.//@r:embed') + body.xpath('.//@r:id'))
for rid, rel in list(R.doc.part.rels.items()):
    if rel.reltype.endswith("/image") and rid not in used and not rel.is_external:
        if rid not in set(R.doc.element.xpath('//w:footerReference/@r:id')):
            R.doc.part.rels.pop(rid)

R.toc()

# ------------------------------------------------------------------- MỞ ĐẦU
R.h1("MỞ ĐẦU")
R.h2("Bối cảnh và mục tiêu")
R.p("Báo cáo này trình bày câu 3 và câu 4 của bài tập lớn, nối tiếp phần báo cáo câu 1 và câu 2 (bộ dữ liệu 500 file và "
    "bộ đặc trưng). Cụ thể, yêu cầu của đề bài là:")
R.bullet([("b", "Câu 3:"), " triển khai các thuật toán/công cụ trích rút các đặc trưng đã xác định ở câu 2; xây dựng hệ CSDL để quản trị các "
          "đặc trưng âm thanh cho tất cả các file dữ liệu."])
R.bullet([("b", "Câu 4:"), " triển khai hệ thống tìm kiếm âm thanh tương đồng, đầu vào là một file âm thanh mới về một nhạc cụ bộ hơi (loại đã "
          "có hoặc chưa có trong dữ liệu), đầu ra là 5 file giống nhất xếp theo độ tương đồng giảm dần. Gồm: (a) sơ đồ khối, chức năng, dữ liệu vào/ra "
          "từng khối và quy trình thực hiện; (b) minh hoạ các kết quả trung gian của một truy vấn; (c) đánh giá kết quả."])
R.h2("Kết quả của câu 1 và câu 2 được sử dụng")
R.p(["Câu 1 cho bộ dữ liệu gồm 500 file WAV (44,1 kHz, mono, 16-bit) của 10 nhạc cụ bộ hơi, mỗi nhạc cụ 50 file, mỗi file một nốt đơn chơi bình "
     "thường dài 0,8–8,7 giây. Câu 2 cho vector đặc trưng 75 chiều thuộc 5 nhóm (T, S, H, M, C) và kết luận: dùng ",
     ("b", "vector âm sắc 62 chiều có trọng số"), f" (nhóm T, S, M và hai đặc trưng hoạ âm) cho Precision@5 theo nhạc cụ khoảng {n(p5tab.P5_nhac_cu[6])}, "
     f"cao hơn so với dùng cả 75 chiều ({n(p5tab.P5_nhac_cu[9])}) vì f0 và chroma mô tả cao độ chứ không mô tả nhạc cụ. "
     "Hai kết quả này là đầu vào trực tiếp của câu 3 và câu 4."])
R.h2("Phạm vi và cách tiếp cận")
R.p("Hệ thống được xây bằng Python. Việc trích đặc trưng dùng thư viện librosa; CSDL dùng SQLite; giao diện tìm kiếm dùng Streamlit. Toàn bộ quy trình "
    "gồm hai giai đoạn: giai đoạn xây dựng (chạy một lần: tiền xử lý, trích đặc trưng, nạp vào CSDL) và giai đoạn truy vấn (mỗi lần tìm kiếm: "
    "xử lý file mới bằng đúng các bước đã dùng cho dữ liệu, rồi so sánh với CSDL). Việc dùng chung một hàm trích đặc trưng cho cả hai giai đoạn bảo đảm "
    "vector của file truy vấn và vector trong CSDL so sánh được với nhau.")
R.p("Cấu trúc báo cáo bám theo hai câu của đề bài. Câu 3 gồm: triển khai bộ trích đặc trưng (mục 3.1) và xây dựng CSDL quản trị đặc trưng (mục 3.2). "
    "Câu 4 gồm: thiết kế hệ thống (mục 4.1, tương ứng câu 4a), minh hoạ kết quả trung gian (mục 4.2, câu 4b) và đánh giá kết quả (mục 4.3, câu 4c). "
    "Câu 5 (demo) được thực hiện bằng giao diện Streamlit mô tả ở mục 4.1.5.")

# ------------------------------------------------------------------- CÂU 3
R.h1("CÂU 3. TRÍCH RÚT ĐẶC TRƯNG VÀ XÂY DỰNG CƠ SỞ DỮ LIỆU")
R.p("Câu 3 yêu cầu triển khai công cụ trích rút các đặc trưng đã xác định ở câu 2 và xây dựng CSDL để quản trị đặc trưng của tất cả các file. Mục 3.1 trình "
    "bày công cụ trích đặc trưng và cách kiểm tra nó; mục 3.2 trình bày CSDL.")
R.h2("3.1. Triển khai bộ trích đặc trưng")
R.h3("3.1.1. Công cụ và môi trường")
R.p(f"Chương trình viết bằng Python {platform.python_version()}. Các thư viện chính: librosa {librosa.__version__} (phân tích âm thanh: STFT, MFCC, chroma, "
    f"pYIN…), NumPy {np.__version__} (tính toán vector), pandas {pd.__version__} (bảng dữ liệu), scikit-learn {sklearn.__version__} (PCA, cosine ở "
    f"phần đánh giá), SQLite {sqlite_ver} qua module sqlite3 của Python (CSDL), matplotlib (hình vẽ), Streamlit (giao diện). Thông số phân tích khung "
    f"lấy đúng như câu 2: tần số lấy mẫu {str(TARGET_SR)[:2]}.{str(TARGET_SR)[2:]} Hz, cửa sổ {N_FFT} mẫu (≈ 46 ms), bước nhảy {HOP} mẫu (≈ 11,6 ms); riêng thời gian tấn công dùng bước nhảy "
    f"{ATTACK_HOP} mẫu.")
R.h3("3.1.2. Cấu trúc chương trình")
R.p("Mỗi bước của quy trình là một chương trình riêng, đọc kết quả của bước trước và ghi ra thư mục output/. Cách tổ chức này cho phép chạy lại "
    "từng bước và kiểm tra kết quả trung gian của nó.")
R.table_caption("3.1", "Các chương trình của hệ thống")
R.table(["Chương trình", "Chức năng", "Đầu vào", "Đầu ra"], [
    ["01_catalog.py", "Quét 9.749 file gốc, đọc nhãn từ tên file, đo độ dài thực", "File MP3 gốc", "catalog.csv"],
    ["02_select.py", "Lọc nốt đơn chơi bình thường, chọn 50 file/nhạc cụ theo ma trận cường độ × quãng", "catalog.csv", "selected.csv"],
    ["03_preprocess.py", "MP3 → WAV mono 44,1 kHz, cắt lặng, chuẩn hoá đỉnh −1 dBFS", "selected.csv", "dataset/*.wav, metadata.csv"],
    ["06_features.py", "Trích vector 75 đặc trưng (hàm extract)", "dataset/*.wav", "features.csv"],
    ["07_feature_value.py", "Đánh giá giá trị thông tin, tính mean/std/trọng số", "features.csv", "scaler_params.csv…"],
    ["08_build_db.py", "Tạo CSDL SQLite và nạp dữ liệu", "metadata, features, scaler_params", "instruments.db"],
    ["search_engine.py", "Lõi tìm kiếm: tiền xử lý, trích đặc trưng, chuẩn hoá, cosine, top-k", "File truy vấn, instruments.db", "Top-5 và giá trị trung gian"],
    ["app.py", "Giao diện Streamlit (câu 5)", "search_engine.py", "Trang web demo"],
    ["09_evaluate.py", "Đánh giá bằng 260 file truy vấn mới (câu 4c)", "File ngoài CSDL", "danh_gia/*.csv"],
], [1900, 3500, 1900, 1771])
R.h3("3.1.3. Hàm trích đặc trưng extract()")
R.p("Hàm extract() nhận đường dẫn một file âm thanh và trả về từ điển 75 giá trị. Hàm không dùng nhãn nhạc cụ, nên dùng nguyên vẹn cho cả file trong "
    "CSDL và file truy vấn mới. Các bước thực hiện:")
R.bullet([("b", "Đọc và cắt lặng:"), " đọc file ở 44,1 kHz mono, cắt khoảng lặng đầu/cuối (ngưỡng 40 dB dưới đỉnh)."])
R.bullet([("b", "Nhóm T:"), " tính ZCR và RMS theo khung, rồi thời gian tấn công (tự cài đặt: thời gian năng lượng tăng từ 10% lên 90% đỉnh trong 0,5 giây đầu, "
          "bước nhảy 64 mẫu), trọng tâm thời gian và hệ số biến thiên năng lượng pha ngân."])
R.bullet([("b", "Nhóm S:"), " tính STFT một lần, từ đó suy ra centroid, bandwidth, rolloff 85%, flatness (mỗi loại lấy trung bình và độ lệch chuẩn) và spectral contrast 7 dải."])
R.bullet([("b", "Nhóm H:"), " ước lượng f0 bằng pYIN (25–4200 Hz), lấy trung vị trên các khung có giọng; độ sáng tương đối = log2(centroid / f0); tỉ lệ hoạ âm lẻ/chẵn "
          "đo trên phổ trung bình 32.768 điểm, từ 10 hoạ âm đầu."])
R.bullet([("b", "Nhóm M:"), " 20 hệ số MFCC, lấy trung bình và độ lệch chuẩn qua các khung (40 chiều)."])
R.bullet([("b", "Nhóm C:"), " chroma 12 lớp nốt từ phổ công suất, lấy trung bình qua các khung."])
R.table_caption("3.2", "Ánh xạ từ nhóm đặc trưng sang cách cài đặt")
R.table(["Nhóm", "Số chiều", "Hàm/thuật toán sử dụng", "Cài đặt"], [
    ["T (thời gian)", "5", "zero_crossing_rate, rms; thời gian tấn công", "librosa + hàm attack_time tự viết"],
    ["S (phổ)", "15", "stft, spectral_centroid/bandwidth/rolloff/flatness/contrast", "librosa"],
    ["H (hoạ âm)", "3", "pyin; độ sáng log2; tỉ lệ hoạ âm lẻ/chẵn", "librosa + tự viết"],
    ["M (MFCC)", "40", "mfcc (20 hệ số) → trung bình, độ lệch chuẩn", "librosa"],
    ["C (chroma)", "12", "chroma_stft", "librosa"],
], [1700, 1100, 4000, 2271], align=["l", "c", "l", "l"])
R.h3("3.1.4. Giá trị thiếu, chuẩn hoá và trọng số")
R.p(["Đặc trưng f0 có thể không ước lượng được với file quá ngắn hoặc quá nhiễu; khi đó ba đặc trưng nhóm H phụ thuộc f0 bị thiếu. Chương trình điền bằng ",
     ("b", "trung vị của toàn bộ 500 file"), " (không dùng nhãn nhạc cụ, để file truy vấn được xử lý y hệt) và lưu giá trị điền vào bảng scaler_params. "
     f"Trên bộ 500 file hiện tại có {n_null} file thiếu f0, nên cơ chế này chưa phải kích hoạt, nhưng vẫn cần cho file truy vấn bất kỳ."])
R.p(["Sau khi điền, mỗi đặc trưng được chuẩn hoá z-score: z = (x − mean) / std, với mean và std tính trên 500 file trong CSDL và ",
     ("b", "lưu lại trong scaler_params"), ". Sau đó mỗi chiều nhân trọng số 1/√d với d là số chiều của nhóm (T: 0,447; S: 0,258; H: 0,577; M: 0,158; C: 0,289) "
     "để mỗi nhóm đóng góp ngang nhau vào độ dài vector. Lưu tham số vào CSDL là điều kiện để file truy vấn mới được chuẩn hoá bằng đúng thang đo "
     "của dữ liệu, không phải tính lại từ 500 file mỗi lần tìm."])
R.h3("3.1.5. Kiểm thử bộ trích đặc trưng")
R.p("Để kiểm tra đường xử lý của file truy vấn khớp với đường xử lý dữ liệu, lấy 7 file trong CSDL (mỗi file một nhạc cụ khác nhau), cho đi qua đúng quy trình "
    "của một truy vấn mới (đọc lại file WAV, tiền xử lý, trích đặc trưng, chuẩn hoá) rồi so với vector đã lưu. Kết quả ở Bảng 3.3: cả 7 file đều xuất hiện "
    "ở hạng 1 trong kết quả tìm kiếm với cosine bằng hoặc rất gần 1, và chênh lệch lớn nhất giữa hai vector z-score không vượt quá "
    f"{n(max(c[2] for c in cons), 2)} độ lệch chuẩn.")
R.table_caption("3.3", "Kiểm tra nhất quán: file trong CSDL đi qua đường truy vấn")
R.table(["Nhạc cụ", "File", "Chênh lệch z-score lớn nhất", "Hạng 1 là chính nó", "Cosine với chính nó"],
        [[c[0], c[1], n(c[2], 3), "đúng" if c[3] else "sai", n(c[4], 5)] for c in cons],
        [1300, 3300, 1700, 1371, 1400], align=["l", "l", "c", "c", "c"])
R.p([("b", "Nhận xét."), " Chênh lệch nhỏ hơn 0,05 độ lệch chuẩn đến từ việc đọc lại file WAV 16-bit và cắt lặng lần thứ hai, không đáng kể so với khác biệt giữa "
     "các nhạc cụ. Như vậy file truy vấn và file trong CSDL được biểu diễn trong cùng một không gian."])
R.p([("b", "Thời gian chạy."), f" Trên {len(res)} file truy vấn của phần đánh giá, trích 75 đặc trưng mất trung bình {n(t_ext.mean(), 1)} giây/file "
     f"(trung vị {n(t_ext.median(), 1)} giây); thời gian tăng theo độ dài file (hệ số tương quan {n(corr_t, 2)}). Bước so sánh với 500 vector mất trung bình "
     f"{n(t_srch.mean(), 1)} ms, rất nhỏ so với bước trích đặc trưng. Do đó phần lớn thời gian một truy vấn là trích đặc trưng của file mới; "
     "đặc trưng của 500 file trong CSDL đã tính sẵn một lần."])

R.h2("3.2. Xây dựng CSDL quản trị đặc trưng")
R.h3("3.2.1. Lựa chọn hệ quản trị CSDL")
R.p(f"CSDL được xây bằng SQLite, lưu trong một file duy nhất output/instruments.db (dung lượng {n(db_kb, 0)} KB). Lý do chọn: (1) không cần cài đặt hay chạy máy chủ, "
    "thuận tiện khi chạy demo và nộp bài; (2) module sqlite3 có sẵn trong Python; (3) hỗ trợ đầy đủ SQL, khoá chính/ngoại, chỉ mục và view; "
    "(4) quy mô 500 vector 75 chiều rất nhỏ so với khả năng của SQLite. Với quy mô lớn hơn nhiều (hàng trăm nghìn file), có thể chuyển sang hệ quản trị "
    "có máy chủ (MySQL, PostgreSQL) và chỉ mục tìm láng giềng gần đúng; lược đồ dưới đây vẫn dùng lại được.")
R.h3("3.2.2. Lược đồ CSDL")
R.p("CSDL gồm ba bảng và một view (Hình 3.1). Tách riêng bảng thông tin (audio_files) và bảng đặc trưng (features) để dữ liệu mô tả file không lẫn với "
    "dữ liệu số dùng để tính toán; bảng scaler_params lưu tham số chuẩn hoá để dùng cho file truy vấn.")
R.figure(FD / "erd.png", 15.0)
R.figure_caption("3.1", "Lược đồ CSDL SQLite gồm ba bảng và một view.")
R.table_caption("3.4", "Bảng audio_files: thông tin mô tả từng file (500 dòng)")
R.table(["Cột", "Kiểu", "Ý nghĩa"], [
    ["id", "INTEGER, khoá chính", "Mã file (1–500)"],
    ["file_path", "TEXT, duy nhất", "Đường dẫn tương đối của file WAV trong dataset/"],
    ["original_file", "TEXT", "Tên file MP3 gốc của Philharmonia"],
    ["instrument, family", "TEXT, không rỗng", "Nhạc cụ (10 loại) và nhóm (woodwind/brass)"],
    ["pitch, midi, pitch_hz", "TEXT, INTEGER, REAL", "Nốt nhạc, số MIDI, tần số chuẩn"],
    ["dynamics, dynamics_group", "TEXT", "Cường độ (pianissimo…fortissimo) và nhóm (soft/medium/loud)"],
    ["articulation, register", "TEXT", "Kỹ thuật chơi; quãng (low/mid/high)"],
    ["duration_code, duration_s", "TEXT, REAL", "Mã độ dài gốc; độ dài thực sau xử lý (giây)"],
    ["sample_rate, channels, bit_depth, format", "INTEGER, TEXT", "Thông số định dạng lưu trữ (44.100 Hz, mono, 16-bit, WAV)"],
    ["source, license", "TEXT", "Nguồn và giấy phép dữ liệu"],
], [2500, 2100, 4471])
R.table_caption("3.5", "Bảng features: 75 đặc trưng của từng file (500 dòng)")
R.table(["Cột", "Kiểu", "Ý nghĩa"], [
    ["id", "INTEGER, khoá chính và khoá ngoại → audio_files(id)", "Mỗi file có đúng một vector; xoá file thì xoá luôn đặc trưng (ON DELETE CASCADE)"],
    ["f0_missing", "INTEGER, không rỗng", "1 nếu f0 không ước lượng được và đã điền bằng trung vị"],
    ["T_* (5 cột)", "REAL, không rỗng", "zcr_mean, zcr_std, attack_time, temporal_centroid, rms_cv"],
    ["S_* (15 cột)", "REAL, không rỗng", "centroid, bandwidth, rolloff, flatness (mean, std); contrast_1…7"],
    ["H_* (3 cột)", "REAL, không rỗng", "f0_midi, brightness_log2, odd_even_ratio"],
    ["M_* (40 cột)", "REAL, không rỗng", "mfcc1…20 (mean, std)"],
    ["C_* (12 cột)", "REAL, không rỗng", "chroma_C … chroma_B"],
], [1700, 3100, 4271])
R.p("Mỗi đặc trưng là một cột riêng (không gộp thành một chuỗi hay một khối nhị phân). Cách này cho phép dùng SQL để lọc, sắp xếp và thống kê theo từng đặc trưng, "
    "và mở bằng các công cụ xem SQLite vẫn đọc được từng giá trị.")
R.table_caption("3.6", "Bảng scaler_params: tham số chuẩn hoá (75 dòng)")
R.table(["Cột", "Ý nghĩa"], [
    ["feature (khoá chính)", "Tên đặc trưng, trùng tên cột trong bảng features"],
    ["grp", "Nhóm đặc trưng: T, S, H, M hoặc C"],
    ["mean, std", "Trung bình và độ lệch chuẩn trên 500 file, dùng để chuẩn hoá z-score"],
    ["weight", "Trọng số nhóm 1/√d (d là số chiều của nhóm)"],
    ["fill_value", "Giá trị điền khi đặc trưng bị thiếu (trung vị của 500 file)"],
    ["in_timbre", "1 nếu đặc trưng thuộc bộ âm sắc 62 chiều dùng để xếp hạng, 0 nếu không (f0 và chroma)"],
], [2800, 6271])
R.h3("3.2.3. Ràng buộc và chỉ mục")
R.bullet(["Khoá chính trên id (audio_files, features) và feature (scaler_params); ràng buộc UNIQUE trên file_path để không nạp trùng một file."])
R.bullet(["Khoá ngoại features.id → audio_files.id, bật PRAGMA foreign_keys; mọi dòng đặc trưng đều có dòng mô tả tương ứng."])
R.bullet(["NOT NULL cho nhạc cụ, nhóm và cả 75 cột đặc trưng (giá trị thiếu đã được điền trước khi nạp)."])
R.bullet(["Chỉ mục trên audio_files(instrument) và audio_files(family) để lọc nhanh theo nhạc cụ hoặc nhóm."])
R.bullet(["View v_feature_summary: thống kê số file và trung bình vài đặc trưng chính theo nhạc cụ, dùng để xem nhanh và kiểm tra dữ liệu."])
R.h3("3.2.4. Nạp dữ liệu và kiểm tra toàn vẹn")
R.p(f"Chương trình 08_build_db.py tạo lại CSDL từ ba nguồn: dataset/metadata.csv → audio_files (500 dòng), output/features.csv → features (500 dòng), "
    f"output/scaler_params.csv → scaler_params (75 dòng). Sau khi nạp: số dòng của audio_files và features đều bằng 500; không có dòng đặc trưng nào mồ côi "
    f"(không thuộc file nào: {n_orph}); không có cột đặc trưng rỗng; số file phải điền f0 là {n_null}.")
R.h3("3.2.5. Truy vấn quản trị mẫu")
R.p("Ba truy vấn dưới đây minh hoạ việc quản trị và khai thác đặc trưng bằng SQL; kết quả là đầu ra thật của CSDL.")
R.p([("b", "Truy vấn 1."), " Thống kê theo nhạc cụ (dùng view), sắp theo centroid giảm dần:"], indent=False)
R.code(["SELECT * FROM v_feature_summary ORDER BY avg_centroid_hz DESC;"])
R.table_caption("3.7", "Kết quả truy vấn 1")
R.table(["Nhạc cụ", "Nhóm", "Số file", "Centroid TB (Hz)", "Tấn công TB (s)", "Độ sáng TB (log2)"],
        [[r.instrument, r.family, r.n_files, n(r.avg_centroid_hz, 1), n(r.avg_attack_s, 3), n(r.avg_brightness_log2, 2)] for r in q_view.itertuples()],
        [1700, 1300, 1000, 1700, 1700, 1671], align=["l", "l", "c", "c", "c", "c"])
R.p([("b", "Truy vấn 2."), " Ba file flute có phổ sáng nhất (centroid cao nhất):"], indent=False)
R.code(["SELECT a.file_path, ROUND(f.S_centroid_mean, 1) AS centroid_hz",
        "FROM audio_files a JOIN features f ON f.id = a.id",
        "WHERE a.instrument = 'flute' ORDER BY centroid_hz DESC LIMIT 3;"])
R.table_caption("3.8", "Kết quả truy vấn 2")
R.table(["File", "Centroid (Hz)"], [[r.file_path, n(r.centroid_hz, 1)] for r in q_flute.itertuples()], [6571, 2500], align=["l", "c"])
R.p([("b", "Truy vấn 3."), " So sánh hai nhóm hơi gỗ và hơi đồng theo độ sáng và thời gian tấn công trung bình:"], indent=False)
R.code(["SELECT a.family, COUNT(*) AS so_file,",
        "       ROUND(AVG(f.H_brightness_log2), 2) AS do_sang,",
        "       ROUND(AVG(f.T_attack_time), 3) AS tan_cong_s",
        "FROM audio_files a JOIN features f ON f.id = a.id GROUP BY a.family;"])
R.table_caption("3.9", "Kết quả truy vấn 3")
R.table(["Nhóm", "Số file", "Độ sáng TB (log2)", "Tấn công TB (s)"],
        [[r.family, r.so_file, n(r.do_sang, 2), n(r.tan_cong_s, 3)] for r in q_fam.itertuples()],
        [2300, 1700, 2600, 2471], align=["l", "c", "c", "c"])
R.p([("b", "Nhận xét."), " Kết quả truy vấn 1 và 3 khớp với phân tích ở câu 1–2: tuba có centroid thấp nhất, flute cao nhất trong các nhạc cụ có trong bảng; "
     "nhóm kèn đồng có độ sáng tương đối cao hơn nhóm hơi gỗ. Điều này cho thấy dữ liệu trong CSDL là dữ liệu của bộ trích đặc trưng, không bị sai lệch khi nạp."])
R.h2("3.3. Tổng kết câu 3")
R.bullet(["Triển khai bộ trích đặc trưng 75 chiều bằng hàm extract() (librosa và hàm tự viết cho thời gian tấn công, độ sáng, tỉ lệ hoạ âm lẻ/chẵn); "
          "dùng chung một hàm cho dữ liệu và file truy vấn."])
R.bullet(["Xây CSDL SQLite với ba bảng (audio_files, features, scaler_params), khoá chính/ngoại, chỉ mục và một view; lưu đủ đặc trưng của 500 file và tham số chuẩn hoá."])
R.bullet(["Kiểm thử: file trong CSDL đi qua đường truy vấn luôn trả về chính nó ở hạng 1 (cosine ≥ 0,9999); truy vấn SQL cho kết quả khớp phân tích ở câu 1–2."])

# ------------------------------------------------------------------- CÂU 4
R.h1("CÂU 4. HỆ THỐNG TÌM KIẾM ÂM THANH TƯƠNG ĐỒNG")
R.p("Câu 4 yêu cầu hệ thống nhận một file âm thanh mới và trả về 5 file trong CSDL giống nhất, xếp theo độ tương đồng giảm dần. Mục 4.1 trình bày thiết kế "
    "(câu 4a), mục 4.2 minh hoạ kết quả trung gian của hai truy vấn (câu 4b), mục 4.3 đánh giá hệ thống (câu 4c).")
R.h2("4.1. Thiết kế hệ thống")
R.h3("4.1.1. Sơ đồ khối")
R.p("Hệ thống gồm hai giai đoạn (Hình 4.1). Giai đoạn A (M1–M5) xây dựng CSDL một lần: chọn dữ liệu, tiền xử lý, trích đặc trưng, tính tham số chuẩn hoá và lưu vào "
    "SQLite. Giai đoạn B (M6–M11) chạy cho mỗi truy vấn: xử lý file mới bằng đúng các bước của giai đoạn A, chuẩn hoá bằng tham số đọc từ CSDL, so sánh với 500 vector "
    "và trả về 5 file giống nhất.")
R.figure(FD / "so_do_khoi.png", 15.5)
R.figure_caption("4.1", "Sơ đồ khối hệ thống tìm kiếm âm thanh tương đồng.")
R.h3("4.1.2. Chức năng và dữ liệu vào/ra của từng khối")
R.table_caption("4.1", "Chức năng và dữ liệu vào/ra của các khối")
R.table(["Khối", "Chức năng", "Đầu vào", "Đầu ra"], [
    ["M1 Chọn dữ liệu", "Lọc nốt đơn chơi bình thường, chọn 50 file/nhạc cụ theo ma trận cường độ × quãng", "9.749 file MP3 gốc", "Danh sách 500 file"],
    ["M2 Tiền xử lý", "Chuyển WAV mono 44,1 kHz, cắt lặng (−40 dB), chuẩn hoá đỉnh −1 dBFS", "500 file MP3", "500 file WAV, metadata"],
    ["M3 Trích đặc trưng", "Tính 75 đặc trưng thuộc 5 nhóm T, S, H, M, C", "File WAV", "Vector 75 chiều"],
    ["M4 Chuẩn hoá", "Tính mean, std, trọng số nhóm, giá trị điền thiếu trên 500 vector", "500 vector thô", "Tham số chuẩn hoá"],
    ["M5 CSDL SQLite", "Lưu thông tin file, đặc trưng và tham số chuẩn hoá", "Metadata, vector, tham số", "instruments.db"],
    ["M6 File truy vấn", "Nhận file âm thanh mới (tải lên, chọn file chưa có trong CSDL, hoặc chọn một file trong CSDL)", "Người dùng chọn", "File âm thanh bất kỳ"],
    ["M7 Tiền xử lý", "Giống M2: mono 44,1 kHz, cắt lặng, chuẩn hoá đỉnh", "File truy vấn", "Tín hiệu chuẩn"],
    ["M8 Trích đặc trưng", "Gọi đúng hàm extract() của M3", "Tín hiệu chuẩn", "Vector thô 75 chiều"],
    ["M9 Chuẩn hoá + trọng số", "Điền giá trị thiếu, z-score, nhân trọng số nhóm; lấy 62 chiều âm sắc", "Vector thô, tham số từ CSDL", "Vector 62 chiều"],
    ["M10 Tính tương đồng", "Cosine giữa vector truy vấn và 500 vector trong CSDL", "Vector truy vấn, 500 vector", "500 điểm cosine"],
    ["M11 Xếp hạng", "Sắp giảm dần, lấy 5 file đầu, đọc thông tin file từ CSDL", "500 điểm cosine", "Top-5 và giá trị trung gian"],
], [1650, 3400, 2000, 2021])
R.h3("4.1.3. Quy trình thực hiện")
R.bullet([("b", "Bước 1 – Nhận file:"), " người dùng tải file lên hoặc chọn file; file không bắt buộc nằm trong CSDL và có thể thuộc nhạc cụ chưa có."])
R.bullet([("b", "Bước 2 – Tiền xử lý:"), " đọc ở 44,1 kHz mono, cắt lặng đầu/cuối, chuẩn hoá đỉnh về −1 dBFS (giống dữ liệu trong CSDL)."])
R.bullet([("b", "Bước 3 – Trích đặc trưng:"), " tính vector thô 75 chiều bằng hàm extract()."])
R.bullet([("b", "Bước 4 – Chuẩn hoá:"), " đọc mean, std, trọng số, giá trị điền từ bảng scaler_params; điền giá trị thiếu, tính z-score, nhân trọng số nhóm."])
R.bullet([("b", "Bước 5 – Tính tương đồng:"), " lấy 62 chiều âm sắc, tính cosine với 500 vector đã chuẩn hoá và nhân trọng số trong CSDL."])
R.bullet([("b", "Bước 6 – Xếp hạng và trả kết quả:"), " sắp giảm dần theo cosine, lấy 5 file đầu, hiển thị thông tin, cho nghe lại và hiển thị các giá trị trung gian."])
R.h3("4.1.4. Độ đo tương đồng và bộ đặc trưng dùng để so sánh")
R.p("Độ tương đồng giữa vector truy vấn a và vector b của một file trong CSDL (đã chuẩn hoá và nhân trọng số) là cosine:")
R.formula("cos(a, b) = (a · b) / (‖a‖ · ‖b‖)")
R.p("Cosine so sánh hướng của hai vector, tức mẫu hình cao/thấp của các đặc trưng so với trung bình, và không phụ thuộc độ lớn tổng thể; giá trị càng gần 1 càng giống. "
    "Chọn cosine vì file cùng nhạc cụ nhưng khác cường độ hay khác nốt có độ lớn đặc trưng khác nhau, trong khi hình dạng âm sắc giống nhau.")
R.p("Bộ đặc trưng dùng để xếp hạng là vector âm sắc 62 chiều (nhóm T, S, M, độ sáng và tỉ lệ hoạ âm lẻ/chẵn), bỏ f0 và chroma. Lý do lấy từ câu 2 và được kiểm chứng "
    "ở Bảng 4.2: các đặc trưng cao độ tìm được file cùng nốt (Precision@5 cùng nốt cao) nhưng rất kém khi tìm file cùng nhạc cụ; khi đưa vào cùng vector âm sắc, chúng "
    "kéo kết quả về những file cùng nốt thay vì cùng nhạc cụ.")
R.table_caption("4.2", "Precision@5 (leave-one-out trên 500 file) theo cấu hình đặc trưng")
sel_rows = [6, 5, 9, 8, 7]
R.table(["Cấu hình", "Số chiều", "P@5 cùng nhạc cụ", "P@5 cùng nhóm gỗ/đồng", "P@5 cùng nốt"],
        [[p5tab.cau_hinh[i], p5tab.so_chieu[i], n(p5tab.P5_nhac_cu[i]), n(p5tab.P5_go_dong[i]), n(p5tab.P5_cung_not[i])] for i in sel_rows],
        [3500, 900, 1550, 1700, 1421], align=["l", "c", "c", "c", "c"])
R.p([("b", "Nhận xét."), f" Vector âm sắc 62 chiều có trọng số cho P@5 cùng nhạc cụ cao nhất ({n(p5tab.P5_nhac_cu[6])}), đồng thời P@5 cùng nốt thấp nhất "
     f"({n(p5tab.P5_cung_not[6])}) trong các cấu hình âm sắc, nghĩa là kết quả tìm kiếm phản ánh nhạc cụ chứ không phải cao độ. Thêm f0 và chroma (75 chiều) làm P@5 cùng nhạc cụ giảm xuống "
     f"{n(p5tab.P5_nhac_cu[9])}. Vì vậy hệ thống dùng 62 chiều âm sắc có trọng số."])
R.h3("4.1.5. Giao diện hệ thống (demo)")
R.p("Giao diện xây bằng Streamlit (chạy lệnh streamlit run app.py), gồm bốn thẻ:")
R.bullet([("b", "Tìm kiếm:"), " chọn nguồn file truy vấn (tải file lên; chọn một file của nhạc cụ chưa có trong CSDL như bass-clarinet, contrabassoon; hoặc chọn một file trong CSDL "
          "và bỏ chính nó), nghe lại file, nhấn nút tìm; hiển thị 5 file giống nhất kèm điểm cosine, thông tin file và trình phát âm thanh; bên dưới là các "
          "giá trị trung gian (dạng sóng, phổ, bảng đặc trưng thô → z-score → có trọng số, bảng tính cosine, so sánh đặc trưng với file hạng 1)."])
R.bullet([("b", "Sơ đồ khối và quy trình:"), " sơ đồ khối, bảng chức năng và dữ liệu vào/ra của từng khối."])
R.bullet([("b", "Đánh giá:"), " Precision@5 leave-one-out theo nhạc cụ trên CSDL."])
R.bullet([("b", "CSDL:"), " ô chạy câu lệnh SELECT trên instruments.db (chỉ đọc)."])

# ------------------------------------------------------------------- 4.2
def top5_rows(q):
    out, rows = q["out"], []
    a = out["x"][eng.timbre]
    for j, (_, r) in zip(out["top"], out["result"].iterrows()):
        b = eng.X[j, eng.timbre]
        gs = eng.group_similarity(out["x"], j)
        rows.append([int(r.hang), f"{r.instrument}\n{r.pitch}, {r.dynamics}", n(float(a @ b), 3), n(float(np.linalg.norm(b)), 3),
                     n(float(r.cosine), 4), n(gs["T"], 2), n(gs["S"], 2), n(gs["H"], 2), n(gs["M"], 2)])
    return rows, float(np.linalg.norm(a))


R.h2("4.2. Minh hoạ kết quả trung gian của quá trình truy vấn")
R.p("Hai truy vấn dưới đây dùng file nằm ngoài CSDL: truy vấn 1 là nốt của nhạc cụ đã có (clarinet), truy vấn 2 là nốt của nhạc cụ chưa có trong dữ liệu (contrabassoon). "
    "Cả hai là file đầu tiên của nhạc cụ đó trong danh sách truy vấn đánh giá ở mục 4.3 (không chọn riêng file cho kết quả đẹp).")
R.h3("4.2.1. Truy vấn 1: nhạc cụ đã có trong CSDL")
r1 = known[known.file == Q1_NAME].iloc[0]
R.p([("b", "File truy vấn: "), Q1_NAME, f" (clarinet, nốt {r1.pitch}, cường độ {r1.dynamics}). File gốc dài {n(Q1['raw_sec'], 2)} giây, sau cắt lặng còn {n(len(Q1['y']) / TARGET_SR, 2)} giây."])
R.p([("b", "Bước 1 – Tiền xử lý. "), "Hình 4.2 là tín hiệu sau tiền xử lý (mono 44,1 kHz, cắt lặng, đỉnh −1 dBFS) và spectrogram của nó."])
R.figure(FD / "q1_tien_xu_ly.png", 12.5)
R.figure_caption("4.2", "Truy vấn 1: dạng sóng và spectrogram sau tiền xử lý.")
R.p([("b", "Bước 2 – Giá trị đặc trưng. "), "Bảng 4.3 trích 14 trong 75 đặc trưng của file truy vấn, qua từng bước chuẩn hoá: giá trị thô, z-score (so với 500 file trong CSDL), "
     "trọng số nhóm và giá trị cuối z × trọng số."])
key = ["T_attack_time", "T_zcr_mean", "S_centroid_mean", "S_bandwidth_mean", "S_rolloff_mean", "S_flatness_mean", "S_contrast_4", "H_f0_midi",
       "H_brightness_log2", "H_odd_even_ratio", "M_mfcc1_mean", "M_mfcc2_mean", "M_mfcc3_mean", "C_chroma_D"]
ix = [eng.cols.index(k) for k in key]
o1 = Q1["out"]
R.table_caption("4.3", "Một số đặc trưng của file truy vấn 1 qua các bước chuẩn hoá")
R.table(["Đặc trưng", "Giá trị thô", "z-score", "Trọng số", "z × trọng số", "Dùng so sánh"],
        [[eng.cols[i], nv(Q1["raw"][i]), n(o1["z"][i], 2), n(eng.w[i], 3), n(o1["x"][i], 3), "có" if eng.timbre[i] else "không"] for i in ix],
        [2400, 1500, 1200, 1100, 1500, 1371], align=["l", "c", "c", "c", "c", "c"])
f0_midi = Q1["raw"][eng.cols.index("H_f0_midi")]
f0_note = float(librosa.midi_to_hz(f0_midi))
oe_z = o1["z"][eng.cols.index("H_odd_even_ratio")]
R.p([("b", "Nhận xét."), f" f0 ước lượng là {n(f0_note, 1)} Hz (số MIDI {n(f0_midi, 1)}), "
     + (f"khớp nốt {r1.pitch} của file. " if abs(f0_midi - r1.midi) <= 1 else f"lệch so với nốt {r1.pitch} trong nhãn (MIDI {int(r1.midi)}). ")
     + f"Tỉ lệ hoạ âm lẻ/chẵn có z-score {n(oe_z, 2)}"
     + (", dương lớn, phù hợp với hoạ âm lẻ nổi trội của clarinet. " if oe_z > 1 else ". ")
     + "Hai đặc trưng cao độ (f0, chroma) hiển thị trong bảng nhưng không tham gia tính cosine."])
R.p([("b", "Bước 3 – Tính độ tương đồng. "), "Vector 62 chiều của file truy vấn được so với 500 vector trong CSDL. Hình 4.3 (trái) là 500 điểm cosine xếp giảm dần, "
     "phải là phân bố điểm theo từng nhạc cụ; các nhạc cụ có mặt trong top-5 được tô đỏ."])
R.figure(FD / "q1_cosine.png", 15.5)
R.figure_caption("4.3", "Truy vấn 1: điểm cosine với 500 file (trái) và phân bố theo nhạc cụ (phải).")
rows1, na1 = top5_rows(Q1)
R.p(["Bảng 4.4 là chi tiết phép tính cho 5 file hạng cao nhất. Vector truy vấn có độ dài ‖a‖ = ", n(na1, 3), ". Với mỗi file, cosine = a·b / (‖a‖ · ‖b‖). "
     "Các cột cos T, S, H, M là cosine riêng từng nhóm đặc trưng, để thấy nhóm nào làm file giống hay khác."])
R.table_caption("4.4", "Top-5 của truy vấn 1 và các giá trị tính cosine")
R.table(["Hạng", "Nhạc cụ, nốt, cường độ", "a·b", "‖b‖", "cosine", "cos T", "cos S", "cos H", "cos M"], rows1,
        [600, 2300, 800, 800, 1000, 700, 700, 700, 1471], align=["c", "l", "c", "c", "c", "c", "c", "c", "c"], size=20)
res1 = o1["result"]
same_note = int((res1.pitch == r1.pitch).sum())
R.p([("b", "Nhận xét."), f" Truy vấn là clarinet; trong 5 file hạng cao nhất có {int((res1.instrument == 'clarinet').sum())}/5 là clarinet. "
     f"Điểm cosine giảm dần từ {n(res1.cosine.iloc[0], 4)} (hạng 1) xuống {n(res1.cosine.iloc[-1], 4)} (hạng 5), đúng thứ tự yêu cầu. "
     f"Trong 5 file trả về có {same_note}/5 file cùng nốt {r1.pitch} với truy vấn, nên xếp hạng dựa chủ yếu vào âm sắc chứ không phải cao độ."])
R.p([("b", "Bước 4 – So sánh đặc trưng với file hạng 1. "), "Hình 4.4 vẽ 62 đặc trưng âm sắc (đã chuẩn hoá và có trọng số) của file truy vấn và của file hạng 1, nhóm theo T, S, H, M. "
     "Hai file có hình dạng tương tự nhau ở phần lớn các nhóm, đó là lý do cosine cao."])
R.figure(FD / "q1_dac_trung.png", 15.5)
R.figure_caption("4.4", "Truy vấn 1: so sánh 62 đặc trưng âm sắc giữa file truy vấn (xanh) và file hạng 1 (đỏ).")

R.h3("4.2.2. Truy vấn 2: nhạc cụ chưa có trong CSDL")
r2 = unk[unk.file == Q2_NAME].iloc[0]
R.p([("b", "File truy vấn: "), Q2_NAME, f" (contrabassoon, nốt {r2.pitch}, cường độ {r2.dynamics}). Contrabassoon là nhạc cụ hơi gỗ lưỡi gà kép, âm vực thấp hơn bassoon một quãng tám; "
     f"nhạc cụ này không có trong CSDL. File gốc dài {n(Q2['raw_sec'], 2)} giây, sau cắt lặng còn {n(len(Q2['y']) / TARGET_SR, 2)} giây."])
R.figure(FD / "q2_tien_xu_ly.png", 12.5)
R.figure_caption("4.5", "Truy vấn 2: dạng sóng và spectrogram sau tiền xử lý.")
rows2, na2 = top5_rows(Q2)
R.table_caption("4.5", "Top-5 của truy vấn 2 và các giá trị tính cosine")
R.table(["Hạng", "Nhạc cụ, nốt, cường độ", "a·b", "‖b‖", "cosine", "cos T", "cos S", "cos H", "cos M"], rows2,
        [600, 2300, 800, 800, 1000, 700, 700, 700, 1471], align=["l"] * 1 + ["l"] + ["c"] * 7, size=20)
res2 = Q2["out"]["result"]
R.figure(FD / "q2_cosine.png", 15.5)
R.figure_caption("4.6", "Truy vấn 2: điểm cosine với 500 file (trái) và phân bố theo nhạc cụ (phải).")
bs = [k for k, i in enumerate(res2.instrument) if i == "bassoon"]
n_brass2 = int(sum(FAM[i] == "brass" for i in res2.instrument))
R.p([("b", "Nhận xét."), f" Điểm cosine cao nhất là {n(res2.cosine.iloc[0], 4)}; các hạng 1–5 gồm: " + ", ".join(f"{a} {b}" for a, b in zip(res2.instrument, res2.pitch)) +
     f". Trong 5 file có {5 - n_brass2} file hơi gỗ và {n_brass2} file kèn đồng"
     + (f"; bassoon (nhạc cụ họ hàng gần nhất của contrabassoon) xuất hiện ở hạng {bs[0] + 1}" if bs else "; bassoon không xuất hiện trong top-5")
     + ". Vì CSDL không có contrabassoon nên không có đáp án đúng tuyệt đối; khoảng cách giữa điểm các hạng nhỏ, cho thấy không có file nào trong CSDL "
     "thực sự giống rõ rệt nhạc cụ này, và nốt rất trầm khiến hệ thống dễ trả về các nhạc cụ trầm khác họ. Mục 4.3.3 đánh giá chi tiết trên 60 file của hai nhạc cụ chưa có."])

# ------------------------------------------------------------------- 4.3
R.h2("4.3. Đánh giá kết quả")
R.h3("4.3.1. Phương pháp đánh giá")
R.p([f"Để đánh giá khả năng tìm kiếm với file MỚI (không nằm trong CSDL), dùng {len(known)} file truy vấn của 10 nhạc cụ đã có (mỗi nhạc cụ {len(known) // 10} file) lấy từ phần "
     "bộ Philharmonia không được chọn vào CSDL. Để tránh kết quả cao giả tạo, các file cùng nhạc cụ, cùng nốt, cùng cường độ và cùng kỹ thuật với một file đã có trong CSDL "
     "(thực chất là bản trùng khác độ dài) bị loại khỏi tập truy vấn. Ngoài ra dùng "
     f"{len(unk)} file của hai nhạc cụ chưa có (bass-clarinet, contrabassoon, mỗi loại {len(unk) // 2} file). Các chỉ số:"])
R.bullet([("b", "Precision@5 (P@5):"), " tỉ lệ trong 5 file trả về có cùng nhạc cụ với truy vấn (ngẫu nhiên = 0,1)."])
R.bullet([("b", "P@1:"), " file hạng 1 có cùng nhạc cụ hay không."])
R.bullet([("b", "P@5 nhóm gỗ/đồng:"), " tỉ lệ trong 5 file trả về cùng nhóm hơi gỗ hoặc hơi đồng với truy vấn (ngẫu nhiên khoảng 0,5)."])
R.bullet([("b", "Hit@5:"), " trong 5 file có ít nhất một file cùng nhạc cụ hay không."])
R.h3("4.3.2. Kết quả với nhạc cụ đã có trong CSDL")
R.table_caption("4.6", f"Kết quả tìm kiếm theo nhạc cụ ({len(known)} truy vấn ngoài CSDL)")
R.table(["Nhạc cụ", "P@1", "P@5", "P@5 gỗ/đồng", "Hit@5", "P@5 (75 chiều)"],
        [[i, n(per.p1[i], 2), n(per.p5[i], 2), n(per.pf[i], 2), n(per.hit5[i], 2), n(per.p5_75[i], 2)] for i in INST] +
        [["Trung bình", n(ALL.p1, 3), n(ALL.p5, 3), n(ALL.pf, 3), n(ALL.hit5, 3), n(ALL.p5_75, 3)]],
        [1900, 1200, 1200, 1700, 1200, 1871], align=["l", "c", "c", "c", "c", "c"], bold_first_col=False)
R.figure(FD / "p5_theo_nhac_cu.png", 14.5)
R.figure_caption("4.7", "Precision@5 theo nhạc cụ với vector âm sắc 62 chiều và với toàn bộ 75 chiều; đường đứt là mức ngẫu nhiên.")
best = per.p5.sort_values(ascending=False); worst = per.p5.sort_values()
R.p([("b", "Nhận xét."), f" (1) Trên file mới của nhạc cụ đã có, P@5 trung bình là {n(ALL.p5, 3)} (gấp {n(ALL.p5 / 0.1, 1)} lần mức ngẫu nhiên), P@1 là {n(ALL.p1, 3)}, "
     f"và {pct(ALL.hit5, 1)} số truy vấn có ít nhất một file đúng nhạc cụ trong top-5. Kết quả gần với P@5 leave-one-out ở câu 2 ({n(p5tab.P5_nhac_cu[6])}), tức là hệ thống "
     f"không bị cao giả do kiểm tra trên chính dữ liệu của CSDL. (2) Nhạc cụ nhận diện tốt nhất là {best.index[0]} ({n(best.iloc[0], 2)}), {best.index[1]} ({n(best.iloc[1], 2)}) và "
     f"{best.index[2]} ({n(best.iloc[2], 2)}); kém nhất là {worst.index[0]} ({n(worst.iloc[0], 2)}) và {worst.index[1]} ({n(worst.iloc[1], 2)}). "
     f"(3) Phân biệt nhóm hơi gỗ/hơi đồng tốt hơn phân biệt từng nhạc cụ (P@5 nhóm {n(ALL.pf, 3)}). "
     f"(4) Dùng cả 75 chiều làm P@5 giảm còn {n(ALL.p5_75, 3)}, xác nhận quyết định bỏ f0 và chroma."])
R.p("Ma trận nhầm lẫn (Hình 4.8) thống kê nhạc cụ của file hạng 1 so với nhạc cụ thật của truy vấn, cho biết hệ thống nhầm những cặp nào.")
R.figure(FD / "ma_tran_nham_lan.png", 9.5)
R.figure_caption("4.8", "Ma trận nhầm lẫn của file hạng 1: hàng là nhạc cụ thật, cột là nhạc cụ của file hạng 1.")
top_off = off[:4]
mx = off[0][2]
R.p([("b", "Nhận xét."), f" Đường chéo chiếm phần lớn, nghĩa là file hạng 1 thường đúng nhạc cụ. Các nhầm lẫn nhiều nhất: " +
     "; ".join(f"{a} bị nhầm với {b} ({c}/20 lần, {'cùng nhóm' if FAM[a] == FAM[b] else 'khác nhóm'})" for a, b, c in top_off) +
     f". Nhầm lẫn phân tán, không cặp nào quá {mx}/20 truy vấn. Các cặp cùng nhóm là nhầm lẫn dễ hiểu về âm học; các cặp khác nhóm cho thấy ở một số nốt "
     "hình dạng phổ của hai nhạc cụ trùng nhau, là hạn chế của bộ đặc trưng trung bình theo thời gian."])
R.h3("4.3.3. Kết quả với nhạc cụ chưa có trong CSDL")
R.p("Với nhạc cụ chưa có, không có đáp án đúng tuyệt đối. Tiêu chí hợp lý là hệ thống trả về những nhạc cụ có họ hoặc âm vực gần với nhạc cụ truy vấn: bass-clarinet "
    "(clarinet trầm, cùng họ lưỡi gà đơn) nên gần clarinet và saxophone; contrabassoon (bassoon trầm một quãng tám, lưỡi gà kép) nên gần bassoon và các nhạc cụ trầm.")
rows_u = []
for i in INST:
    row = [i]
    for ui in UNSEEN:
        cnt, tot = dist[ui]
        row.append(f"{cnt[i]} ({pct(cnt[i] / tot)})")
    rows_u.append(row)
R.table_caption("4.7", "Nhạc cụ xuất hiện trong top-5 khi truy vấn bằng nhạc cụ chưa có (30 truy vấn × 5 = 150 vị trí mỗi nhạc cụ)")
R.table(["Nhạc cụ trong CSDL", "bass-clarinet", "contrabassoon"], rows_u, [3300, 2900, 2871], align=["l", "c", "c"])
R.figure(FD / "nhac_cu_chua_co.png", 14.5)
R.figure_caption("4.9", "Thành phần nhạc cụ trong top-5 khi truy vấn bằng nhạc cụ chưa có trong CSDL.")
bc, tb = dist["bass-clarinet"]; cb, tc = dist["contrabassoon"]
woodwind = [i for i in INST if FAM[i] == "woodwind"]
R.p([("b", "Nhận xét."), f" (1) Với bass-clarinet, hai nhạc cụ xuất hiện nhiều nhất là saxophone ({pct(bc['saxophone'] / tb)}) và clarinet ({pct(bc['clarinet'] / tb)}), "
     f"tổng {pct((bc['saxophone'] + bc['clarinet']) / tb)} số vị trí — đúng kỳ vọng vì cùng họ lưỡi gà đơn và có dải âm gần. Phần còn lại chủ yếu là trombone "
     f"({pct(bc['trombone'] / tb)}). (2) Với contrabassoon, tuba ({pct(cb['tuba'] / tc)}) và bassoon ({pct(cb['bassoon'] / tc)}) chiếm nhiều nhất; "
     f"bassoon là nhạc cụ họ hàng gần nhất, còn tuba xuất hiện vì cùng âm vực rất thấp. Các nhạc cụ hơi gỗ chỉ chiếm "
     f"{pct(sum(cb[i] for i in woodwind) / tc)} số vị trí, tức là với nốt trầm, bộ đặc trưng âm sắc bị kéo về các kèn đồng trầm. "
     "(3) Điều này cho thấy hệ thống tìm được nhạc cụ gần về âm sắc và âm vực, nhưng chưa phân biệt chắc chắn họ lưỡi gà với họ kèn đồng ở quãng rất trầm."])
R.h3("4.3.4. Tốc độ")
R.p(f"Một truy vấn gồm trích đặc trưng (trung bình {n(t_ext.mean(), 1)} giây, trung vị {n(t_ext.median(), 1)} giây) và so sánh với 500 vector (trung bình {n(t_srch.mean(), 1)} ms). "
    "Thời gian chủ yếu dành cho bước trích đặc trưng của file mới. Với quy mô 500 file, so sánh tuần tự (brute-force) là đủ nhanh; với CSDL lớn hơn nhiều có thể dùng "
    "chỉ mục láng giềng gần đúng.")
R.h3("4.3.5. Ưu điểm, hạn chế và hướng cải thiện")
R.bullet([("b", "Ưu điểm:"), f" hệ thống chạy được với file bất kỳ (kể cả nhạc cụ chưa có); P@5 trên file mới là {n(ALL.p5, 3)} và P@5 theo nhóm gỗ/đồng là {n(ALL.pf, 3)}; "
          "mọi bước trung gian (đặc trưng, z-score, cosine) đều có thể xem lại, thuận tiện cho kiểm tra và giải thích kết quả; CSDL gọn, dễ nộp và demo."])
R.bullet([("b", "Hạn chế 1:"), " một số nhạc cụ có P@5 thấp (" + ", ".join(f"{i} {n(per.p5[i], 2)}" for i in worst.index[:3]) + "), do âm sắc trùng với nhạc cụ khác ở một số dải nốt."])
R.bullet([("b", "Hạn chế 2:"), " với nhạc cụ chưa có ở quãng rất trầm, kết quả thiên về kèn đồng trầm do bộ đặc trưng chưa tách đủ họ lưỡi gà khỏi họ kèn đồng."])
R.bullet([("b", "Hạn chế 3:"), " dữ liệu từ một nguồn, mỗi nhạc cụ do một nhạc công thu trong cùng điều kiện; file truy vấn thu ở môi trường khác (phòng, micro) có thể cho kết quả kém hơn; "
          "chưa kiểm tra với bản thu ngoài Philharmonia."])
R.bullet([("b", "Hạn chế 4:"), " mỗi truy vấn chỉ xử lý một nốt đơn; đoạn nhạc nhiều nốt hoặc có nhiều nhạc cụ chưa được hỗ trợ."])
R.bullet([("b", "Hướng cải thiện:"), " bổ sung đặc trưng chuyên biệt theo họ (ví dụ kiểu hoạ âm lẻ/chẵn theo quãng); chuẩn hoá theo cao độ để giảm ảnh hưởng của nốt; thử độ đo khác "
          "hoặc học trọng số đặc trưng từ nhãn; thêm dữ liệu từ nguồn khác để kiểm tra khả năng khái quát."])

# ------------------------------------------------------------------- KẾT LUẬN
R.h1("KẾT LUẬN")
R.h2("Kết quả đạt được")
R.bullet([("b", "Câu 3:"), " triển khai bộ trích đặc trưng 75 chiều (hàm extract) dùng chung cho dữ liệu và file truy vấn; xây CSDL SQLite gồm ba bảng, khoá chính/ngoại, chỉ mục và view, "
          "lưu đặc trưng của 500 file và tham số chuẩn hoá; kiểm thử cho thấy file trong CSDL đi qua đường truy vấn luôn trả về chính nó ở hạng 1."])
R.bullet([("b", "Câu 4:"), " xây hệ thống tìm kiếm nhận file âm thanh mới, trích đặc trưng, chuẩn hoá bằng tham số trong CSDL, tính cosine trên vector âm sắc 62 chiều và trả về 5 file giống nhất "
          "xếp giảm dần; có sơ đồ khối, bảng chức năng vào/ra, quy trình, minh hoạ giá trị trung gian của hai truy vấn và giao diện Streamlit để demo."])
R.bullet([("b", "Đánh giá:"), f" trên {len(known)} file truy vấn ngoài CSDL của nhạc cụ đã có, P@5 = {n(ALL.p5, 3)}, P@1 = {n(ALL.p1, 3)}, P@5 theo nhóm gỗ/đồng = {n(ALL.pf, 3)}; "
          f"với nhạc cụ chưa có, kết quả nghiêng về nhạc cụ họ hàng gần (bass-clarinet → saxophone, clarinet; contrabassoon → tuba, bassoon)."])
R.h2("Hạn chế")
R.bullet(["Một số nhạc cụ nhận diện còn nhầm (" + ", ".join(f"{i} {n(per.p5[i], 2)}" for i in worst.index[:3]) + "); nhạc cụ chưa có ở quãng rất trầm bị kéo về kèn đồng."])
R.bullet(["Dữ liệu và file truy vấn đều từ Philharmonia; chưa kiểm tra với bản thu ngoài nguồn này."])
R.bullet(["Mỗi truy vấn chỉ là một nốt đơn của một nhạc cụ; chưa xử lý đoạn nhạc nhiều nốt hay nhiều nhạc cụ."])
R.bullet(["So sánh tuần tự phù hợp 500 file; CSDL lớn cần chỉ mục tìm kiếm gần đúng."])

# ------------------------------------------------------------------- TÀI LIỆU THAM KHẢO
R.h1("TÀI LIỆU THAM KHẢO")
for ref in [
    "Philharmonia Orchestra. Sound Samples. https://philharmonia.co.uk/resources/sound-samples/",
    "McFee, B., Raffel, C., Liang, D., Ellis, D. P. W., McVicar, M., Battenberg, E., Nieto, O. (2015). librosa: Audio and music signal analysis in Python. Proceedings of the 14th Python in Science Conference.",
    "Mauch, M., Dixon, S. (2014). pYIN: A fundamental frequency estimator using probabilistic threshold distributions. IEEE ICASSP.",
    "Davis, S., Mermelstein, P. (1980). Comparison of parametric representations for monosyllabic word recognition in continuously spoken sentences. IEEE Trans. ASSP, 28(4).",
    "Peeters, G. (2004). A large set of audio features for sound description (similarity and classification) in the CUIDADO project. IRCAM.",
    "Manning, C. D., Raghavan, P., Schütze, H. (2008). Introduction to Information Retrieval. Cambridge University Press (độ đo cosine và Precision@k).",
    "SQLite Documentation. https://www.sqlite.org/docs.html",
    "Streamlit Documentation. https://docs.streamlit.io/",
]:
    R.bullet(ref, num_id=4)

R.save(OUT_DOCX)
print("Đã lưu", OUT_DOCX.resolve())
