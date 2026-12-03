"""PHASE 4–5 — Giao diện demo tìm kiếm tiếng nhạc cụ bộ hơi.
Chạy:  streamlit run app.py"""
import os, tempfile
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)           # config.py dùng đường dẫn tương đối

import numpy as np, pandas as pd, streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, librosa, librosa.display
from config import *
from search_engine import SearchEngine

st.set_page_config(page_title="Tìm kiếm tiếng nhạc cụ bộ hơi", layout="wide")
GRP_NAME = {"T": "Thời gian", "S": "Phổ", "H": "Hoạ âm", "M": "MFCC", "C": "Chroma"}
FAM_VN = {"woodwind": "hơi gỗ", "brass": "hơi đồng"}


@st.cache_resource
def get_engine():
    return SearchEngine()


if not (OUT_DIR / "instruments.db").exists():
    st.error("Chưa có output/instruments.db — hãy chạy 08_build_db.py trước.")
    st.stop()
eng = get_engine()
meta = eng.meta

st.title("🎺 Tìm kiếm tiếng nhạc cụ bộ hơi tương đồng")
tab_search, tab_flow, tab_eval, tab_db = st.tabs(
    ["🔎 Tìm kiếm", "🧩 Sơ đồ khối & quy trình", "📊 Đánh giá", "🗄️ CSDL"])

# =====================================================================  TÌM KIẾM
with tab_search:
    src = st.radio("Nguồn file truy vấn",
                   ["Tải file lên", "Nhạc cụ CHƯA có trong CSDL", "Một file trong CSDL (bỏ chính nó)"],
                   horizontal=True)
    qpath, exclude_id, label = None, None, ""
    if src == "Tải file lên":
        up = st.file_uploader("Chọn file âm thanh (wav/mp3/flac/ogg)", type=["wav", "mp3", "flac", "ogg"])
        if up is not None:
            tmp = Path(tempfile.gettempdir()) / ("query_" + up.name)
            tmp.write_bytes(up.getbuffer())
            qpath, label = tmp, up.name
    elif src == "Nhạc cụ CHƯA có trong CSDL":
        cand_file = OUT_DIR / "unseen_query_candidates.csv"
        if cand_file.exists():
            cand = pd.read_csv(cand_file)
            cand = cand[cand.raw_path.map(lambda p: Path(p).exists())]
            inst = st.selectbox("Nhạc cụ", sorted(cand.instrument.unique()))
            sub = cand[cand.instrument == inst].reset_index(drop=True)
            sub["nhan"] = sub.raw_path.map(lambda p: Path(p).stem)
            pick = st.selectbox(f"File ({len(sub)} file)", sub.nhan)
            qpath = Path(sub.loc[sub.nhan == pick, "raw_path"].iloc[0])
            label = qpath.name
        else:
            st.warning("Không thấy output/unseen_query_candidates.csv (chạy 02_select.py).")
    else:
        inst = st.selectbox("Nhạc cụ", list(INSTRUMENTS))
        sub = meta[meta.instrument == inst]
        pick = st.selectbox("File", sub.file_path)
        qpath = DATASET_DIR / pick
        exclude_id = int(sub.loc[sub.file_path == pick, "id"].iloc[0])
        label = pick

    if qpath is not None:
        st.audio(str(qpath))
        if st.button("Tìm 5 file giống nhất", type="primary"):
            with st.spinner("Đang trích đặc trưng và so sánh…"):
                y, raw = eng.features_of(qpath)
                out = eng.search(raw, k=5, exclude_id=exclude_id)
            st.session_state["q"] = dict(label=label, y=y, raw=raw, out=out)

    q = st.session_state.get("q")
    if q:
        out, res = q["out"], q["out"]["result"]
        st.divider()
        st.subheader(f"Kết quả cho: {q['label']}")

        # --- đoán nhạc cụ theo top-5
        vote = res.instrument.value_counts()
        fam_vote = res.family.value_counts()
        st.info(f"Top-5 chủ yếu thuộc **{vote.index[0]}** ({vote.iloc[0]}/5) — nhóm "
                f"**{FAM_VN[fam_vote.index[0]]}** ({fam_vote.iloc[0]}/5)")

        # --- top-5 kèm nghe
        for _, r in res.iterrows():
            c1, c2, c3 = st.columns([1, 4, 5])
            c1.metric(f"#{int(r.hang)}", f"{r.cosine:.4f}")
            c2.markdown(f"**{r.instrument}** ({FAM_VN[r.family]})  \nnốt {r.pitch} · {r.dynamics} · {r.duration_s:.2f} s  \n"
                        f"`{r.file_path}`")
            c3.audio(str(DATASET_DIR / r.file_path))

        # --- 4b: kết quả trung gian
        st.divider()
        st.subheader("Kết quả trung gian")
        i1, i2 = st.columns(2)
        with i1:
            st.markdown("**① Tín hiệu sau tiền xử lý (mono 44,1 kHz, cắt lặng, chuẩn hoá −1 dBFS)**")
            fig, ax = plt.subplots(2, 1, figsize=(6, 4.2))
            t = np.arange(len(q["y"])) / TARGET_SR
            ax[0].plot(t, q["y"], lw=.5); ax[0].set_ylabel("biên độ")
            D = librosa.amplitude_to_db(np.abs(librosa.stft(q["y"], n_fft=N_FFT, hop_length=HOP)), ref=np.max)
            librosa.display.specshow(D, sr=TARGET_SR, hop_length=HOP, x_axis="time", y_axis="log", ax=ax[1])
            fig.tight_layout(); st.pyplot(fig); plt.close(fig)
        with i2:
            st.markdown("**② Điểm cosine với toàn bộ 500 file (top-5 tô đỏ)**")
            fig, ax = plt.subplots(figsize=(6, 4.2))
            order = np.argsort(-out["sims"])
            colors = ["#E45756" if j in set(out["top"]) else "#9AA5B1" for j in order]
            ax.bar(range(len(order)), out["sims"][order], color=colors, width=1)
            ax.set_xlabel("file (xếp giảm dần)"); ax.set_ylabel("cosine")
            fig.tight_layout(); st.pyplot(fig); plt.close(fig)

        st.markdown("**③ Giá trị đặc trưng của file truy vấn (75 chiều): thô → điền thiếu → z-score → nhân trọng số**")
        tab = pd.DataFrame({"nhóm": [GRP_NAME[g] for g in eng.grp], "đặc trưng": eng.cols,
                            "giá trị thô": q["raw"], "sau điền thiếu": out["filled"],
                            "z-score": out["z"], "trọng số": eng.w, "z × trọng số": out["x"],
                            "dùng so sánh": np.where(eng.timbre, "✔", "")})
        gsel = st.multiselect("Lọc nhóm", list(GRP_NAME.values()), default=list(GRP_NAME.values()))
        st.dataframe(tab[tab["nhóm"].isin(gsel)], use_container_width=True, height=300, hide_index=True)

        st.markdown("**④ Tính độ tương đồng: cosine(a, b) = a·b / (‖a‖·‖b‖) trên 62 chiều âm sắc đã nhân trọng số**")
        a = out["x"][eng.timbre]
        rows = []
        for j, (_, r) in zip(out["top"], res.iterrows()):
            b = eng.X[j, eng.timbre]
            rows.append({"hạng": int(r.hang), "file": Path(r.file_path).name,
                         "a·b": float(a @ b), "‖a‖": float(np.linalg.norm(a)), "‖b‖": float(np.linalg.norm(b)),
                         "cosine": float(r.cosine),
                         **{f"cos {GRP_NAME[g]}": v for g, v in eng.group_similarity(out["x"], j).items()}})
        st.dataframe(pd.DataFrame(rows).round(4), use_container_width=True, hide_index=True)
        st.caption("Các cột 'cos <nhóm>' là cosine riêng từng nhóm đặc trưng — để thấy nhóm nào làm file giống/khác. "
                   "Nhóm Hoạ âm chỉ có 2 đặc trưng được dùng; Chroma chỉ để tham khảo (không vào điểm xếp hạng).")

        st.markdown("**⑤ So sánh 62 đặc trưng âm sắc: file truy vấn và top-1** (sau z-score × trọng số)")
        j1 = out["top"][0]
        fig, ax = plt.subplots(figsize=(11, 2.8))
        xs = np.arange(eng.timbre.sum())
        ax.bar(xs - .2, a, .4, label="truy vấn"); ax.bar(xs + .2, eng.X[j1, eng.timbre], .4, label="top-1")
        ax.set_xticks(xs); ax.set_xticklabels(np.array(eng.cols)[eng.timbre], rotation=90, fontsize=6)
        ax.legend(); fig.tight_layout(); st.pyplot(fig); plt.close(fig)

# =====================================================================  SƠ ĐỒ KHỐI
with tab_flow:
    st.subheader("Sơ đồ khối hệ thống")
    st.graphviz_chart("""
    digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#EAF1FB", fontname="Arial"];
      subgraph cluster_off { label="Giai đoạn xây dựng CSDL (chạy một lần)"; style=dashed;
        A [label="① Thu thập & chọn file\\n(01_catalog, 02_select)"];
        B [label="② Tiền xử lý\\n(03_preprocess)\\nWAV 44,1 kHz mono"];
        C [label="③ Trích 75 đặc trưng\\n(06_features)"];
        D [label="④ CSDL SQLite\\n(08_build_db)\\naudio_files · features · scaler_params", fillcolor="#FFF2CC"];
        A -> B -> C -> D; }
      subgraph cluster_on { label="Giai đoạn truy vấn (mỗi lần tìm)"; style=dashed;
        Q [label="⑤ File âm thanh mới\\n(tải lên)", fillcolor="#E2F0D9"];
        P [label="⑥ Tiền xử lý\\ncắt lặng, chuẩn hoá đỉnh"];
        E [label="⑦ Trích 75 đặc trưng\\n(cùng hàm extract)"];
        N [label="⑧ Chuẩn hoá z-score\\n+ trọng số nhóm"];
        S [label="⑨ Cosine với 500 vector\\nchọn bộ âm sắc 62 chiều"];
        R [label="⑩ Top-5 giảm dần\\n+ kết quả trung gian", fillcolor="#E2F0D9"];
        Q -> P -> E -> N -> S -> R; }
      D -> N [label="mean, std,\\ntrọng số", style=dashed];
      D -> S [label="500 vector", style=dashed]; }
    """)
    st.markdown("""
| Khối | Chức năng | Vào | Ra |
|---|---|---|---|
| ① Thu thập & chọn | Quét 9.749 file Philharmonia, lọc nốt đơn chơi bình thường, chọn 50 file/nhạc cụ theo ma trận cường độ × quãng | file MP3 gốc | `selected.csv` (500 file) |
| ② Tiền xử lý | MP3 → WAV mono 44,1 kHz, cắt lặng (−40 dB), chuẩn hoá đỉnh −1 dBFS | 500 MP3 | 500 WAV + `metadata.csv` |
| ③ Trích đặc trưng | 5 nhóm: thời gian (5), phổ (15), hoạ âm (3), MFCC (40), chroma (12) | WAV | vector 75 chiều/file |
| ④ CSDL SQLite | Lưu metadata, đặc trưng, tham số chuẩn hoá | CSV | `instruments.db` |
| ⑥ Tiền xử lý truy vấn | Giống ② để đặc trưng so sánh được | file bất kỳ | tín hiệu chuẩn |
| ⑦ Trích đặc trưng | Dùng đúng hàm của ③, không dùng nhãn | tín hiệu | vector 75 chiều |
| ⑧ Chuẩn hoá | Điền giá trị thiếu, z-score theo mean/std trong CSDL, nhân trọng số 1/√(số chiều nhóm) | vector thô | vector chuẩn hoá |
| ⑨ Tương đồng | Cosine trên bộ âm sắc (T + S + M + độ sáng + tỉ lệ hoạ âm lẻ/chẵn); bỏ cao độ vì không phân biệt nhạc cụ | vector truy vấn + 500 vector | 500 điểm cosine |
| ⑩ Xếp hạng | Sắp giảm dần, lấy 5 file đầu | điểm cosine | top-5 + bảng trung gian |
""")
    st.markdown("""**Quy trình:** (1) người dùng chọn/tải file → (2) tiền xử lý → (3) trích 75 đặc trưng → (4) chuẩn hoá bằng tham số
của CSDL → (5) tính cosine với từng file trong CSDL trên bộ đặc trưng âm sắc → (6) trả 5 file có cosine lớn nhất,
kèm các giá trị trung gian để kiểm tra.""")

# =====================================================================  ĐÁNH GIÁ
with tab_eval:
    st.subheader("Đánh giá: Precision@5 (leave-one-out)")
    st.write("Lần lượt dùng từng file trong CSDL làm truy vấn (bỏ chính nó), lấy 5 file giống nhất. "
             "**P@5 nhạc cụ** = tỉ lệ trong 5 file có cùng nhạc cụ; **P@5 hơi gỗ/đồng** = cùng nhóm.")
    loo = eng.leave_one_out_p5()
    c1, c2 = st.columns(2)
    c1.metric("P@5 theo nhạc cụ (trung bình)", f"{loo.P5_nhac_cu.mean():.3f}")
    c2.metric("P@5 theo nhóm hơi gỗ/đồng", f"{loo.P5_go_dong.mean():.3f}")
    per = loo.groupby(["family", "instrument"])[["P5_nhac_cu", "P5_go_dong"]].mean().reset_index()
    fig, ax = plt.subplots(figsize=(9, 3.2))
    x = np.arange(len(per))
    ax.bar(x - .2, per.P5_nhac_cu, .4, label="cùng nhạc cụ"); ax.bar(x + .2, per.P5_go_dong, .4, label="cùng nhóm")
    ax.set_xticks(x); ax.set_xticklabels(per.instrument, rotation=30); ax.set_ylim(0, 1.05); ax.legend()
    fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    st.dataframe(per.round(3), hide_index=True)
    st.caption("Lưu ý: CSDL có nhiều file cùng nhạc cụ + cùng nốt, nên điểm có thể cao hơn thực tế khi gặp nốt lạ. "
               "Xem thêm output/precision_at_5.csv (có bản loại các file cùng nhạc cụ + cùng nốt).")

# =====================================================================  CSDL
with tab_db:
    st.subheader("Cơ sở dữ liệu SQLite: output/instruments.db")
    st.markdown("Bảng `audio_files` (metadata) · `features` (75 đặc trưng/file) · `scaler_params` (mean, std, trọng số) · view `v_feature_summary`.")
    import sqlite3
    con = sqlite3.connect(OUT_DIR / "instruments.db")
    sql = st.text_area("Truy vấn SQL (chỉ đọc)", "SELECT * FROM v_feature_summary", height=100)
    if st.button("Chạy"):
        if sql.strip().lower().startswith("select"):
            try:
                st.dataframe(pd.read_sql(sql, con), use_container_width=True)
            except Exception as e:
                st.error(str(e))
        else:
            st.warning("Chỉ cho phép câu lệnh SELECT.")
    con.close()
