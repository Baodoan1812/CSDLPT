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

# =====================================================================  TÌM KIẾM
if True:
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

