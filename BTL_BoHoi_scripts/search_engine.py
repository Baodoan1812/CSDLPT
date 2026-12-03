"""PHASE 4 — Lõi tìm kiếm âm thanh tương đồng (dùng bởi app.py).

Quy trình truy vấn:
  1. preprocess : đọc file -> mono 44,1 kHz -> cắt lặng -> chuẩn hoá đỉnh (giống bước 03)
  2. extract    : trích 75 đặc trưng bằng đúng hàm extract() của bước 06 (không dùng nhãn)
  3. normalize  : điền giá trị thiếu, chuẩn hoá z-score bằng mean/std lưu trong CSDL
  4. weight     : nhân trọng số 1/sqrt(số chiều của nhóm)
  5. similarity : cosine trên bộ âm sắc (T+S+M+2 đặc trưng hoạ âm) so với 500 file trong CSDL
  6. top-k      : xếp giảm dần theo cosine
"""
import importlib.util
import sqlite3
import numpy as np, pandas as pd, librosa
from config import *

DB_PATH = OUT_DIR / "instruments.db"
_spec = importlib.util.spec_from_file_location("feat06", Path(__file__).with_name("06_features.py"))
_feat06 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_feat06)
extract = _feat06.extract


class SearchEngine:
    def __init__(self, db_path=DB_PATH):
        con = sqlite3.connect(db_path)
        self.meta = pd.read_sql("SELECT * FROM audio_files ORDER BY id", con)
        feat = pd.read_sql("SELECT * FROM features ORDER BY id", con)
        self.sc = pd.read_sql("SELECT * FROM scaler_params", con)
        con.close()
        self.cols = self.sc.feature.tolist()
        self.grp = self.sc.grp.to_numpy()
        self.mean = self.sc["mean"].to_numpy()
        self.std = self.sc["std"].to_numpy()
        self.w = self.sc.weight.to_numpy()
        self.fill = self.sc.fill_value.to_numpy()
        self.timbre = self.sc.in_timbre.to_numpy().astype(bool)
        self.raw = feat[self.cols].to_numpy()
        self.ids = feat.id.to_numpy()
        self.Z = (self.raw - self.mean) / self.std                   # đã chuẩn hoá
        self.X = self.Z * self.w                                      # đã nhân trọng số
        self._Xt = self.X[:, self.timbre]
        self._Xt_unit = self._Xt / np.linalg.norm(self._Xt, axis=1, keepdims=True)

    # ---- 1. tiền xử lý
    @staticmethod
    def preprocess(path):
        y, _ = librosa.load(path, sr=TARGET_SR, mono=True)
        y, _ = librosa.effects.trim(y, top_db=TRIM_TOP_DB)
        peak = np.abs(y).max()
        if peak > 0:
            y = y * (10 ** (PEAK_DBFS / 20) / peak)
        return y

    # ---- 2. trích đặc trưng (extract() nhận đường dẫn, nên ghi tạm WAV)
    def features_of(self, path):
        import tempfile, soundfile as sf, os
        y = self.preprocess(path)
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.close()
        try:
            sf.write(tmp.name, y, TARGET_SR, subtype="PCM_16")
            f = extract(tmp.name)
        finally:
            os.unlink(tmp.name)
        raw = np.array([f[c] for c in self.cols], dtype=float)
        return y, raw

    # ---- 3-6. chuẩn hoá, trọng số, cosine, top-k
    def search(self, raw, k=5, exclude_id=None):
        filled = np.where(np.isnan(raw), self.fill, raw)
        z = (filled - self.mean) / self.std
        x = z * self.w
        xt = x[self.timbre]
        sims = self._Xt_unit @ (xt / np.linalg.norm(xt))
        order = np.argsort(-sims)
        if exclude_id is not None:
            order = order[self.ids[order] != exclude_id]
        top = order[:k]
        res = self.meta.iloc[top].copy()
        res.insert(0, "hang", range(1, len(top) + 1))
        res["cosine"] = sims[top]
        return dict(filled=filled, z=z, x=x, sims=sims, top=top, result=res)

    def group_similarity(self, x, idx):
        """Cosine riêng từng nhóm đặc trưng giữa query và file idx (để giải thích kết quả)."""
        out = {}
        for g in "TSHMC":
            m = self.grp == g
            a, b = x[m], self.X[idx, m]
            out[g] = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        return out

    def leave_one_out_p5(self):
        """Precision@5 khi lần lượt dùng mỗi file trong CSDL làm truy vấn (bỏ chính nó)."""
        sim = self._Xt_unit @ self._Xt_unit.T
        np.fill_diagonal(sim, -np.inf)
        nn = np.argsort(-sim, axis=1)[:, :5]
        inst = self.meta.instrument.to_numpy()
        fam = self.meta.family.to_numpy()
        hit_i = (inst[nn] == inst[:, None])
        hit_f = (fam[nn] == fam[:, None])
        return pd.DataFrame({"instrument": inst, "family": fam,
                             "P5_nhac_cu": hit_i.mean(1), "P5_go_dong": hit_f.mean(1)})
