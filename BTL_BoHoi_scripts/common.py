import re
import librosa

def parse_name(stem: str):
    """flute_As4_15_forte_normal -> dict. Trả None nếu tên không đúng mẫu."""
    parts = stem.split("_")
    if len(parts) < 5:
        return None
    inst, note, dur, dyn = parts[0].lower(), parts[1], parts[2], parts[3].lower()
    artic = "_".join(parts[4:]).lower()
    note_std = re.sub(r"^([A-Ga-g])s", r"\1#", note)          # As4 -> A#4
    try:
        midi = int(round(librosa.note_to_midi(note_std)))
        hz = round(float(librosa.midi_to_hz(midi)), 2)
    except Exception:
        midi, hz = None, None
    return dict(instrument=inst, pitch=note_std, midi=midi, pitch_hz=hz,
                duration_code=dur, dynamics=dyn, articulation=artic)


def attack_time(y, sr, hop=64, window_sec=0.5):
    """Thời gian tấn công (giây): năng lượng tăng từ 10% lên 90% đỉnh,
    chỉ xét `window_sec` giây đầu (để nốt crescendo không làm sai số đo),
    bước nhảy nhỏ (64 mẫu ≈ 1,5 ms ở 44,1 kHz) để đủ độ phân giải."""
    import numpy as np
    seg = y[: int(window_sec * sr)]
    rms = librosa.feature.rms(y=seg, frame_length=4 * hop, hop_length=hop, center=False)[0]
    if len(rms) == 0 or rms.max() <= 0:
        return 0.0
    start = int(np.argmax(rms >= 0.1 * rms.max()))
    peak = int(np.argmax(rms >= 0.9 * rms.max()))
    return max(peak - start, 0) * hop / sr
