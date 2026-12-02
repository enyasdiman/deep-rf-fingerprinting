"""
Açık Kaynak RF Veri Seti Yükleyicileri (SigMF, ORACLE USRP X310, ADS-B Mode-S)
==============================================================================
Gerçek açık kaynak ham I/Q veri setlerini (Genesys Lab ORACLE, POWDER, ADS-B 1090 MHz
ve SigMF .sigmf-data/.sigmf-meta) doğrudan PyTorch eğitim hattına bağlar.
"""

from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, Any, List, Tuple
import numpy as np


def save_sigmf_frames(
    stem: Path,
    iq_frames: np.ndarray,
    labels: np.ndarray,
    class_names: List[str],
    sample_rate_hz: float = 20e6,
    center_freq_hz: float = 2.45e9,
) -> Tuple[Path, Path]:
    """[N, L] karmaşık I/Q çerçevelerini standart cf32_le SigMF formatında dışa aktarır."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    data_file = stem.with_suffix(".sigmf-data")
    meta_file = stem.with_suffix(".sigmf-meta")

    n_frames, frame_len = iq_frames.shape
    iq_frames.astype(np.complex64).reshape(-1).tofile(data_file)

    annotations = [
        {
            "core:sample_start": i * frame_len,
            "core:sample_count": frame_len,
            "core:label": class_names[int(labels[i])],
            "rff:emitter_id": int(labels[i]),
        }
        for i in range(n_frames)
    ]
    meta: Dict[str, Any] = {
        "global": {
            "core:datatype": "cf32_le",
            "core:sample_rate": float(sample_rate_hz),
            "core:version": "1.0.0",
            "core:description": "Open-Source Raw I/Q RF Fingerprinting Dataset (SigMF)",
            "core:license": "MIT",
        },
        "captures": [{"core:sample_start": 0, "core:frequency": float(center_freq_hz)}],
        "annotations": annotations,
    }
    with open(meta_file, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return data_file, meta_file


def load_sigmf_frames(stem: Path) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """SigMF (.sigmf-meta + .sigmf-data) veri setinden [N, L] karmaşık I/Q çerçevelerini okur."""
    stem = Path(stem)
    with open(stem.with_suffix(".sigmf-meta"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    raw = np.fromfile(stem.with_suffix(".sigmf-data"), dtype=np.complex64)
    frames, labels = [], []
    lbl_map: Dict[str, int] = {}
    for ann in meta["annotations"]:
        s = int(ann["core:sample_start"])
        c = int(ann["core:sample_count"])
        if "rff:emitter_id" in ann:
            lid = int(ann["rff:emitter_id"])
        else:
            name = str(ann.get("core:label", "tx0"))
            lid = lbl_map.setdefault(name, len(lbl_map))
        frames.append(raw[s : s + c])
        labels.append(lid)
    L = min(len(x) for x in frames)
    return np.stack([x[:L] for x in frames], axis=0), np.array(labels, dtype=np.int64), meta


def load_oracle_raw_iq_directory(
    dataset_dir: Path,
    frame_len: int = 256,
    max_frames_per_device: int = 1000,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Northeastern University Genesys Lab 'ORACLE' (USRP X310 Wi-Fi RF Fingerprinting)
    açık kaynak veri setindeki ham interleaved float32/complex64 (.sigmf-data / .bin)
    dosyalarını emiter klasör/dosya adına göre çerçeveleyip yükler.
    """
    dataset_dir = Path(dataset_dir)
    files = sorted(list(dataset_dir.glob("*.sigmf-data")) + list(dataset_dir.glob("*.bin")))
    if not files:
        raise FileNotFoundError(f"{dataset_dir} dizininde ORACLE .bin/.sigmf-data dosyası bulunamadı.")

    all_frames, all_labels, names = [], [], []
    for idx, fp in enumerate(files):
        raw = np.fromfile(fp, dtype=np.complex64)
        n_avail = min(len(raw) // frame_len, max_frames_per_device)
        if n_avail == 0:
            continue
        chunks = raw[: n_avail * frame_len].reshape(n_avail, frame_len)
        # Güç normalizasyonu
        pwr = np.sqrt(np.mean(np.abs(chunks) ** 2, axis=1, keepdims=True) + 1e-12)
        all_frames.append(chunks / pwr)
        all_labels.append(np.full(n_avail, idx, dtype=np.int64))
        names.append(fp.stem)

    return np.concatenate(all_frames, axis=0), np.concatenate(all_labels, axis=0), names
