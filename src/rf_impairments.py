"""
Fizik Tabanlı RF Verici Donanım Kusuru (Hardware Impairments) Simülatörü
========================================================================
Nominal olarak aynı QPSK/OFDM yonga setine sahip K = 8 farklı SDR / kablosuz vericinin
üretim toleranslarından kaynaklanan fiziksel katman RF izini (RF Fingerprint) modeller:

1. I/Q Genlik ve Diklik Faz Dengesizliği (Gain & Quadrature Phase Imbalance)
2. Doğru Akım Kayması (LO Leakage / DC Offset)
3. Yerel Osilatör Faz Gürültüsü (Colored 1/f^2 Wiener Phase Noise)
4. Güç Yükselteci Doğrusal Olmama (Saleh AM/AM & AM/PM + Hafızalı Filtre Etkisi)
5. Taşıyıcı Frekans Kayması (CFO - Carrier Frequency Offset) ve Kör CFO Telafisi
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple
import numpy as np
from scipy import signal


@dataclass(frozen=True)
class SDRTransmitterProfile:
    """Tek bir SDR / RF verici kartının kalıcı fiziksel donanım kusur parametreleri."""
    name: str
    iq_gain_eps: float        # I/Q kazanç dengesizliği [-0.08, +0.08]
    iq_phase_deg: float       # I/Q faz diklik hatası [derece]
    dc_i: float               # I kolu DC sızıntısı (LO leakage)
    dc_q: float               # Q kolu DC sızıntısı
    saleh_alpha_a: float      # PA AM/AM doğrusal kazanç
    saleh_beta_a: float       # PA AM/AM sıkıştırma (doyum) katsayısı
    saleh_alpha_phi: float    # PA AM/PM faz bükülmesi [rad]
    saleh_beta_phi: float     # PA AM/PM doyum katsayısı
    pa_mem_tap: float         # Hammerstein PA 1-gecikmeli bellek katsayısı (asimetrik spektral yan lob!)
    pn_std_rad: float         # Faz gürültüsü adım sapması [rad/örnek]
    cfo_norm_mean: float      # Ortalama normalize CFO (f_cfo / fs)


SDR_EMITTER_PROFILES: List[SDRTransmitterProfile] = [
    SDRTransmitterProfile("SDR-01 (USRP-A1)",  0.018,  1.2,  0.015, -0.010, 2.02, 0.72, 0.28, 0.70,  0.06, 0.004,  0.0021),
    SDRTransmitterProfile("SDR-02 (USRP-A2)", -0.028, -1.9, -0.018,  0.014, 2.10, 0.96, 0.48, 0.90, -0.08, 0.005, -0.0016),
    SDRTransmitterProfile("SDR-03 (Pluto-B1)", 0.048,  3.4,  0.032,  0.024, 2.22, 1.32, 0.85, 1.15,  0.14, 0.009,  0.0044),
    SDRTransmitterProfile("SDR-04 (Pluto-B2)",-0.052,  2.7, -0.026, -0.030, 2.18, 1.20, 0.72, 1.05, -0.12, 0.008, -0.0038),
    SDRTransmitterProfile("SDR-05 (Blade-C1)", 0.034, -3.1,  0.010, -0.028, 2.28, 1.48, 1.05, 1.30,  0.17, 0.006,  0.0012),
    SDRTransmitterProfile("SDR-06 (Blade-C2)",-0.015,  4.0, -0.035,  0.009, 2.06, 0.84, 0.36, 0.80,  0.03, 0.011, -0.0029),
    SDRTransmitterProfile("SDR-07 (Lime-D1)",  0.064, -2.4,  0.028,  0.034, 2.34, 1.62, 1.24, 1.42, -0.19, 0.007,  0.0033),
    SDRTransmitterProfile("SDR-08 (Lime-D2)", -0.042, -4.3,  0.008, -0.038, 2.15, 1.12, 0.64, 0.98,  0.11, 0.012, -0.0047),
]


def rrc_filter_taps(sps: int = 4, beta: float = 0.35, span: int = 8) -> np.ndarray:
    """Kök Yükseltilmiş Kosinüs (Root-Raised Cosine) darbe şekillendirme filtresi."""
    n = np.arange(-span * sps // 2, span * sps // 2 + 1, dtype=np.float64)
    t = n / sps
    h = np.zeros_like(t)
    for idx, ti in enumerate(t):
        if abs(ti) < 1e-12:
            h[idx] = 1.0 - beta + 4.0 * beta / np.pi
        elif abs(abs(ti) - 1.0 / (4.0 * beta)) < 1e-12:
            h[idx] = (beta / np.sqrt(2.0)) * (
                (1.0 + 2.0 / np.pi) * np.sin(np.pi / (4.0 * beta))
                + (1.0 - 2.0 / np.pi) * np.cos(np.pi / (4.0 * beta))
            )
        else:
            num = np.sin(np.pi * ti * (1.0 - beta)) + 4.0 * beta * ti * np.cos(np.pi * ti * (1.0 + beta))
            den = np.pi * ti * (1.0 - (4.0 * beta * ti) ** 2)
            h[idx] = num / den
    return h / np.sqrt(np.sum(h ** 2))


RRC_TAPS = rrc_filter_taps(sps=4, beta=0.35, span=8)
# Tüm vericilerde ORTAK standart protokol senkronizasyon başlığı (16 sembol = 64 örnek)
BARKER16_SYNC = np.array(
    [1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1, 1, -1, -1], dtype=np.float64
) * (1.0 + 1.0j) / np.sqrt(2.0)


def sync_header_cfo_and_phase_compensate(rx_iq: np.ndarray, clean_sync_ref: np.ndarray) -> np.ndarray:
    """
    Standart Protokol Önsözü (Sync Header) Tabanlı CFO ve Mutlak Faz Telafisi:
    Gerçek alıcılarda (802.11, Taktik QPSK, ADS-B) tüm vericiler paketin başında aynı
    standart senkronizasyon dizisini gönderir. Bu dizi ile CFO ve kanal başlangıç fazı
    pi/2 belirsizliği OLMADAN giderilir; böylece derin ağ günübirlik kristal kaymasını (CFO)
    ezberlemek yerine kalıcı PA, I/Q dengesizliği ve LO sızıntısı izini öğrenir!
    """
    L_sync = len(clean_sync_ref)
    prod = rx_iq[:L_sync] * np.conj(clean_sync_ref)
    # İki yarı arasındaki faz farkından kaba/ince CFO kestirimi
    half = L_sync // 2
    r_half = np.vdot(prod[:half], prod[half:])
    f_est = np.angle(r_half) / (2.0 * np.pi * half)

    n = np.arange(len(rx_iq), dtype=np.float64)
    z_derot = rx_iq * np.exp(-1j * 2.0 * np.pi * f_est * n)

    # Mutlak başlangıç fazı hizalaması (0..2pi tam çözünürlük, pi/2 belirsizliği yok!)
    phi_0_est = np.angle(np.vdot(clean_sync_ref, z_derot[:L_sync]))
    z_aligned = z_derot * np.exp(-1j * phi_0_est)
    return z_aligned.astype(np.complex64)


def generate_sdr_iq_frame(
    profile: SDRTransmitterProfile,
    frame_len: int,
    snr_db: float,
    rng: np.random.Generator,
    compensate_cfo: bool = True,
    cfo_drift_override: float | None = None,
) -> np.ndarray:
    """
    16-sembol ortak protokol başlığı + rastgele QPSK yük (payload) sembolleri üzerinden
    fiziksel RF verici kusurlarından geçirilmiş [frame_len] karmaşık I/Q çerçevesi üretir.
    """
    sps = 4
    n_syms = frame_len // sps + 12
    n_payload = n_syms - len(BARKER16_SYNC) - 6
    pre_pad = (rng.choice([-1.0, 1.0], size=6) + 1j * rng.choice([-1.0, 1.0], size=6)) / np.sqrt(2.0)
    pay_syms = (rng.choice([-1.0, 1.0], size=n_payload) + 1j * rng.choice([-1.0, 1.0], size=n_payload)) / np.sqrt(2.0)
    syms = np.concatenate([pre_pad, BARKER16_SYNC, pay_syms])

    # Yukarı örnekleme + RRC filtreleme
    up = np.zeros(n_syms * sps, dtype=np.complex128)
    up[::sps] = syms
    bb = signal.lfilter(RRC_TAPS, [1.0], up)
    start = 24
    x = bb[start : start + frame_len]
    norm_factor = np.sqrt(np.mean(np.abs(x) ** 2) + 1e-12)
    x = x / norm_factor
    clean_sync_ref = x[: len(BARKER16_SYNC) * sps]

    # Küçük çerçeveler arası termal varyasyon (%2)
    eps = profile.iq_gain_eps * (1.0 + rng.normal(0.0, 0.02))
    dphi = np.deg2rad(profile.iq_phase_deg * (1.0 + rng.normal(0.0, 0.02)))

    # 1) I/Q Modülatör Dengesizliği + LO DC Sızıntısı
    xi = np.real(x)
    xq = np.imag(x)
    yi = (1.0 + eps) * xi * np.cos(dphi / 2.0) - xq * np.sin(dphi / 2.0) + profile.dc_i
    yq = (1.0 - eps) * xq * np.cos(dphi / 2.0) - xi * np.sin(dphi / 2.0) + profile.dc_q
    z_iq = yi + 1j * yq

    # 2) Hammerstein Hafızalı Güç Yükselteci (Saleh AM/AM & AM/PM + Asimetrik Bellek Filtresi)
    r = np.abs(z_iq)
    psi = np.angle(z_iq)
    am_am = (profile.saleh_alpha_a * r) / (1.0 + profile.saleh_beta_a * (r ** 2))
    am_pm = (profile.saleh_alpha_phi * (r ** 2)) / (1.0 + profile.saleh_beta_phi * (r ** 2))
    z_nl = am_am * np.exp(1j * (psi + am_pm))
    # Hafıza etkisi: asimetrik spektral regrowth oluşturur!
    mem = profile.pa_mem_tap
    z_pa = z_nl + mem * np.concatenate([[0.0 + 0.0j], z_nl[:-1] * (np.abs(z_nl[:-1]) ** 2)])

    # 3) LO Faz Gürültüsü + Taşıyıcı Frekans Kayması (CFO) + Rastgele Başlangıç Fazı
    phi_pn = np.cumsum(rng.normal(0.0, profile.pn_std_rad, size=frame_len))
    cfo_val = (
        cfo_drift_override
        if cfo_drift_override is not None
        else profile.cfo_norm_mean + rng.normal(0.0, 1.5e-4)
    )
    n = np.arange(frame_len, dtype=np.float64)
    phi_0 = rng.uniform(-np.pi, np.pi)
    s_tx = z_pa * np.exp(1j * (2.0 * np.pi * cfo_val * n + phi_pn + phi_0))

    # Birim güce normalize et
    s_tx = s_tx / np.sqrt(np.mean(np.abs(s_tx) ** 2) + 1e-12)

    # 4) AWGN Kanalı
    snr_lin = 10.0 ** (snr_db / 10.0)
    n_std = np.sqrt(1.0 / (2.0 * snr_lin))
    rx = s_tx + rng.normal(0.0, n_std, size=frame_len) + 1j * rng.normal(0.0, n_std, size=frame_len)
    rx = rx / np.sqrt(np.mean(np.abs(rx) ** 2) + 1e-12)

    if compensate_cfo:
        return sync_header_cfo_and_phase_compensate(rx, clean_sync_ref)
    return rx.astype(np.complex64)
