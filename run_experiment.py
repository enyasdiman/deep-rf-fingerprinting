"""
Uçtan Uca Ham I/Q ve Derin Öğrenme Tabanlı RF İzi Sınıflandırma (RFResNet1D)
===========================================================================
1. 8 nominal özdeş SDR vericisi için fizik tabanlı I/Q veri üretimi + SigMF testi
2. Kritik Mühendislik Analizi (CFO Kestirme Kısayolu / Shortcut Learning Ablasyonu):
   - CFO telafisi YAPILMADAN eğitilen ağ yüksek doğruluk gösterse de ertesi gün
     sıcaklık kaynaklı küçük bir osilatör kaymasında (CFO drift) çöker!
   - Kör CFO telafisi (4. kuvvet Kay kestiricisi) ile eğitilen RFResNet1D ise
     gerçek PA doğrusal olmaması, I/Q dengesizliği ve bellek izini öğrenir ve
     CFO sürüklenmesine karşı tam bağışıklık kazanır!
3. -10 dB ... +25 dB SNR başarım eğrisi, Karmaşıklık Matrisi ve 2B PCA Gömme Kümesi
"""

from __future__ import annotations
import sys
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from rf_impairments import SDR_EMITTER_PROFILES, generate_sdr_iq_frame
from open_datasets import save_sigmf_frames, load_sigmf_frames
from models import RFResNet1D

FRAME_LEN = 256


def build_iq_dataset(
    n_per_tx: int,
    snr_list: List[float],
    seed: int,
    compensate_cfo: bool = True,
    cfo_drift_test: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """[N, 2, L] float32 PyTorch uyumlu I/Q tensörü ve etiket dizisi oluşturur."""
    rng = np.random.default_rng(seed)
    total = len(SDR_EMITTER_PROFILES) * n_per_tx
    X = np.zeros((total, 2, FRAME_LEN), dtype=np.float32)
    y = np.zeros(total, dtype=np.int64)

    idx = 0
    for tx_id, prof in enumerate(SDR_EMITTER_PROFILES):
        for k in range(n_per_tx):
            snr = float(snr_list[k % len(snr_list)])
            # Farklı gün sıcaklık testi: CFO tamamen rastgele yeni bir bölgeye kayar!
            drift = float(rng.uniform(-0.006, 0.006)) if cfo_drift_test else None
            iq = generate_sdr_iq_frame(
                prof,
                frame_len=FRAME_LEN,
                snr_db=snr,
                rng=rng,
                compensate_cfo=compensate_cfo,
                cfo_drift_override=drift,
            )
            X[idx, 0, :] = np.real(iq)
            X[idx, 1, :] = np.imag(iq)
            y[idx] = tx_id
            idx += 1
    return X, y


def extract_classical_iq_stats(X: np.ndarray) -> np.ndarray:
    """Karşılaştırma (baseline) için klasik el yapımı I/Q istatistiksel öznitelikler."""
    z = X[:, 0, :] + 1j * X[:, 1, :]
    i_c, q_c = X[:, 0, :], X[:, 1, :]
    env = np.abs(z)
    # I/Q güç oranı, I-Q çapraz ilintisi, dairesellik, zarf çarpıklık/basıklık, PSD asimetrisi
    p_ratio = np.mean(i_c ** 2, axis=1) / (np.mean(q_c ** 2, axis=1) + 1e-9)
    iq_corr = np.mean(i_c * q_c, axis=1)
    non_circ_re = np.real(np.mean(z ** 2, axis=1))
    non_circ_im = np.imag(np.mean(z ** 2, axis=1))
    dc_i = np.mean(i_c, axis=1)
    dc_q = np.mean(q_c, axis=1)
    env_std = np.std(env, axis=1)
    env_m4 = np.mean((env - np.mean(env, axis=1, keepdims=True)) ** 4, axis=1)

    Z_fft = np.abs(np.fft.fftshift(np.fft.fft(z, axis=1), axes=1)) ** 2
    lower_sb = np.sum(Z_fft[:, 20:95], axis=1)
    upper_sb = np.sum(Z_fft[:, 161:236], axis=1)
    sb_asym = np.log10((upper_sb + 1e-9) / (lower_sb + 1e-9))
    inband = np.sum(Z_fft[:, 96:160], axis=1) + 1e-9
    acpr = np.log10((lower_sb + upper_sb + 1e-9) / inband)

    return np.column_stack(
        [p_ratio, iq_corr, non_circ_re, non_circ_im, dc_i, dc_q, env_std, env_m4, sb_asym, acpr]
    )


def train_rf_resnet(
    X_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = 18,
    batch_size: int = 64,
    seed: int = 42,
) -> RFResNet1D:
    """RFResNet1D modelini eğitir."""
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RFResNet1D(num_classes=len(SDR_EMITTER_PROFILES), embed_dim=64).to(device)

    ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for _ in range(epochs):
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits, _ = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
        scheduler.step()

    model.eval()
    return model


@torch.no_grad()
def predict_resnet(model: RFResNet1D, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    device = next(model.parameters()).device
    bx = torch.from_numpy(X).to(device)
    logits, emb = model(bx)
    preds = logits.argmax(dim=-1).cpu().numpy()
    return preds, emb.cpu().numpy()


def main() -> Dict[str, float]:
    fig_dir = ROOT / "figures"
    sigmf_dir = ROOT / "data" / "sample_sigmf"
    fig_dir.mkdir(parents=True, exist_ok=True)
    sigmf_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "figure.dpi": 160})

    # 1) SigMF Açık Kaynak Veri Seti Dışa Aktarım ve Geri Okuma Doğrulaması
    X_demo, y_demo = build_iq_dataset(n_per_tx=10, snr_list=[20.0], seed=11, compensate_cfo=True)
    demo_cplx = (X_demo[:, 0, :] + 1j * X_demo[:, 1, :]).astype(np.complex64)
    stem = sigmf_dir / "sdr_8tx_rff_frames"
    save_sigmf_frames(stem, demo_cplx, y_demo, [p.name for p in SDR_EMITTER_PROFILES])
    loaded_iq, loaded_y, meta = load_sigmf_frames(stem)
    assert loaded_iq.shape == demo_cplx.shape and np.array_equal(loaded_y, y_demo)
    print(f"[OK] SigMF açık kaynak I/Q çerçeveleri doğrulandı: {loaded_iq.shape}, merkez={meta['captures'][0]['core:frequency']/1e9:.2f} GHz")

    # 2) Eğitim Kümeleri: (A) Kör CFO Telafili Gerçek RF İzi, (B) Naif Ham CFO'lu (Shortcut Tuzaklı!)
    train_snrs = [-5.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0]
    print("[EĞİTİM] CFO-Telafili RFResNet1D ve Naif Model eğitiliyor...")
    X_tr_comp, y_tr_comp = build_iq_dataset(n_per_tx=300, snr_list=train_snrs, seed=2026, compensate_cfo=True)
    model_comp = train_rf_resnet(X_tr_comp, y_tr_comp, epochs=18, seed=42)

    X_tr_naive, y_tr_naive = build_iq_dataset(n_per_tx=300, snr_list=train_snrs, seed=2026, compensate_cfo=False)
    model_naive = train_rf_resnet(X_tr_naive, y_tr_naive, epochs=18, seed=42)

    # Klasik İstatistiksel SVM Sınıflandırıcı
    svm_clf = make_pipeline(StandardScaler(), SVC(C=8.0, gamma="scale", random_state=42))
    svm_clf.fit(extract_classical_iq_stats(X_tr_comp), y_tr_comp)

    # 3) SNR Taraması + Farklı Gün CFO Sürüklenme (Drift) Testi!
    eval_snrs = [-10, -5, 0, 5, 10, 15, 20, 25]
    acc_resnet_stable, acc_svm_stable, acc_naive_drift = [], [], []
    cm_15db = None
    emb_15db, y_15db = None, None

    print("\n--- 8 SDR Vericisi İçin Derin RF İzi Başarım Tablosu (Farklı Gün Sıcaklık/CFO Drift Altında) ---")
    print(f"{'SNR (dB)':>8} | {'RFResNet1D (CFO-Telafili)':>26} | {'Klasik HOS/PSD SVM':>20} | {'Naif Ağ (CFO Drift Çöküşü!)':>28}")
    print("-" * 92)

    for snr in eval_snrs:
        # Gerçekçi saha testi: Vericilerin kristal osilatörleri ertesi gün sıcaklıkla kaymıştır (cfo_drift_test=True)!
        X_te_comp, y_te = build_iq_dataset(
            n_per_tx=100, snr_list=[float(snr)], seed=7000 + snr, compensate_cfo=True, cfo_drift_test=True
        )
        X_te_naive, y_te_n = build_iq_dataset(
            n_per_tx=100, snr_list=[float(snr)], seed=7000 + snr, compensate_cfo=False, cfo_drift_test=True
        )

        preds_res, emb = predict_resnet(model_comp, X_te_comp)
        preds_svm = svm_clf.predict(extract_classical_iq_stats(X_te_comp))
        preds_naive, _ = predict_resnet(model_naive, X_te_naive)

        a_res = accuracy_score(y_te, preds_res) * 100.0
        a_svm = accuracy_score(y_te, preds_svm) * 100.0
        a_naive = accuracy_score(y_te_n, preds_naive) * 100.0

        acc_resnet_stable.append(a_res)
        acc_svm_stable.append(a_svm)
        acc_naive_drift.append(a_naive)

        if snr == 15:
            cm_15db = confusion_matrix(y_te, preds_res)
            emb_15db, y_15db = emb, y_te

        print(f"{snr:8d} | {a_res:25.2f}% | {a_svm:19.2f}% | {a_naive:27.2f}%")

    # =========================================================================
    # ŞEKİL 1: Donanım Kusurları (Takımyıldız Bükülmesi, Saleh AM/AM, Asimetrik PSD)
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.6))
    rng_v = np.random.default_rng(99)
    colors = plt.cm.tab10(np.linspace(0, 0.85, len(SDR_EMITTER_PROFILES)))

    # a) SDR-01 (Temiz USRP) vs SDR-07 (Yüksek PA + I/Q Kusurlu Lime) QPSK Takımyıldızı
    for idx_show, col, lbl in [(0, "#0072B2", "SDR-01 (Düşük Kusurlu USRP)"), (6, "#D55E00", "SDR-07 (Yüksek PA + I/Q Kusurlu)")]:
        iq_long = generate_sdr_iq_frame(SDR_EMITTER_PROFILES[idx_show], 1024, snr_db=28.0, rng=rng_v, compensate_cfo=True)
        syms_sampled = iq_long[::4]
        axes[0].scatter(np.real(syms_sampled), np.imag(syms_sampled), s=14, alpha=0.65, color=col, label=lbl)
    axes[0].axhline(0, color="gray", lw=0.7, alpha=0.5)
    axes[0].axvline(0, color="gray", lw=0.7, alpha=0.5)
    axes[0].set_title("a) RRC Örneklenmiş I/Q Takımyıldız Çarpılması")
    axes[0].set_xlabel("Eş-Fazlı Bileşen (I)")
    axes[0].set_ylabel("Diklik Bileşeni (Q)")
    axes[0].legend(fontsize=8.3, loc="upper right")
    axes[0].grid(True, alpha=0.3)

    # b) 8 Vericinin Saleh PA AM/AM Sıkıştırma Eğrileri
    r_in = np.linspace(0, 1.4, 200)
    for i, prof in enumerate(SDR_EMITTER_PROFILES):
        am_out = (prof.saleh_alpha_a * r_in) / (1.0 + prof.saleh_beta_a * r_in ** 2)
        axes[1].plot(r_in, am_out, lw=1.7, color=colors[i], label=prof.name.split()[0])
    axes[1].set_title("b) 8 SDR Vericisinin Saleh PA AM/AM Eğrileri")
    axes[1].set_xlabel("Normalize Giriş Genliği |x|")
    axes[1].set_ylabel("PA Çıkış Genliği A(|x|)")
    axes[1].legend(fontsize=7.8, ncol=2, loc="lower right")
    axes[1].grid(True, alpha=0.3)

    # c) Asimetrik Spektral Yan Lob Büyümesi (Hammerstein PA Bellek Etkisi)
    for idx_show, col in [(0, "#0072B2"), (2, "#009E73"), (6, "#D55E00")]:
        prof = SDR_EMITTER_PROFILES[idx_show]
        iq_sp = generate_sdr_iq_frame(prof, 4096, snr_db=32.0, rng=rng_v, compensate_cfo=True)
        f_ax = np.linspace(-0.5, 0.5, 512)
        win = np.hanning(512)
        psd_acc = np.zeros(512)
        for st in range(0, 4096 - 512, 256):
            psd_acc += np.abs(np.fft.fftshift(np.fft.fft(iq_sp[st : st + 512] * win))) ** 2
        psd_db = 10.0 * np.log10(psd_acc / np.max(psd_acc) + 1e-8)
        axes[2].plot(f_ax, psd_db, lw=1.6, color=col, label=prof.name)
    axes[2].set_title("c) Güç Spektral Yoğunluğu & Asimetrik Yan Loblar")
    axes[2].set_xlabel("Normalize Frekans f / fs")
    axes[2].set_ylabel("Normalize PSD [dB]")
    axes[2].set_ylim(-48, 2)
    axes[2].legend(fontsize=8.0, loc="lower center")
    axes[2].grid(True, alpha=0.3)

    fig.suptitle("Fiziksel Katman SDR Verici Donanım Kusurları (I/Q Dengesizliği, Saleh PA ve Bellek Etkisi)", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_hardware_impairments_iq.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # ŞEKİL 2: SNR vs Doğruluk + CFO Shortcut Ablasyon Analizi
    # =========================================================================
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    ax.plot(eval_snrs, acc_resnet_stable, "o-", lw=2.5, color="#0072B2", label="Çift-Kollu RFResNet1D (Kör CFO Telafili - Önerilen)")
    ax.plot(eval_snrs, acc_svm_stable, "s--", lw=2.0, color="#009E73", label="Klasik İstatistiksel HOS/PSD + RBF-SVM")
    ax.plot(eval_snrs, acc_naive_drift, "v:", lw=2.2, color="#D55E00", label="Naif Ham-IQ Ağ (Sıcaklık/CFO Kayması Altında Çöküş!)")
    ax.axhline(100.0 / len(SDR_EMITTER_PROFILES), color="gray", ls="-.", lw=1.2, label="Rastgele Tahmin (%12.5)")
    ax.set_title("Farklı Gün Osilatör Kayması (CFO Drift) Altında 8-Verici RF İzi Tanıma Başarımı")
    ax.set_xlabel("Alıcı SNR Seviyesi [dB]")
    ax.set_ylabel("Doğru Verici Tanıma Oranı [%]")
    ax.set_ylim(5, 103)
    ax.grid(True, alpha=0.35)
    ax.legend(loc="center right", fontsize=8.8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_snr_accuracy_ablation.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # ŞEKİL 3: Karmaşıklık Matrisi + 64-B Derin RF Parmak İzi PCA Kümelemesi (15 dB)
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.2))
    short_names = [f"SDR-0{i+1}" for i in range(len(SDR_EMITTER_PROFILES))]
    cm_pct = cm_15db.astype(float) / cm_15db.sum(axis=1, keepdims=True) * 100.0
    im = ax1.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
    ax1.set_xticks(range(8), short_names, rotation=30, ha="right")
    ax1.set_yticks(range(8), short_names)
    ax1.set_xlabel("Tahmin Edilen SDR Vericisi")
    ax1.set_ylabel("Gerçek SDR Vericisi")
    ax1.set_title("a) RFResNet1D Karmaşıklık Matrisi [%] (SNR = 15 dB)")
    for r in range(8):
        for c in range(8):
            v = cm_pct[r, c]
            if v >= 1.0:
                ax1.text(c, r, f"{v:.0f}", ha="center", va="center", color="white" if v > 55 else "#111827", fontsize=8, fontweight="bold")
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    pca = PCA(n_components=2, random_state=42)
    emb_2d = pca.fit_transform(emb_15db)
    for tx_id, prof in enumerate(SDR_EMITTER_PROFILES):
        m = y_15db == tx_id
        ax2.scatter(emb_2d[m, 0], emb_2d[m, 1], s=22, alpha=0.75, color=colors[tx_id], label=prof.name)
    ax2.set_title("b) Öğrenilen 64-B RF Parmak İzi Uzayı (2B PCA İzdüşümü, 15 dB)")
    ax2.set_xlabel(f"Temel Bileşen 1 (%{pca.explained_variance_ratio_[0]*100:.1f} varyans)")
    ax2.set_ylabel(f"Temel Bileşen 2 (%{pca.explained_variance_ratio_[1]*100:.1f} varyans)")
    ax2.legend(fontsize=7.8, ncol=2, loc="best")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_confusion_and_embeddings.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    return {
        "resnet_10db": acc_resnet_stable[eval_snrs.index(10)],
        "resnet_20db": acc_resnet_stable[eval_snrs.index(20)],
        "naive_drift_20db": acc_naive_drift[eval_snrs.index(20)],
    }


if __name__ == "__main__":
    res = main()
    print("\n[ÖZET SONUÇ]", res)
