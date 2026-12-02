# Uçtan Uca Ham I/Q ve Derin Öğrenme Tabanlı RF İzi Sınıflandırma (`deep-rf-fingerprinting`)

![Lisans: MIT](https://img.shields.io/badge/Lisans-MIT-blue.svg)
![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)
![Veri Standardı: SigMF & ORACLE](https://img.shields.io/badge/Veri-SigMF%20%7C%20ORACLE%20%7C%20ADS--B-009E73.svg)

Bu açık kaynak proje, aynı modülasyon şemasını (RRC şekillendirilmiş QPSK) ve aynı protokol başlığını kullanan **$K=8$ nominal özdeş SDR / kablosuz vericiyi** ham karmaşık tabanbant **I/Q (In-Phase / Quadrature)** örneklerinden tanıyan **Çift-Kollu 1B Artık Sinir Ağı (`RFResNet1D`)** mimarisini içerir.

---

## 1. Kritik Mühendislik Bulgusu: "CFO Kısayol Öğrenmesi" (Shortcut Learning) Tuzağı

Akademik literatürdeki birçok ham I/Q derin öğrenme çalışması, alıcıda taşıyıcı frekans kaymasını (CFO) telafi etmeden eğitim yapar. Bu durumda sinir ağı kalıcı donanım izini öğrenmek yerine en kolay öznitelik olan anlık kristal frekans kaymasını ($\Delta f_{\text{CFO}}$) ezberler; ancak ertesi gün ortam sıcaklığı değiştiğinde doğruluk tamamen çöker!

Bu projede tüm vericilerde ortak olan **16-sembollük standart protokol senkronizasyon başlığı** kullanılarak $\pi/2$ kadran belirsizliği olmadan **tam CFO ve başlangıç fazı telafisi** uygulanır. Böylece `RFResNet1D` yalnızca **kalıcı fiziksel RF kusurlarını** öğrenmeye zorlanır:

1. **I/Q Modülatör Genlik ve Faz Diklik Dengesizliği ($\epsilon, \Delta\phi$) & LO DC Sızıntısı ($d_I + j d_Q$):**
   $$y_I(t) = (1+\epsilon)x_I(t)\cos\frac{\Delta\phi}{2} - x_Q(t)\sin\frac{\Delta\phi}{2} + d_I$$
   $$y_Q(t) = (1-\epsilon)x_Q(t)\cos\frac{\Delta\phi}{2} - x_I(t)\sin\frac{\Delta\phi}{2} + d_Q$$
2. **Hafızalı Hammerstein Güç Yükselteci (Saleh AM/AM & AM/PM + Asimetrik Yan Lob):**
   $$z_{\text{PA}}[n] = A(|z[n]|)e^{j(\angle z[n] + \Phi(|z[n]|))} + \eta_{\text{mem}}\, z[n-1]|z[n-1]|^2$$
3. **Yerel Osilatör Faz Gürültüsü (Wiener Süreci).**

![Fiziksel Katman SDR Donanım Kusurları](figures/fig1_hardware_impairments_iq.png)

---

## 2. Çift-Kollu `RFResNet1D` Mimarisi

```mermaid
flowchart LR
    IQ["CFO & Faz Hizalı I/Q\n[B, 2, 256]"] --> P1["Fiziksel Önişlem Kanalları\n[I, Q, |z|, Re(z²), Im(z²)]"]
    IQ --> P2["Hann Pencereli FFT\nLog-PSD Yan Lob Spektrumu"]
    P1 --> R["3-Katmanlı 1D ResNet\n+ İstatistiksel Havuzlama (μ, σ)"]
    P2 --> S["Spektral 1D Evrişim Kolu\n(Asimetrik ACPR & Ayna İzi)"]
    R & S --> E["L2-Normalize 64-B\nRF Parmak İzi Gömme Uzayı"]
    E --> C["Kosinüs Ölçekli Sınıflandırıcı\n(8 SDR Vericisi)"]
```

---

## 3. Farklı Gün Osilatör Kayması (CFO Drift) Altında Deneysel Sonuçlar

| Alıcı SNR | Çift-Kollu `RFResNet1D` (CFO-Telafili) | Klasik HOS/PSD + RBF-SVM | Naif Ham-IQ Ağ (Sıcaklık/CFO Kaymasında Çöküş!) |
| :---: | :---: | :---: | :---: |
| **0 dB** | %22.62 | %13.50 | %17.50 |
| **5 dB** | %45.25 | %24.25 | %25.87 |
| **10 dB** | **%71.12** | %40.50 | %33.38 |
| **15 dB** | **%93.38** | %51.38 | %35.88 |
| **20 dB** | **%99.38** | %55.62 | %36.12 |
| **25 dB** | **%99.75** | %55.25 | %36.75 |

![SNR Doğruluk ve CFO Ablasyon Analizi](figures/fig2_snr_accuracy_ablation.png)

![Karmaşıklık Matrisi ve 64-B RF Parmak İzi Uzayı](figures/fig3_confusion_and_embeddings.png)

---

## 4. Açık Kaynak Veri Seti Desteği (`src/open_datasets.py`)

Proje kutudan çıktığı anda fizik tabanlı sentetik I/Q üreticisi ile çalışır ve otomatik olarak `data/sample_sigmf/` altında standart **SigMF (`.sigmf-data` + `.sigmf-meta`)** dosyaları oluşturur. Ayrıca harici açık kaynak veri setlerini doğrudan yüklemek için hazır bağdaştırıcılar içerir:
- **SigMF Standardı (`cf32_le`):** `load_sigmf_frames("path/to/recording")`
- **Genesys Lab ORACLE (USRP X310 Ham IQ):** `load_oracle_raw_iq_directory("path/to/oracle_bins")`

## Kurulum ve Çalıştırma

```bash
pip install -r requirements.txt
python run_experiment.py
```

## Lisans
Bu proje **MIT Lisansı** altında açık kaynaklıdır (`LICENSE`).
