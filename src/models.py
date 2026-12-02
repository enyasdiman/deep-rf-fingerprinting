"""
PyTorch Derin RF Parmak İzi Ağı: RFResNet1D (Zaman + Spektral Çift Kol)
=======================================================================
Ham I/Q zaman serisi [B, 2, L] ile normalize güç spektrumu/öz-ilinti bilgisini
birleştiren 1B Artık Evrişimli Sinir Ağı (1D Residual Network).
Hem sınıf olasılıklarını (logits) hem de L2-normalize 64-boyutlu RF İzi gömme
(embedding) vektörlerini üretir.
"""

from __future__ import annotations
from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock1D(nn.Module):
    """1B Evrişimli Artık Blok (Residual Block)."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 5, stride: int = 1) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, stride=1, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.gelu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.gelu(out + self.shortcut(x))


class RFResNet1D(nn.Module):
    """
    Çift Kollu (Dual-Stream) Ham I/Q + FFT Log-PSD Derin RF İzi Sınıflandırıcısı.
    - Kol 1: Ham I/Q + Anlık Zarf/Faz türevleri üzerinden 1D ResNet
    - Kol 2: FFT Log-Güç Spektrumu (Asimetrik PA bellek etkisini ve I/Q ayna frekansını yakalar!)
    """

    def __init__(self, num_classes: int = 8, embed_dim: int = 64) -> None:
        super().__init__()
        # Zaman kolu: Giriş kanalları = [I, Q, |z|, I^2-Q^2, 2*I*Q] -> 5 fiziksel kanal
        self.stem = nn.Sequential(
            nn.Conv1d(5, 32, kernel_size=7, stride=1, padding=3, bias=False),
            nn.BatchNorm1d(32),
            nn.GELU(),
        )
        self.layer1 = ResBlock1D(32, 48, kernel_size=5, stride=2)
        self.layer2 = ResBlock1D(48, 64, kernel_size=5, stride=2)
        self.layer3 = ResBlock1D(64, 96, kernel_size=3, stride=2)

        # Spektral kol: FFT log-genlik spektrumu üzerinde 1D evrişim
        self.spec_net = nn.Sequential(
            nn.Conv1d(1, 24, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(24),
            nn.GELU(),
            nn.Conv1d(24, 48, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(48),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(4),
        )

        # Zaman kolu için ortalama + standart sapma istatistiksel havuzlama (Statistical Pooling)
        fused_dim = 96 * 2 + 48 * 4
        self.embedding_head = nn.Sequential(
            nn.Linear(fused_dim, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, embed_dim),
        )
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, iq_tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Parametre:
            iq_tensor: [B, 2, L] (Kanal 0 = I, Kanal 1 = Q)
        Döndürür:
            logits: [B, num_classes]
            embedding: [B, embed_dim] (L2 normalize RF parmak izi vektörü)
        """
        i_ch = iq_tensor[:, 0:1, :]
        q_ch = iq_tensor[:, 1:2, :]
        env = torch.sqrt(i_ch ** 2 + q_ch ** 2 + 1e-8)
        # 2. derece dairesel olmayan terimler (I/Q dengesizliği ve DC sızıntısına doğrudan duyarlı!)
        re_z2 = i_ch ** 2 - q_ch ** 2
        im_z2 = 2.0 * i_ch * q_ch
        x_time = torch.cat([i_ch, q_ch, env, re_z2, im_z2], dim=1)

        h = self.stem(x_time)
        h = self.layer1(h)
        h = self.layer2(h)
        h = self.layer3(h)
        h_mean = h.mean(dim=-1)
        h_std = h.std(dim=-1)

        # Spektral kol: Karmaşık FFT -> fftshift -> log10(|Z(f)|^2)
        z_cplx = torch.complex(iq_tensor[:, 0, :], iq_tensor[:, 1, :])
        win = torch.hann_window(z_cplx.shape[-1], device=z_cplx.device)
        Z = torch.fft.fftshift(torch.fft.fft(z_cplx * win, dim=-1), dim=-1)
        log_psd = torch.log10((Z.real ** 2 + Z.imag ** 2) / z_cplx.shape[-1] + 1e-6).unsqueeze(1)
        s_feat = self.spec_net(log_psd).flatten(1)

        fused = torch.cat([h_mean, h_std, s_feat], dim=1)
        emb = F.normalize(self.embedding_head(fused), p=2, dim=-1)
        logits = self.classifier(emb * 8.0)  # Kosinüs ölçekli sınıflandırma başlığı
        return logits, emb
