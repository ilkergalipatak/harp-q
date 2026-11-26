# Mistral-7B: aynı geçmişte bir tokenın logiti neden sıçradı?

[İki istemli pilotta](PACKET_KERNEL_32.md) saptanan tek bir hataya yönelik
**sonradan seçilmiş tanı**. Yeni benchmark veya kalibrasyon kümesi değil.
Veritabanı isteminin 35 tokenı ve iki bütçenin ortak ilk beş çıktısı
sabit. Altıncı çıktı modele verilmez. Kontrast, bu 40. konumda
`logit[GroupLayout] − logit[yeni satır]`. Üretim paketleri değiştirilmez.

Dört ayrı FP32 hesapta aynı embedding, normlar, head, aktivasyon
aritmetiği ve nedensel maskeyle 32 katman ve 224 projeksiyon yürütülür.
Her kolun ilk harfi dikkat (128 matris), ikincisi MLP (96 matris):
`O` SHA-doğrulanmış özgün ağırlık, `Q` geniş-bütçe pilotunun o katman
ve geçmiş konum için gerçekten kullandığı paket hassasiyetidir. Dört kol
da teacher-forced; doğrulama için bir seferde yalnız bir yoğun projeksiyon
GPU'ya açılır. Zaman ve RAM/VRAM tüketimi üretim ölçümü değildir.

OO ve QQ, arşivlenmiş özgün/paketli skorlarla **40 konumun tamamında**
32.000 skor için `atol=rtol=0.002` ve birebir argmax sağlamalı. QO ve OQ
yalnızca bir aileyi değiştirir. Logit farkındaki etkiler:
dikkat = QO−OO; MLP = OQ−OO; etkileşim = QQ−QO−OQ+OO.
Tek konumdaki nedensel müdahaleden bütün modele, korpusa veya her W6
katmanına genelleme yapılmaz. Sonuç kötü de olsa dört kol korunur.

```sh
PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  OPENBLAS_NUM_THREADS=1 "$PY" scripts/mistral_spike.py \
  "$SUSTAINED_STUDY" "$MATCHED_PACKET_STUDY" "$ORIGINAL_PILOT" "$NEW_OUTPUT"
```

## Sonuç: bu konumda MLP kuantizasyonu hatayı tek başına üretti

| Dikkat / MLP | Seçilen ID | `GroupLayout` sırası | `GroupLayout` − yeni satır (logit) |
|---|---:|---:|---:|
| Özgün / özgün (OO) | 13 | 11.313 | −19,3222 |
| Kuantize / özgün (QO) | 13 | 12.028 | −17,6962 |
| Özgün / kuantize (OQ) | 21.984 | 1 | +1,7046 |
| Kuantize / kuantize (QQ) | 21.984 | 1 | +1,5000 |

Sabit 40 konumda OO ve QQ kendi arşiv referanslarıyla 40/40 argmax'ta
eşleşti; 1.280.000'er skorda en büyük mutlak fark 0,000186 / 0,0000239.
Özgün referanstaki sıra 11.314 iken kısa tekrarda 11.313; iki hesap
bit düzeyinde aynı değil. Kararın yönü ve iki uçtaki skor farkı korunuyor.
Dikkat ana etkisi +1,6260; MLP +21,0268; etkileşim −1,8306;
toplam +20,8222 logit. Dört gerçek skor dosyasından hash'ler, kontrastlar,
sıralar, iki kontrol ve etkiler bağımsız yeniden hesaplandı.

Bu sonuç 96 MLP projeksiyonunu **birlikte** sınar; hangi katmanın veya
gate/up/down matrisinin sorumlu olduğunu söylemez. Tokena özel yasak,
logit düzeltmesi ya da yeni varsayılan eklenmedi. Sonraki kalibrasyon
için önce örnek dışı metinlerde özgün modele göre bu tür büyük sıra
sapmalarının sıklığını ölç; müdahale seçimi ile son testi ayır.

Ubuntu 24.04.4 / RTX 4090, kaynak `142b693`, Mac ve Ubuntu'da
509 Python testi. Özel çıktı `harpq-mistral-spike.A8lI7e/study/summary.json`,
SHA-256: `82054e35ceee284fc0f175946203c0d6670f71cae5d2a9e5505c213bf8c75dd4`.
