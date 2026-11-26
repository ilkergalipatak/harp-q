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
