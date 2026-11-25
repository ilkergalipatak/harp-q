# Mistral-7B: aynı gerçek okuma listesinde native / fio

**Ölçümden önce seçilen soru:** [sabitlenmiş W6 izinin](EXTENT_REPLAY.md)
ilk sıcak forward'ındaki 6.328 bitişik istek, üretimin seri CRC'li C++
okuyucusuyla en az salt okuma yapan fio'nun %75 hızında tamamlanıyor mu?
25.311 paketin toplamı 4.048.015.360 fiziksel bayt. Dosya, sıra, ofset ve
uzunluklar aynıdır; iki iz önceki deneyin SHA-256'larına, CRC ve mantıksal
uzunluklar Mistral'ın değişmez v2 indeksine bağlanır.

Ubuntu 24.04 / RTX 4090 / Samsung 980 PRO ext4. Geometri önceki tek istek,
8+8 konum prefill, W6 ve 256/1.280 MiB GPU/RAM önbelleğinden **türetilir**.
Bu replay yeni çıktı tokenı üretmez veya o önbellekleri yeniden kurmaz.
İki yol da io_uring, O_DIRECT, QD1. Native kolda dört CUDA-kayıtlı RAM
yuvası, gerçek `CudaDirectPackFile::ReadExtent`, mantıksal paket CRC32C
ve hazır yuva bırakma ölçülür. fio 3.36, salt okuma; karşılaştırma eksik
CRC'yi hız kazancı diye gizlemez. Fiziksel SHA doğrulaması, paralel
doğrulama, H2D, GEMV ve aradaki hesap beklemeleri bu deneyde yoktur.

Sıra native/fio, fio/native, native/fio, fio/native. Önden zamanlanan
ısınma yok; indeks/paket kimliği hazırlıkta doğrulanır, cihaz içi cache
temizlenmez. Tek istemci, dosyalar açık, native ilerleme duvar saati ve
fio read.runtime (ms). Native süreç blok sayacı her koşuda tam fiziksel
toplama eşit olmalı; fio kısa okuma, write, trim veya eksik I/O döndürürse
ölçüm geçersiz. **Dört çiftin her birinde** oran
`fio süresi / native süre ≥ 0,75` olmalı. Yalnız bu geometriye karar
verilir, başarısız koşu atılmaz, eşik veya varsayılan okuyucu değiştirilmez.

Sadece araştırma host'unda, GPU/disk boşken ve yeni çıkış diziniyle:

```sh
export PYTHON=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
bash scripts/extent_service.sh "$NEW_OUTPUT"
```
