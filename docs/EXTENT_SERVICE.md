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

## Ubuntu sonucu

Sabit protokol ve kaynak `64dc8cc`; Ubuntu `harpq-expert-source.xj8Q1m/service`.
GPU sürücüsü 580.178.04, Linux 6.11.0-28, Samsung 980 PRO 2 TB,
`/dev/nvme0n1p4` / ext4. CUDA 12.0, SM89, G++12; zamanlanan
yürütücü daha önceki SHA-sabit üretim kitaplığına dinamik bağlıdır.

| Çift (sıra) | Native + CRC (ms) | fio (ms) | Eşit baytta native / fio hızı |
|---|---:|---:|---:|
| 1 (native, fio) | 1.531,69 | 1.666 | %108,77 |
| 2 (fio, native) | 1.581,61 | 1.278 | %80,80 |
| 3 (native, fio) | 1.544,84 | 1.258 | %81,43 |
| 4 (fio, native) | 1.574,18 | 1.265 | %80,36 |

**Dört çift geçti; medyan %81,12.** İlk fio gözlemi yavaştı, dışlanmadı;
native'in genel olarak fio'dan hızlı olduğu sonucu çıkarılamaz. Native
fiziksel hız 2,56–2,64 GB/s (ondalık). Her seferinde 3.953.236.332 B
mantıksal içerik ve tam 4.048.015.360 B süreç blok okuması doğrulandı.
Zaman ölçümü dışında ilk paketin yalnız beklenen CRC'si değiştirilince
native program başarısız döndü ve ölçüm JSON'u üretmedi. Pack değişmedi.
Bu sonuç tüm istek boyutlarına, başka dosya sistemine, fiziksel SHA yoluna
veya bir modelin token/s hızına genellenemez.

`audit.json` SHA-256: `ce8ae2a85951cd47cd6cb44cf49d5e9dcad918fb4cb518dc69d985f7c6797cf0`.
Yürütülen plan: `2ce7eeb04e82165b5d34363ba6c24beb0cb6a8e61c1133edf62c4a5b4e1242cc`.
Ham süreler ve sekiz sonuç dosyasının özetleri aynı denetim kaydındadır.
