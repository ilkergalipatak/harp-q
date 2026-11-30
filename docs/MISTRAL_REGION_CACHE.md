# SSD'de bitişik bölge, RAM'de sınırlı kalıcılık, GPU'da seçili sayfa

**Ön kayıt.** [Dört satırlık Mistral-7B-v0.1 blok 2 deneyinin](MISTRAL_DETACHED_PAGES.md)
değişmemiş dosyası, gerçek W4 girdileri, gate ve kalite seçimi. Aynı 14 MiB
up residual'inde, token başına 924 seçili sayfa. Yeni dil kalitesi testi değil.
4 ve 10 MiB **kalıcı sayfa verisi** bütçeleri; üç yol da aynı belleği ayırır.
Ek ortak 1 MiB hizalı okuma tamponu, 3.609375 MiB pinned H2D tamponu, katalog,
küçük metadata ve geçici indeks/kopyalar ayrıca vardır. Bunlar tüm süreç/GPU
limitleri değildir. Ardışık 16 sayfa bir SSD bölgesi (64 KiB); bitişik bölge
istekleri en çok 1 MiB'lik O_DIRECT çağrısında birleştirilir.

- **Tarama:** her konumda bu residual dosyasının tamamını sıralı oku.
- **Sıralı + RAM:** ilk konumun en fazla seçili sayfasını kapsayan tek bitişik
  bandı seç (eşitlikte düşük ofset). İlk okumadan sonra bu bandı RAM'de tut;
  her sonraki konumda kalan dosyayı sıralı oku. Gelecek konumlar bilinmez.
- **Talep + RAM:** aynı bant; yalnız en az bir seçili sayfası olan ve RAM'de
  olmayan bölgelere git. Bant içinde eksik bölge ancak talep geldiğinde yüklenir.

Her pencere/tekrarda RAM durumu sıfırlanır. Hiçbir dosya baytı kullanımdan önce
güvenilir sayılmaz. Önceden okunmuş fakat henüz kullanılmamış komşu sayfa bile
ilk GPU aktarımından önce parent, SHA-256 ve CRC32C denetiminden geçer.
Değişmez, özel RAM kopyasında kalıp daha önce doğrulanmış sayfa tekrar kullanılabilir.
Üç yol aynı 924 sayfayı GPU'ya gönderir. Model düzeyi SSD isteği yoktur.

Önce arşivli 2 × 64 × 64 sayfa seçiminde konum sırasıyla fatura; sonra iki
panelde 0,8,…,56 numaralı pencerelerin **48..63 konumları**. Gerçek gizli
girdilerle batch 1 gate, fiziksel okuma, pinned H2D, W4/W6 up, W6 down.
Her pencere ve bütçede üç kolun altı sırası. Saat gate girişinden down çıkışının
tamamlanmasına kadar; tüm decoder, TTFT veya serbest üretim değil. İlk konum
ayrı; sıcak konumlar 49..63. İki panelde ayrı: sıcak ortalama süre taramadan
en az %10, eşit-RAM sıralı kontrolden en az %5 daha düşük; sıcak p95 her
iki kontrolün en çok 1,05 katı ve dosya baytı / seçili H2D baytı en çok 1,2.
Klasik cache-miss okuma büyütmesi (okunan / RAM'de olmayan talep) ayrıca
bildirilecek. Referans: aynı tek-konum seçimiyle yoğun kuantize hesabın down
çıkışı; atol 2e-5, rtol 2e-4, konum başına göreli L2 ≤2e-4. Kapılar iki
bütçe ve iki panelde geçmeden varsayılan yol veya aile değişikliği yok.

## GPU 0 sonucu

WSL2 Ubuntu, ext4, RTX 4090, sürücü 610.88, PyTorch 2.7.1/CUDA 12.6.
Her yola ölçüme dahil olmayan bir ısınma konumu verildi; zamanlanan her
pencerenin başında RAM bandı boştu. Batch 1. Toplam 9.216 fiziksel ölçüm;
256 farklı konumda seçili sayfalar ve FFN çıktısı yoğun tanıkla birebir
eşleşti. Aşağıdakiler sıcak 15 konumda **ortalama / p95**, ms:

| Panel | RAM bandı | Tam tarama | Sıralı + RAM | Talep + RAM |
|---|---:|---:|---:|---:|
| WikiText | 4 MiB | 12,12 / 13,90 | 9,47 / 11,80 | 10,61 / 13,11 |
| WikiText | 10 MiB | 11,41 / 12,71 | 5,84 / 7,12 | 6,39 / 8,04 |
| Shakespeare | 4 MiB | 12,20 / 13,98 | 9,31 / 11,33 | 10,36 / 12,58 |
| Shakespeare | 10 MiB | 11,62 / 13,44 | 5,76 / 6,98 | 6,35 / 7,66 |

İlk konumda talep yolu 12,95–13,55 ms, sıralı + RAM 12,24–12,62 ms.
10 MiB'de talep yolu gerçekten biraz daha az dosya baytı istedi (seçili
H2D'ye oranı 1,01, sıralı + RAM'de 1,11). Yine de sıcak istek başına
daha çok çağrı yaptı: WikiText'te 7,5 yerine sıralı yolda 4. RAM isabeti
panellere göre %78–82. Sadece RAM'de olmayan talebe göre dosya büyütmesi
4,61 ve 5,71; **1,01 klasik miss amplification değildir**. 4 MiB'de
H2D'ye oran bile 2,57–2,61. Her panel ve bütçede talep/sıralı süre
oranının pencere-bootstrap %95 aralığı bütünüyle 1'in üzerinde. 8.192
konumluk bağımsız iz faturası da SSD başvurularını sayar; süre ölçmez.
Sonuç: RAM'de tutmak yararlı; boş bölgeleri atlamak bu yerleşimde eşit
RAM'li sıralı yolu yenmedi. Sıralı + RAM karşılaştırmasını koru.

WSL: `launch_qregion.py PARENT STUDY LEAF PACKS LAYOUT CRC`. Mac ve
WSL'de `PYTHONPATH=src:scripts python scripts/audit_qregion.py ROOT`
komutuna sırasıyla şu dört işçi SHA-256 değerini ekle:

```text
b3869b1bf6eda0883334b17378ecea1cd07655518f97e91adc1852379def607d
2bfa11ba45f53ee0a874df19172579b695981367484a8a825d24b9b0b1b84041
aceb80a144d515bbceb398b0290d2e8fed070bae389a02ee47451eae37fcea78
dc1fac79253f89a302b159b1fdcb673dd2a85073bec55ca539f874c14879f85c
```

İki denetimde de sonuç SHA-256:
`e7f76a926ee258d89fa1b8eec3626890a825ed2ccb5542c4e5e312d847ffe702`.
