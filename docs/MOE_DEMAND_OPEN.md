# MoE: uzman açılırken kullanılmayan hassasiyet katmanları okunuyor mu?

[Önceki yönlendirme deneyi](MIXTRAL_EXPERT_TRAFFIC.md) gerçek GPU'da yalnız
seçilen uzmanları hesapladı. Ancak seçilmiş bir uzmanın paketleri açılırken
bütün hassasiyet katmanları SHA-256 için taranıyordu. İki canlı uzmanlık LRU'dan
çıkan bir uzman tekrar seçilirse tarama da tekrarlanabiliyordu. Bu deney
yalnız o maliyeti hedefler; router'ı veya kuantizeri değiştirmez.

Çevrimdışı hazırlık, dışarıdan sabitlenmiş blok makbuzuyla attention ve
sekiz uzmanı doğrular; **tam tarama bu aşamada gereklidir**. Dokuz v2
grubun fiziksel paket özetleri hazırlanır ve bunların ayrı ayrı SHA-256'ları
tek bir küçük kataloğa bağlanır. Çalışan modele **güvenilen katalog SHA'sı**
verilir; doğru özet, denetlenecek dosyadan çıkarılıp güvenilir sayılmaz.
Başlangıçta yalnız dizin ve gerekli paylaşılan değerler, sonra seçilen
grubun manifest/index/tablosu okunur. Native okuyucu, istenen hizalı
paketin padding dahil SHA'sını GPU'ya göndermeden önce doğrular. Kullanılmayan
üst katmanlar için dosya mevcutluğu/boyutu kontrolü payload taraması değildir.
Paket biçimi ve varsayılan yürütme yolu değişmemiştir.

## Önceden tanımlanan işlev deneyi

Mevcut **sentetik**, hidden=256, 8 uzmanlı blokta aynı üç prefill ve bir decode
pozisyonu, W2/W4/W6/W8. Eski stage-source çıktıları, bağımsız yoğun kuantize
referans ve özgün sentetik ağırlıklarla yeniden denetlenir. Yeni iki kol aynı
native kitaplığı, extent okuma yolunu, GPU'da aktif KV'yi ve sıfır ağırlık
önbelleğini kullanır. Yalnız açılışta bütün pack'i tarama ile erişilen
fiziksel paketi doğrulama seçenekleri farklıdır.

- Her kolun hidden, router, top-2, key, value dosyaları tüm prefix'lerde
  önceki yönlendirmeli native çıktıyla bayt düzeyinde eşleşmeli.
- Pozitif kontrolde her grup için her açılıştaki tam tarama, manifest
  boyutlarından çıkarılan 64 KiB'lık ofset ve uzunluklarla eşleşmeli.
  Talep yolunda senkron pack okuması sıfır olmalı; güvenilen tablonun
  okunduğu da doğrulanmalı. Asenkron inference okumaları ve H2D kendi
  sayaçlarından ayrıca kontrol edilir. Bunlar fiziksel NAND sayacı değildir.
- Negatif kontrollerde yalnız uzman 2 diskte bulunur. İstenen ilk residual
  yoksa W8 isteği sağlam W2'ye düşmeli; base eksikse hiç sonuç dönmemeli.
  W8 paketinde yalnız CRC dışındaki hizalama dolgusu bozuksa W2 çalışmalı,
  W8 isteği sağlam W6 ile bit düzeyinde aynı olmalı.

GPU kitaplığı ve makbuzlar önceki [MoE deneyi](MIXTRAL_EXPERT_TRAFFIC.md)
ile [Mistral doğrulama deneyinden](CONFIRM_EIGHT.md) gelir. Tekrar için:

```bash
export PYTHON=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
F=/home/ilkergalipatak/harpq-moe-control.3hxD6h/integrated-fixture
T=/home/ilkergalipatak/harpq-native-extent.psIVkZ/src/build/tr/native/cuda/libharpq_torch_projection.so
L=/home/ilkergalipatak/harpq-authclock.wDE0M9/helper/native/cuda/libharpq_torch_projection.so
bash scripts/moe_open_fixture.sh "$F" "$T" "$L" YENI_MUTLAK_DIZIN
```

Bu tanılama hız benchmarkı değildir: `strace` duvar süresini değiştirir,
her koşudan önce sayfa cache'i düşürülmez. Küçük sentetik bloğun dosya
çağrıları tam eğitilmiş Mixtral-8x7B'nin kalitesi veya gecikmesi değildir.

## RTX 4090 sonucu

İki kol da W2/W4/W6/W8'i tamamladı; daha önce bağımsız yoğun referansla
denetlenen stage-source yoluyla **20/20 çıktı dosyası birebir aynıydı**.
Dört attention ve 21 uzman açılışı gerçekleşti. 3 ve 5 numaralı uzmanlar
hiç seçilmedi; 0 numaralı uzman LRU'dan çıkışlar dahil 7 kez açıldı.

| Dört prefix toplamı | Açılışta tam SHA | Erişimde paket SHA |
|---|---:|---:|
| Senkron pack `pread64` sayısı / bayt | 284 / 12.877.824 | 0 / 0 |
| Fiziksel özet tablosu okuması (B) | 0 | 31.052 |
| İleri hesap için hizalı ağırlık okuması (B) | 8.577.024 | 8.577.024 |
| Native ağırlık H2D (B) | 6.383.928 | 6.383.928 |

Her iki kolda da native sayaç 630 paket isteği bildirdi; manifest/index
ve ortak metadata okumaları yukarıdaki tablo-okuma satırına dahil değildir.
**Sıfıra inen şey tüm model I/O'su değil, açılıştaki pack taramasıdır.**
Aynı GPU'daki özel negatif kopyalarda yalnız uzman 2 mevcuttu. İlk residual
yokken W8 isteği W2 ile birebir eşleşti (stop=1); base yokken hiç sonuç
dönmedi. W8 fiziksel dolgusunda tek bit bozukken W2 etkilenmedi; W8 isteği
W6 ile birebir eşleşti (stop=2). Kaynak paket değiştirilmedi.

Ubuntu 24.04.4/ext4, sürücü 580.178.04, CUDA toolkit 12.0.140, SM89,
G++ 12, Torch 2.7.1+cu126, FP32; süre kıyası yok. Kaynak `7d6392f`;
kanıt `/home/ilkergalipatak/harpq-confirm8.CatXKn/moe-proof`.
`audit.json`: `a178598b081f1bb14fc40f539d6ce8bf8a703dab00f46df297365b493c6f9453`;
`negative/report.json`: `264c2772f7011a28becad0e391a2cd810e9b7786ee01187b6c46ac5cc29c84fe`.

### Gerçek blok için yalnız boyut hesabı

[Sabit checkpoint geometrisinde](MIXTRAL_CHECKPOINT_BLOCK.md), aynı v2
yerleşimi attention için 320 paket / 45.875.200 B, tek uzmanın üç matrisi
için 1.152 paket / 191.365.120 B üretir (tüm dört aşama). Tablo başına
44 + 32 × paket sayısı olduğundan bunların doğrulama tabloları sırasıyla
10.284 ve 36.908 B olur. **Bu bir formül sonucudur, gerçek checkpoint I/O
ölçümü değildir.** Tabloda özet bulmak ağırlık okumak değildir; seçilen
uzmanın W4 payload'ı yine yüklenmelidir. Doğal yönlendirme, tekrar açılma
sıklığı ve sonuç kalitesi ancak eğitilmiş ağırlıklarla sınanabilir.
