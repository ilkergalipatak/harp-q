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
