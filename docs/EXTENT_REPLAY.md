# Aynı aşamadaki bitişik SSD okumaları: ölçüm protokolü

Hedef: önbellek isabetlerini, aradaki boşlukları veya henüz gerekmeyen
aşamaları okumadan, aynı ağırlıkları daha az SSD isteğiyle getirmenin
değerini ölçmek. Üretim çalışma yolunu şimdilik değiştirmiyoruz.

Ölçümden önce sabitlenen karşılaştırma: [Mistral-7B uniform](KV_SHIFT.md)
ile aynı 64 konum ve aynı bellek bütçeleri; gerçek başarılı tekli O_DIRECT
SQE gönderimlerini kaydet. Her matrisin istekleri, baytları, isabetleri ve
bütün logitleri izsiz koşuyla eşleşmeli. Her fiziksel konumu v2 indeksine
bağla. Aşama, matris, pack, forward, atlanan chunk veya dosya boşluğunu
geçme. Geometri için 1/2/4 paket, maksimum 1 MiB. Bunlar uygulamanın
istekleri; NVMe denetleyicisinin fiziksel işlem sayısı değil.

İlk sıcak forward (grup 1) için tek ve en fazla dört paketli iki sıralı
fio replay: aynı **dosya, ofset sırası ve bayt kapsamı**, io_uring, direct,
QD1, bekleme taklidi yok. Sıra AB/BA/AB/BA, dört çift; A tek paket. B
en az üç çiftte daha hızlı ve çiftler arası medyan süre düşüşü ≥%10 ise
sınırlı native prototip için gerekçe vardır. Bu yalnız I/O deneyi; CRC,
GPU kopyası, GEMM, token/s veya üretimde hata geri alma sonucu değildir.

## RTX 4090 sonucu

Mistral-7B-v0.1 ve 224 projeksiyon; Ubuntu 24.04, Ryzen 7950X, Linux
6.11.0-28, Samsung 980 PRO 2 TB/ext4, RTX 4090, sürücü 580.178.04.
Tek istek, 64 prompt konumu (8×8); ilk grup W4, kalanlar W6. Native
4 GiB cgroup (swap yok), 2.560 MiB CUDA istemci sınırı, GPU/RAM ağırlık
önbelleği 256/1.280 MiB. Başlangıçta yalnız bu deneye ait model dosyaları
soğuk; canlı KV GPU'da. Özel köprü derlemesinde gerçek başarılı
`io_uring_submit` dönüşünden dosyanın cihazı/inode'u, ofseti ve boyutu
kaydedildi. Sadece tam tek-paket okumaları kabul edildi. Manifest,
SHA-256 ve indeks kontrolü sonrasında her okuma tek bir pakete eşlendi.
Her projeksiyonun isabetleri, sırası, baytları ve tüm 64×32.000 FP32 skor
izsiz koşuyla uyuştu; skor dosyası birebir aynı.

| Gerçek yürütmeden türetilen geometri | Bayt | Tek paket | En fazla iki | En fazla dört |
|---|---:|---:|---:|---:|
| İlk grup (soğuk) | 3.795.845.120 | 23.552 | 11.776 | 5.888 |
| Sonraki yedi grubun her biri | 4.048.015.360 | 25.311 | 12.656 | 6.328 |

Grupların birleşik aralıkları tekrar tekli paketlere açılarak tam dosya
sırası ve kapsama kontrol edildi. Aşağıdaki fio 3.36 koşuları bunların
**yalnız ilk sıcak grubunu** Linux'ta gerçekten okur. Dosyalar her kolda
açık tutulur; hesap araları, cold-start, H2D ve doğrulama maliyetleri yoktur.
Ön ısıtma yapılmadı; cihaz içi önbellek sıfırlanmadı. QD1, tüm istekler
tamamlandı; yazma, trim veya kısa okuma yok. Süre fio read.runtime'dır.

| Çift (çalışma sırası) | Tek paket (ms) | Dörde kadar (ms) | Süre düşüşü |
|---|---:|---:|---:|
| 1 (A/B) | 2.186 | 1.277 | %41,58 |
| 2 (B/A) | 1.685 | 1.289 | %23,50 |
| 3 (A/B) | 1.687 | 1.272 | %24,60 |
| 4 (B/A) | 1.685 | 1.273 | %24,45 |

**Karar: 4/4, çiftli medyan %24,53.** İlk çiftteki daha büyük farkı
çıkarmadık. Bu, native yol için deney yapmaya değer; modelin %24,53
hızlandığı, fiziksel NAND komutlarının dörtte bire indiği veya herhangi
bir rakibe üstünlük gösterildiği anlamına gelmez.

Sonraki sınama: sınırlı bir stage-içi direct okuyucu, en fazla dört
paket/1 MiB. Tek isteğin tamamı gönderilmeden önce bütçeye yazılmalı.
Tampon ve disk baytları (geçersiz residual'dan sonra grupta okunmuş
baytlar dahil) hesaba girmeli. Her paket CRC/codec'ten geçmeli; kısmi
sonuç yayımlanmamalı. Cache isabetleri ve diğer matris/aşamalar sınırdır.
Kısa okuma, geç residual bozulması, zorunlu base hatası, exact-budget ve
temiz çıktı eşliği geçmeden ve modelde ölçülmeden varsayılanı değiştirme.

## Tekrar ve deliller

Kaynak `83ce630`; sadece tanı kitaplığı `-DHARPQ_TRACE_PACK_SUBMITS=ON`.
Normal derleme bayrağı OFF ve bu sarmalayıcıyı içermez. Özel pack'ler ve
ham iz Git'te değil. Ubuntu'da aynı delillerle:

```sh
E=/home/ilkergalipatak/harpq-extents.OvDnT0
B=/home/ilkergalipatak/harpq-budget.Vff0L5
K=/home/ilkergalipatak/harpq-kvshift.5AnKxY
PY=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
LIB="$E/src/build/trace/native/cuda/libharpq_torch_projection.so"
cd "$E/verified"
export PYTHONPATH=src
"$PY" scripts/audit_extent_trace.py --budget "$B" --run "$B/extentTraceA" \
  --audit "$K/clean-audit.json" --library "$LIB" --out "$E/replay-new"
cmp "$E/replay/extent.json" "$E/replay-new/extent.json"
"$PY" scripts/audit_extent_fio.py --trace "$E/replay" --jobs "$E/fio" --output "$E/recheck.json"
# Yeniden gerçek SSD ölçümü (yeni ve henüz mevcut olmayan çıktı dizini):
sh scripts/replay_extent_fio.sh "$E/replay-new" "$E/fio-new"
"$PY" scripts/audit_extent_fio.py --trace "$E/replay-new" --jobs "$E/fio-new" --output "$E/fio-new.json"
```

Yeni bir GPU izi için [aynı 4 GiB systemd-run komutunu](KV_SHIFT.md)
`--kv-shift uniform`, yukarıdaki izli `LIB` ve yeni `--name` ile kullan.
Release, GCC/G++ 12, SM89, CUDA ve io_uring açık, `HARPQ_SCALE_TABLE=ON`.
İzli kitaplığın SHA-256'sı
`1bb62095ee2e14d7de1323bfbbe48a39f42b2179f90c28b3385b00780723d781`.
İz denetimi SHA-256 `4e366b4d8e41ac43218ff481e221fadea526c3ac2713376651696a1cf7fe2b48`,
fio denetimi `ad9d85b15a9f17606d3bf9b46f2ea82fc57354befcfb546d26de3ee4d3c5c27b`.
Temiz kaynak kopyasında iki iolog ve iki denetim dosyası bayt bayt
yeniden üretildi. Mac ve Ubuntu'da 338 Python testi, smoke ve iki golden
geçti. Linux CUDA/io_uring derlemesinde 30/30 native test geçti;
Mac'te yalnız CPU kapsamı doğrulandı, platform testleri açıkça atlandı.
