# İlk yönlendirmeye kadar hiçbir uzman paketi açmamak

Sekiz uzmanlı kontrollü blokta **aynı 24 ağırlık matrisini** iki farklı
şekilde yerleştirdik. Tek ortak v2 paketi, ilk sonuç için gerekmeyen altı
uzmanın alanlarını da bütünlük kontrolünden geçirir. Yeni yolda başlangıçta
sadece SHA-256'sı sabitlenmiş küçük katalog okunur. Gerçek yönlendirici bir
uzmana en az bir satır verdiğinde onun bağımsız v2 dizini açılır. O uzmanın
mevcut pack dosyaları **tamamen** SHA ile, çalıştırılan paketler ayrıca CRC32C
ile denetlenir. Ağırlık hassasiyeti, hesap ve aktarım yolu değişmez.

**Kapsam:** [önceki kontrollü top-2 Mixtral bloğu](MOE_ROUTING_PILOT.md);
eğitilmiş Mistral FFN ağırlıkları, sabitlenmiş yapay gate, batch=1, tek token,
W6. Eğitilmiş Mixtral çıktısı, metin üretimi, hız veya kalite iyileşmesi değil.
Ubuntu 24.04.4, RTX 4090, driver 580.178.04, PyTorch 2.7.1+cu126, native
Release sm89 (CUDA toolkit 12.0.140), Samsung 980 PRO/ext4. TF32 kapalı;
GPU/RAM ağırlık saklama bütçesi sıfır, süreç RAM/VRAM tavanı yok.

## Aynı veriyle soğuk karşılaştırma

İki düzende dört aşamanın toplam pack boyutu **1.530.920.960 B**.
Her aşamada sekiz dosyanın ardışık baytlarının SHA-256'sı tek dosyanın
SHA-256'sıyla eşleşti; matris katalogları da eşleşti. Her kolda yeni süreç,
yalnız deneye ait dosyalarda `POSIX_FADV_DONTNEED` ve `mincore` ile
**bütün** sayfaların yerleşik olmadığı doğrulandı (tek paket 374.851,
uzman bazlı 374.873 sayfa; 4 KiB). Ağırlıklar için ısınma yok. Router ve
girdi hazırken, uzman oturumunu açmadan hemen önce Linux
`/proc/self/io:read_bytes` üzerinden ölçüm başlar. Bunlar süreç blok
baytlarıdır; SSD'nin fiziksel flash veya NAND sayacı değildir.

| Gerçek koşu sırası | Oturum kurulumu (B) | İlk W6 sonucu dahil toplam (B) | Aynı girdide ikinci geçiş (B) |
|---|---:|---:|---:|
| Tek paket A | 1.535.389.696 | 1.822.437.376 | 287.047.680 |
| Uzman bazlı A | 4.096 | 670.920.704 | 287.047.680 |
| Uzman bazlı B | 4.096 | 670.920.704 | 287.047.680 |
| Tek paket B | 1.535.389.696 | 1.822.437.376 | 287.047.680 |

Her iki çiftte ilk sonuç için **%63,19 daha az** süreç blok okuması;
önceden konan iki çiftte de ≥%50 eşiği geçti. Uzman bazlı yol, seçilen
iki uzmanın SHA taramasını **ileri geçişe erteler**: salt kurulumu
kıyaslamak yanıltıcıdır. Her kolda asıl hesap için aynı 287.047.680 B
doğrudan ağırlık okundu, GPU'ya 280.790.784 B taşındı. İki düzenin ve
iki geçişin çıktıları önceki yoğun referansla kontrol edilen W6 dosyasıyla
bit düzeyinde aynı. Bu sayı **model yükleme süresi, TTFT veya token/s** değil.

## Seçilmeyen uzman nasıl dışlandı?

- Sekiz dizin mevcutken ayrı bir soğuk süreçte `strace -f -yy` ile bütün
  open/openat/openat2 çağrıları izlendi. Router hazır işaretinden önce
  hiçbir uzman dizinine erişim girişimi görülmedi. Sonra yalnız 2 ve 6
  numaralı uzmanlarda manifest, index, boş boot ve dört aşama dosyasının
  başarılı açıldığı doğrulandı. Özgün global model yolu açılmadı.
- Sadece bu iki uzmanın dizinlerinin bulunduğu ayrı bir kopya da aynı
  çıktıyı verdi. Tam sekiz uzmanlı sette dört prefix, karışık seçim,
  tüm uzmanları kapsayan sekiz satır ve 8+1 satır sınırı dahil yedi
  senaryo önceki bağımsız yoğun oracle ile tekrar karşılaştırıldı.
- Özel hata kopyalarında eksik base reddedildi. Seçili uzmanın **istenmeyen**
  W8 dosyasında tek bayt değiştirilince W2 çağrısı bile SHA hatasıyla
  durdu. İsteğe bağlı ilk residual tümüyle eksikse W8 isteği W2'ye
  döndü; çıktı doğrudan W2 ile bit düzeyinde aynıydı.

**Sınır:** Aynı anda en fazla iki native uzman oturumu tutulur (LRU).
Bir uzman çıkarılıp tekrar seçilirse yeniden doğrulanır. Router sürekli
uzman değiştirirse SHA maliyeti tekrarlanabilir. Bu çalışma o maliyeti
gizlemez veya gerçek bir modeldeki seçim dağılımı hakkında çıkarım yapmaz.
Global v2 okuyucu değişmedi; uzman düzeni için çevrimdışı hazırlık gerekir.

## Tekrar

Kaynak `88adce2`, Ubuntu çalışma kökü `/home/ilkergalipatak/harpq-lazy.6CbcVf`.
Paket hazırlama aracı `scripts/prepare_expert_set.py`; tek-paket kontrolü
için `--flat-control`. İki araç da yeni çıktı ister, asıl paketleri değiştirmez.
Temiz kaynakla mevcut kanıtı yeniden puanlamak için:

```sh
E=/home/ilkergalipatak/harpq-lazy.6CbcVf
O=/home/ilkergalipatak/harpq-routed.hJqL1W/repeat
PY=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
LIB=/home/ilkergalipatak/harpq-stageio.TTTuRI/src/build/cuda/native/cuda/libharpq_torch_projection.so
cd "$E/verified"
PYTHONPATH=src "$PY" scripts/compare_expert_layouts.py audit --flat "$E/flat" \
  --packages "$E/packages" --library "$LIB" --prior "$O" --out "$E/matched"
PYTHONPATH=src "$PY" scripts/check_lazy_experts.py audit --packages "$E/packages" \
  --library "$LIB" --prior "$O" --out "$E/pair" --trace "$E/first.trace"
```

Eşleştirilmiş bayt raporu SHA-256: `07bc00bf5aba9828fd076dbc628234bdc82166cb70829a3ec3904b4329df3b6c`.
İz ve çıktı raporu: `2c78f7ec6be6632abac66355e815fcb82c7e0f3ca70d9c3483152aa955c701ee`.
Sonraki gerçek model kapısı: [Mixtral ilk blok, tek shard](LARGE_MODEL_PILOT.md).
