# Dört satırlık W6 sayfası: aynı bayta daha çok işe yarayan yük

Ön kayıt: Mistral-7B-v0.1, blok 2. Önceki iki deneyin pencereleri de
hariç, yeni 32 eğitim + 64 WikiText + 64 Shakespeare penceresi. Öğrenilmiş
satır sırası değişmez. W4 gate² tek seçim kuralıdır. 32 bileşenli tahminci
ve testten öğrenilmiş katsayı kullanılmaz.

W4 base ve ilk residual eksiksiz önce gelir. Yalnız up'ın W6 residual'i
için dört satırın ham 2-bit kodları tam 4096 B. Sayfanın içinden çıkarılan
doğrulama bilgisi silinmez: ayrı, dışarıdan SHA-256'sı sabit katalog matris
adı, sıra, şekil, aşama, sayfa sırası, her 128 satırın **doğrulanmış**
W4 parent SHA-256'sı, sayfa SHA-256 ve CRC32C ile bağlanır. Eksik isteğe
bağlı sayfa W4'te kalır; bozuk sayfa veya yanlış parent kabul edilmez.
Deneysel HQLF0001 yalnız bir ek paket dosyasıdır; mevcut HQRA değişmez.

924 sayfa/konum; katalog ilk konumda aynı bütçeden alınırsa 891. Kontrol:
aynı geometrinin eğitim hatasından seçilen sabit 924 sayfası, önceki
geometrinin gate ile seçilen 924 iki-satırlı sayfası, dört satırlı oracle.
Her yeni panelde sıcak aday: gizli hata kazanımı ≥%50, sabitten ≥10 yüzde
puan daha iyi, iki-satırlı gate'i geçmeli; down'da ≥%30 ve sabitten iyi.
İlk konum ayrı. İki panel geçerse küçük fiziksel geri oynatma: her panelin
0,8,…,56 numaralı pencerelerinin son konumu. Tam tahmin dosyası veya W6
up açılmadan, yalnız seçilen gerçek sayfaları doğrula, GPU'ya aktar ve
W4 parent ile hesapla. Sonucu yoğun kuantize tanıkla karşılaştır. Bu,
tam model NLL/hız ölçümü veya 924 adet I/O'nun ucuz olduğu iddiası değil.
Canlı tek-konumun seçtiği sayfa kümesi yoğun tanığın aynı konumuyla
birebir eşleşmeli; down çıkışında `atol=2e-5, rtol=2e-4` ve her konumda
göreli L2 ≤2e-4. Eşleşmezse fiziksel geçiş başarılı sayılmaz.

Fiziksel geçişten sonraki I/O kontrolü: aynı 16 konum ve aynı faydalı
sayfalar. Tek işçide bitişik aralıklar, aynı baytları en çok 16 eşzamanlı
`preadv` ile alan kalıcı işçiler ve 14.680.064 B residual dosyasını bir
kez sıralı okuyup seçilenleri ayıklayan kontrol. Tüm kollarda seçilen
924 sayfanın parent/SHA/CRC doğrulaması saatin içinde. Panel başına
üç kolun birer ısınması, konum başına altı farklı sıra. Ön kayıt:
paralel kolun medyanı seriden ≥%20 düşük, tam okumadan en çok %5 yüksek
olmalı; iki panel de geçmeli. Bu CPU/dosya saati GPU H2D veya FFN süresi
değildir. O_DIRECT guest sayfa önbelleğini atlar; NVMe/Windows önbelleğinin
soğuk olduğu ileri sürülmez.

## Sonuç ve karar

**Blok kalite kapısı ve seçili dosyadan GPU'ya doğruluk kapısı geçti.
I/O gecikmesi kapısı geçmedi.** Bu nedenle sayfa düzenini bir araştırma
adayı olarak koruyoruz; tam modelin varsayılan yolunu değiştirmiyoruz.
NVIDIA GeForce RTX 4090 GPU 0, Windows 610.88, WSL2 Ubuntu ext4,
Torch 2.7.1+cu126, TF32 kapalı. 4 GiB host cgroup, sıfır swap; toplam
VRAM sınırı iddiası yok. İki mevcut Mistral shard'ı doğrulandı, yenisi
indirilmedi. Her değerlendirme panelinde 64 bağımsız pencere × 64 nedensel
girdi; W4 bağlamı 18 doğrulanmış projeksiyondan geçti. Tek seçici ve
fiziksel geometri sonuçlar görülmeden sabitlendi.

| Geri alınan W4→W6 up hata enerjisi | WikiText-test | Shakespeare |
|---|---:|---:|
| Eski iki-satırlı gate, aynı bayt | %45,65 | %46,63 |
| Dört-satırlı sabit / canlı gate / oracle | %39,01 / **%56,74** / %72,16 | %38,22 / **%57,42** / %72,57 |
| Katalog ilk konuma fatura edildiğinde canlı gate | %55,66 | %56,36 |
| Down sonrası sabit / canlı gate | %38,10 / **%56,40** | %37,51 / **%57,16** |

Gizli hatada dinamik−statik farkın eşlenmiş %95 pencere-bootstrap aralığı:
WikiText +17,38…+18,09, Shakespeare +18,91…+19,54 yüzde puan (10.000 örnek,
tohum 620374). Referans W4 gate, herkeste W6 up ve aynı W6 down'dır;
BF16 eşliği, model perplexity veya serbest üretim ölçülmedi.

132.692 B katalog (ilk erişimde 33 hizalı sayfa) + 3.584 adet 4 KiB sayfa.
Katalog üreticisi üç aşamanın her çerçevesini orijinal öğrenilmiş HQRA
manifestine göre doğruladı. Talep işçisi W4 parent zincirini yeniden kurdu;
tam W6 up dosyasını, checkpoint'i veya yoğun referans cevabını göremedi.
16 tek-konumun **her birinde** canlı hesaplanan 924 sayfa kimliği daha önce
mühürlenmiş seçimle eşleşti. Sadece 3.784.704 B stage-2 kodu O_DIRECT ile
hizalı pinned RAM'e okundu; SHA/CRC ve parent denetimi bitince aynı
3.784.704 B GPU'ya taşındı. W6 satırları GPU'da W4'ten açıldı, diğer
kanallar W4 kaldı. Yoğun tanığa göre en büyük mutlak down farkı
4,66×10⁻⁸, en büyük göreli L2 9,06×10⁻⁷. Bu sayılar W4/gate/down
kuruluşunu, indeks ve KV belleğini içeren toplam istemci maliyeti değildir.

| Eşlenmiş I/O kontrolü: medyan / p95, ms | WikiText | Shakespeare |
|---|---:|---:|
| Seçili sayfalar, seri | 88,72 / 95,81 | 86,58 / 98,67 |
| Seçili sayfalar, en çok 16 paralel okuma | 27,90 / 31,31 | 27,41 / 30,81 |
| Tam **tek up residual dosyası**, sıralı oku ve ayıkla | **5,58 / 6,13** | **5,70 / 6,25** |

Eşit çıktı için 3.784.704 B yerine 14.680.064 B okuyan kontrol daha
hızlı. Yani guest doğrudan dosya baytında **%74,22 tasarruf** var,
donanım SSD sayaçları ya da model gecikmesinde aynı oranda kazanç yok.
Paralel işçiler seriden yaklaşık %68 daha az süre aldı ama tam okumadan
4,8–5,0 kat yavaş kaldı. Başlangıçtaki fiziksel GPU tanığında token
başına ortalama 623,50 / 609,25 bitişik dosya aralığı vardı. Tüm 8.192
konumda en kısa boşlukları matematiksel olarak en iyi biçimde kapatsak
bile, en fazla %20 fazla okuma ile medyan **425,5 / 434** aralık kalır.
Bu son hesap bir alt sınırdır; o aralıklarla I/O zamanı ölçülmedi.

**Sonraki karar:** aynı dağınık dosya düzeninde daha yüksek kuyruk
derinliğini tek başına çözüm sayma. SSD'de daha büyük bitişik bölgeleri
talep üzerine alıp sınırlı RAM'de sonraki tokenlara saklamayı, RAM→GPU'da
ise yalnız seçili 4 KiB sayfaları göndermeyi test et. Önce kayıtlı dizilerde
eşit RAM ile kaç SSD isteği/baytı kalacağını ölç; ardından iki bütçede
gerçek çok-adımlı doğrudan okuma ve güçlü sıralı kontrol. Hiçbir kolda
modelin tamamını baştan yükleme; aktif KV'yi SSD'ye yazma. Tam model ve
başka aile kararları [kendi ölçütlerine](CROSS_FAMILY_DECISION.md) bağlı.

## Bağımsız kontrol

WSL çalışma kökü `qleaf.xD1fct`. Yeni dizinde `freeze_qgroup.py` için
hem `--after-qgroup` hem `--after-predictor` sağlanır. Panel SHA-256
`0e8517ba1e055bf8d7c4817ad7004767bf9afa1ca4bb68bfa5d53a04b01a58b5`.
WSL'de `scripts/launch_qleaf.py PARENT STUDY MODEL PACKS CRC LAYOUT`;
iki panel geçerse aynı komuta `--read WIKI_SCORE_SHA PLAY_SCORE_SHA`
eklenir. I/O kontrolü: `scripts/qleaf_io_clock.py STUDY LAYOUT CRC NEW_OUT`.
Ham model veya yüzlerce MB'lık aktivasyon olmadan CPU denetimi:

```sh
export PYTHONPATH=src:scripts
python scripts/audit_qleaf.py build/qleaf-xD1fct \
  b524addf270ae38499db7e65bd2b580420b0ad1852ce1549e1255b2aa7b1fd5b \
  98776051fd17335b67991f432553e773e84301854133d9ef9e6e0fb2aa41bf94 \
  31e47a7fc1949dc6fe321890297fb8b8e5210fbb5f9ba9d10d9689bdd64ba987 \
  4043ca74a29fb79e7a46f24d1bf3d97a06f783a81572ce5cbdc22bf726f71e31 \
  930553ac801c2733e30e2ba42036f01631a50002b915b8e0f15530d57a6693aa
python scripts/audit_qleaf_clock.py build/qleaf-xD1fct
```

Mac ve WSL kalite/fiziksel denetimleri SHA-256
`b44a8df4875ead31ba3348fe6650c675891a8bcdcf55d26b54588259a9f82414`,
I/O denetimleri `2ff02f74e88a1bfd7761400d26e0d8d913b6e942cb862038ec6f716cd0caf4bb`.
WSL'de `--plans` ile tüm tokenların yerleşim alt sınırı dahil rapor:
`f3de77224a0d8b6e95d9316a2391f01c709ed62f96fd4de7b6b95a8603a4c51a`.
