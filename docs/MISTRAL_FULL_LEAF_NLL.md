# Tam Mistral-7B: seçilen residual dil kaybını azaltıyor mu?

Ön kayıt: tek blok hatası daha düşük olduğu için tam model kalitesini
geçmiş sayma. Mevcut iki orijinal shard ve HQRA0001; 32 katman, 224
projeksiyon, öğretmen zorlamalı sonraki-token NLL. Yeni ve birbirinden
ayrılmış WikiText-train 32 pencere, WikiText-test ve Shakespeare 64'er
pencere × 64 hedef. Seçim parametreleri test metnine göre ayarlanmaz.

Tek ortak zemin: attention W8 (attention kaynaklı hata için korumalı
kontrol), gate W4, down W6. Her katmanda **yalnız up** değişir:
her yerde W4, eğitime göre en iyi sabit 924 dört-satırlı sayfa, mevcut
W4 gate enerjisine göre 924 sayfa, her yerde W6. Seçilen satırlar W6,
diğerleri W4. Kalibrasyonda ortak zemin ve tam W6 up ile gerçek girdiler
elde edilir. Her katmanın kanal sırası önceki aynı imza kuralıyla 128'lik
paketlere bölünür; grubun içinde dörder satır bir sayfadır. En iyi statik
924 sayfa kalibrasyondaki gated W4→W6 hata enerjisine göre dondurulur.
Down öncesinde eski satır anlamı değişmez. Tüm W6 up bir karşılaştırmadır,
dil kaybı için matematiksel alt sınır değildir.

Birincil aday eksi aynı kimliklerle llama.cpp b6000 Q4_K_M: komşu pencere
çiftlerinin 10.000 kez eşlenmiş bootstrap'ında tek yönlü %95 üst sınır
≤ ln(1,01) nat/token. Ayrıca eş-baytlı statiğe karşı aynı üst sınır <0;
iki panel de geçmeli. Önceden doğrulanmış panelde tüm-W8 HARP ve Q4_K_M
pencere skorları ilk olarak geri oynatılır (en büyük sapma sırasıyla
≤1e-5 ve ≤0,002 nat). Dil kapısı sistem/gecikme kapısını açmaz.

Bu tam model bir **kalite tanığıdır**: model ağırlıkları topluca GPU'ya
yüklenmez. HARP paketlerinden bir projeksiyon (up tanığında iki önek)
açılır. Batched doğrulama için gerçek W6 up paketlerinin tamamı okunur;
924 sayfanın mantıksal baytını burada fiziksel SSD ölçümü diye sunma.

**Ana deney sonrasında tanı protokolü:** Aynı iki panel; yeni kör kanıt
değil. Attention W8 ve tüm up W6 değişmez. Dört kol: gate/down W4/W6
(yukarıdaki tam up sonucunu aynen üretmeli), W6/W6, W4/W8 ve W6/W8.
Her değişikliğin kendi kontrolüne göre eşlenmiş NLL farkı, ek gerçek paket
baytı ve birlikte etkinin iki tekil farkın toplamından sapması raporlanır.
Bunlar eş-baytlı sistem karşılaştırması değil; ana geçiş kararı değişmez.

## Ana sonuç

**Tam model doğrulaması seçicinin yararlı olduğunu, fakat sabit Q4_K_M
kalitesine henüz ulaşmadığını gösterdi.** WSL2 Ubuntu/ext4 üzerinde tek
RTX 4090 (GPU 0), sürücü 610.88, PyTorch 2.7.1+cu126. Orijinal iki shard
`27d67f1b5f57dc0953326b2601d68371d40ea8da` revizyonundandır
(9.942.981.696 ve 4.540.516.344 bayt); her model açılışında
[`SHARDS`](../src/harpq/mistral_spec.py) SHA-256'ları doğrulandı.
TF32 kapalı, HARP-Q FP32 hesap ve iki bağımsız FP64 NLL hesabı. Eğitim
32 × 64; her test paneli 64 × 64 sonraki-token hedefi. HARP-Q testinde
64 pencere birlikte, llama.cpp'de aynı kimlikler iki yarıya bölündü;
her pencerenin bağlamı ayrı. HARP-Q ve llama.cpp eski 64 pencerenin her
birinde önceki NLL'yi **sıfır farkla** yeniden verdi. Süre ölçümü yok.

| Perplexity (düşük iyi) | WikiText-test | Shakespeare |
|---|---:|---:|
| Dış kontrol: llama.cpp Q4_K_M | 17,400 | 21,059 |
| Up tamamen W4 | 18,226 | 22,396 |
| Eğitimden sabit 924 sayfa | 17,901 | 21,830 |
| Token'a göre 924 sayfa | 17,855 | 21,799 |
| Up tamamen W6 | 17,806 | 21,714 |

W4 tabanından tam W6 up'a geçerken elde edilen NLL iyileşmesinin dinamik
seçimle korunan oranı %88,33 / %87,30. Bu bir BF16 doğruluk oranı
değildir; iki HARP kolunun farkını payda olarak kullanır. Eş-sayfalı
statiğe göre avantaj çok daha küçük: dinamik−statik −0,00262 / −0,00141
nat/token, tek yanlı %95 üst sınır −0,00038 / **+0,00207**. İkinci
panelde dinamik seçimin statikten iyi olduğu gösterilemedi.

Dış kontrole karşı dinamik fark +0,02580 / +0,03453 nat/token
(üst sınırlar **+0,03667 / +0,04640**, hedef ≤0,00995). Nokta
tahmininde PPL %2,61 / %3,51 daha yüksek. Hatta tüm up W6 ile üst
sınırlar +0,03374 / +0,04285. İki kaynakta da ön kayıt başarısız;
HARP seçimini varsayılan yapma, bağımsız model ailesi doğrulamasına
geçmek için kullanma.

Her token ve katmanda 924/3.584 dörder satırlık sayfa; 32 katmanda
121.110.528 mantıksal residual baytı. Bu tam-model tanığı panel başına
dinamik, statik ve tüm-W6 up kollarında **aynı 5.337.251.840** fiziksel
paket-dosyası baytını; tabanda 4.852.809.728 baytı okudu (OS'un NVMe'ye
gerçekte gönderdiği bayt değil). 4 GiB host cgroup ve sıfır swap;
toplam VRAM'e üst sınır konmadı. Dış kontrol tam GPU offload. Dolayısıyla
bu tablo eşit VRAM'de daha hızlı decode veya az fiziksel okuma iddiası
değildir. Gerçek seçili I/O yalnız [tek blok deneyinde](MISTRAL_REGION_CACHE.md)
gösterilmiştir.

### Tekrar ve denetim

WSL kökü `qlang.1JZevn`. Üç bağımsız paneli üretirken
`scripts/freeze_qgroup.py` için önceki üç dışlamayı da ver
(`--after-qgroup`, `--after-predictor`, `--after-leaf`). Panel mührü
`bc6b7c315226d0acee96e0847a5111957345012e2cc14452d9cbc59f8edf6085`.
`PYTHONPATH=src:scripts python scripts/launch_qlang.py JOB PARENT STUDY EXTERNAL ANCHOR MODEL CRC`
ile sırayla `external replay fit wiki play`; tanı için `diag-wiki diag-play`.
Fit sürecine held-out panel veya dış kontrol skoru bağlanmaz. WSL ve
Mac'te `scripts/audit_qlang.py STUDY ANCHOR EXTERNAL` komutuna şu beş
işçi SHA-256'sını sırayla ekle:

```text
02e43eaee79e2d586a3ba557d1c23acc9d03468ea3cd2768886122a9f890dd0e
6becdf3e4adc8a5bd241cf65e4e5898cd5097b96fcb4fbb6f6e9ef06137d6fc4
16b38efa9aeb68dc8fcb640a4b8fd6de26deff7f9ad5815c52cbe398a2a2b9ff
8bd06b43b1be2dd08f53c52c9b812924baab7d18e3fefbccd30b2d84454788cf
30901f40af834b2dd85c9e83684ac5883a6cfd810338124c67ad9d1c549dd082
```

Eğitim haritaları `36cb68cd0e5b849b24503aba707ed2686b3b42f22c89f5bd93c6b9e25c1c0db8`;
iki ortamda bağımsız ana denetim
`8c5c2e65e62726d87d475cb00c4832e62d2fbfef8f1f5d1a791c7934cd4ea7f1`.

## Teşhis: hata en çok hangi projeksiyondan geri alınabildi?

Aşağıda attention daima W8, **up bütünüyle W6**. Aynı 64+64 pencerede
eski tam-up kontrol çıktısı her iki panelde de tam eşleşti. Değerler
bu kontrole göre NLL farkıdır (negatif iyi). Bayt sütunu 224 matrislik
ileri geçiş başına ek gerçek hizalı paket okumasıdır; VRAM artışı değildir.

| Tek değişiklik | Ek paket | WikiText ΔNLL | Shakespeare ΔNLL |
|---|---:|---:|---:|
| Gate W4→W6 | 462 MiB | −0,00196 | −0,01476 |
| Down W6→W8 | 452 MiB | −0,02979 | −0,03513 |
| İkisi birlikte | 914 MiB | −0,03286 | −0,05637 |

Birlikte etki, iki tekil iyileşmenin toplamından 0,00110 / 0,00648
nat/token daha büyük. Yalnız down değişince dış kontrole göre ΔNLL
−0,00671 / −0,00453, üst sınır +0,00316 / +0,00478: iki panelde
de %1 marjı içinde, **üstünlük gösterilmedi**. Yalnız gate değişiminde
üst sınırlar +0,03044 / +0,02777: ikisi de marj dışında. Bu, test
edilen mevcut zeminde önce down'ı araştırma gerekçesidir; tam W6 up
kullanır ve ek 452 MiB okur. 924 sayfalı yöntemin eş-bütçede geçtiği
veya aynı etkinin yeni metinde tekrarlanacağı anlamına gelmez.

`scripts/audit_qlang_factors.py STUDY ANCHOR` kontrolüne sırayla
`1fed33a6ba1dee2d9223759949b0f1d0f580ff3c9a9cda3b4b09a6eb58a3788f` ve
`bf2165395700bfa4aabe9bd06bb96c1e03237f447d02e377b61425a41bb232b8` ver.
Mac ve WSL denetim SHA-256'sı
`8b66cc2c86e667abda2d9bca797702fb383864476a469ecee40600b8b9ac6557`.
WSL Python: 883/883 geçti. Mac: 859 geçti + 24 açık platform atlaması;
native CTest: 13 geçti + 20 açık platform atlaması.

**Bir sonraki eş-bütçeli aday (henüz ölçülmedi):** ortak W4 up / W6 down
tabanı üstünde 32×924×4 KiB = 115,5 MiB/token mantıksal ek okuma hakkı.
Kalibrasyonla önceden seçilen dört katmana tam down W8 ekinin maliyeti
4×14,125 = 56,5 MiB. Kalan 59 MiB, 32 katmanın her birinde **472** up
sayfasına tam bölünür. Aynı bütçede 924-up kontrolü, eş-baytlı sabit seçim
ve dış Q4_K_M ile yeni metinlerde karşılaştır. Bunlar soğuk ve cache'siz
paket maliyetleridir; fiziksel istek, RAM hit, H2D ve gecikme ancak gerçek
seçili okumalı tam çalışma yolunda ayrı ölçülür.
