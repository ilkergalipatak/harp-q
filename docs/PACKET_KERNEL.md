# Mistral-7B: tek aşamalı paket çekirdeği

Ön kayıt: eski gerçek Mistral W6 decode izinde 35.328 paket çarpımı,
395,785 ms aygıt süresi; izlenen bütün geçiş 4146,58 ms. Bu eski paketin
ölçümüdür, yeni eşleşmiş karşılaştırmanın paydası değildir. Onarılmış modelin
224 matrisinde tek aşamada 9728 × (128,4096), 1024 × (128,7680) ve
1024 × (128,6656) paket var. Her birinde 128 sütun başına bir FP16 ölçek.

Hipotez: sabit geometride genel 64-bit tile adres hesabı yerine 32-bit
indeks ve kaydırmalar kullanılırsa **aynı** 256-thread toplama ve FP32 FMA
sırasıyla paket süresi düşebilir. Yalnız gerçek modelin tek-aşamalı
paket tüketicisinde deneysel derleme; başka geometri ve resident W4 testi
kontrol yolunda kalır. SSD, doğrulama, H2D, fallback, KV ve cache aynı.

İki Release/SM89 derleme; tek fark `HARPQ_CANONICAL_PACKET`. Ubuntu'da
“The sky is”, batch 1, 4 giriş + 4 çıktı, üç kaynağın ortak tavanı 4 GiB.
Çıkış başlığı akışlı, GPU paket cache'i 1152 MiB. Bütün 7×32000 skorlar
ve trafik önceki yoğun referansla doğrulanmış kayıtlarla **birebir** aynı
olmalı. Device testi 4 GiB düzenindeki ilk sıcak decode: ayrı süreç, MPS
yok; CUPTI'de 35.328 doğru kernel ve fırlatma geometrisi. Her ölçümde GPU
saatleri kaydedilir. Eş sırası A/B, B/A; her iki karşılaştırmada aygıt süresi
en az %15 azalmalı. Bu, statik ggml W4'e karşı %85 verim kapısı değildir.

Süre testi ayrı, profiler kapalı: 2/4 GiB no-swap cgroup, özel 2560 MiB
MPS, yeni süreç ve soğuk dosyalar; ilk ve son token ile üç decode aralığının
medyanı. Her bütçede iki ters sıralı eş. Her iki eşte en az %5 iyileşme
olmadıkça ilgili ölçü için kazanım yok. Tek istem kalite/latency Pareto
kanıtı değildir. Varsayılan değiştirilmez.

### Tekrar

CUDA derlemede yalnız aday için `-DHARPQ_CANONICAL_PACKET=ON` eklenir.
Projeksiyon oturumuna bağlanan `libharpq_torch_projection.so` değişir;
paket formatı, checkpoint, Python CLI ve kuantize ağırlıkların boyutu değişmez.
CPU referansında ve varsayılan CUDA derlemesinde özellik kapalıdır.

```sh
bash scripts/run_packet_kernel.sh "$PY" "$ROW_INDEX" "$SEALED_HEAD" "$PRIOR_REINVEST_PANEL" "$NEW_STUDY"
PYTHONPATH=src:scripts "$PY" scripts/audit_packet_traffic.py "$NEW_STUDY" "$PRIOR_REINVEST_PANEL" "$NEW_TRAFFIC_JSON"
```

Ana panel için çalışma kodu `a83c618`, iz denetçisi `669df08`.
İlk komut iki native test takımını, dört aygıt izini ve sekiz profillemesiz
üretimi çalıştırır. İkincisi ham Nsight SQLite dosyalarını salt okunur açar.
Dört sıcak aygıt izinin her birinde 30.720 projeksiyon paketi (üç farklı
bayt boyu), 250 başlık dilimi ve 1 girdi satırı GPU'ya taşınmalı; toplam
4.968.783.872 B. Bu sayının 4 GiB'den büyük olması tavan ihlali değildir:
tavan SSD'den okunan baytlara uygulanır; RAM'de zaten bulunan paketlerin
GPU'ya aktarımı ayrıca sayılır. İki bellekte önceki yoğun replay ile doğrulanmış
tam sözlük skorlarının SHA-256'sı 12 üretimin her birinde aynı kalmalı.

## RTX 4090 sonucu

Ubuntu 24.04, RTX 4090/SM89, sürücü 580.178.04, GCC/G++12, CUDA
Release derleme; Samsung 980 PRO, ext4. İki derlemede de **33/33 native
test**, skip yok. İki genel ve iki özelleştirilmiş izde, tek sıcak W6
decode için her defasında **35.328** gerçek paket çarpımı:

| Sıra (genel → aday) | Toplam çarpım süresi | Azalma |
|---|---:|---:|
| A/B | 403,53 → 139,47 ms | %65,44 |
| B/A | 403,45 → 139,76 ms | %65,36 |

İzlerin başında ve sonunda SM/bellek saatleri 2565/10251 MHz; global
saat kilidi uygulanmadı. Her izde 30.720 paket + 250 başlık dilimi + bir
giriş satırı, **4.968.783.872 B H2D**. Dört izde de transfer boyutu ve
sayısı değişmedi. Paket çarpımı için yaklaşık **2,89×**; tüm model için değil.

**Ayrı, profillemesiz süre koşuları:** aynı 4-token isteği, her kolda iki
soğuk süreç, bir prefill + üç decode. Süre başlangıcı Python süreci
başlatıldıktan sonra, model oturumu açılmadan hemen öncedir; her kolda
aynı skor gözlemcisi vardır. Aralık, ardışık çıktı tokenları arasındaki üç
sürenin koşu içi medyanıdır. Yüzdeler iki ters sıralı eşin ayrı sonuçlarıdır.

| Host RAM | Genel sıcak aralık | Aday sıcak aralık | Sıcak aralık azalması | İlk token azalması | 4. token süresinde azalma |
|---|---:|---:|---:|---:|---:|
| 2 GiB | 4,697–4,709 s | 4,420–4,429 s | %5,90 / %5,95 | %7,21 / %8,54 | %6,25 / %6,63 |
| 4 GiB | 4,868–4,871 s | 4,547–4,548 s | %6,57 / %6,64 | %6,79 / %6,85 | %6,62 / %6,71 |

12 üretimde de her belleğin önceki bağımsız yoğun replay ile doğrulanan
7×32.000 FP32 skoru **bit bit aynı**; dört yeni ID
`[10931,28808,415,7212]`. Ayrı bir geçici 128×14.336 matriste dört
prefix NumPy ile karşılaştırıldı. Üçüncü aşamanın ikinci paketi
bozulunca o aşamada yapılmış bir paketlik hesap atıldı ve çıktı sağlam
W4 ile birebir eşleşti. İlk residual yokken çıktı sağlam W2 ile birebir
eşleşti. Bu deney gerçek model ağırlıklarını bozmadı.

**Karar:** %15 aygıt ve %5 tek istem süre kapıları geçti; aday isteğe
bağlı tutuluyor. Etki, ölçülmüş HARP-Q kontrolüne göredir. Bu deney
perplexity, farklı istemlerde kalıcılık, daha hızlı GPTQ/ggml ya da
statik W4 paydasına göre %85 verim kanıtı değildir.

Ubuntu kökü `/home/ilkergalipatak/harpq-packet-kernel.Tj09tB`.
Tek isteği bu yolda çalıştırmak için [üretim komutundaki](OUTPUT_HEAD.md#gerçek-üretim-üç-kaynağın-ortak-okuma-tavanı)
`NATIVE_LIB` olarak `$ROOT/study/canonical/native/cuda/libharpq_torch_projection.so`
seçilir; ölçülen cache düzeni için `--cache-mib 1152 256` veya
`--cache-mib 1152 1280` verilir. Genel kontrol aynı alt yolun
`generic/` koludur. Tek komut sistem RAM/MPS tavanı kurmaz; bunun için
izole paneli kullan.

| Küçük kanıt | SHA-256 |
|---|---|
| `study/audit.json` | `8ff16166fb181b1d81839a067f7de7f101d12d6aeb1e1bacae2f07c082f4ba47` |
| `traffic.json` | `c31b9db08d10a7392f600ce998024c8ae123fb9864402e87370c59e6cbc877f4` |
| `rollback.json` | `e72cf2b406d55073bdf6ab17b873aca75a81de45f9c3325b85d800256cdbf356` |
| `tiny-summary.json` | `dfda872d031882a5b1b7cf84403ac4912c7c10c6af058db529f107f4dff08a9e` |

### Dört baytlık durum okumaları nerede zaman harcıyor?

Yukarıdaki aynı dört SQLite izinin salt okunur analizi; yeni bir GPU
koşusu değil. Tek sıcak W6 geçişinde 35.328 paket ve 224 girdi denetimi
var. Her 4 B D2H için CUPTI korelasyon kimliğiyle başarılı bir
`cudaMemcpyAsync` host çağrısı bulundu (tek üretici thread). Üç adet
8 B okuma bu sayıya dahil değil. Süreler milisaniye:

| Çekirdek / sıra | İlk–son aygıt olayı aralığı | Kaydedilmiş GPU işi (birleşim) | Durum çağrılarında host | Bunun GPU işiyle çakışanı | Çakışmayanı | 4 B aygıt kopyalarının toplamı |
|---|---:|---:|---:|---:|---:|---:|
| Genel A | 5.003,1 | 806,9 | 881,7 | 473,3 | 408,5 | 29,05 |
| Yeni A | 4.687,9 | 542,2 | 565,9 | 219,1 | 346,8 | 29,10 |
| Yeni B | 4.705,2 | 543,0 | 567,9 | 221,6 | 346,2 | 29,08 |
| Genel B | 5.029,5 | 823,2 | 894,0 | 483,0 | 411,0 | 29,16 |

GPU işi, aynı süreç/bağlamdaki tüm kernel, kopya ve memset aralıklarının
birleşimidir. Host çağrısının **içinde** harcanan süre, hemen ardından
gelen stream beklemesini içermez. 346–347 ms, host durum çağrısındayken
izlenen GPU işlerinin hiçbirinin çalışmadığı süredir; bunun tümünü
kaldırabileceğimizi göstermez. İz boşluğuna “SSD beklemesi” demiyoruz.
İzli süreler profillemesiz token gecikmesi veya GPU kullanım yüzdesi değildir.

**Sonraki uygulanabilir hipotez:** Durum sözcüğünü sayfalanabilir host
belleğinden sabitlenmiş host belleğine taşımak ayrı denenebilir. Yalnız
host çağrısını kısaltıp hemen sonraki beklemeyi uzatması mümkündür. Bu
yüzden kabul ölçüsü çağrı süresi değil, aynı skor, trafik, sonluluk ve
bozuk residual geri dönüşüyle **profillemesiz token aralığı** olmalı.
[Kopya ve memset sayısını düşürme deneyi](CHECKED_PACKET_STORE.md)
bu soruya cevap vermedi; o aday %5 hız eşiğini geçmemişti.

```sh
PYTHONPATH=src:scripts "$PY" scripts/packet_status_trace.py "$ROOT/study" "$NEW_REPORT"
```

Ubuntu: `harpq-status-timeline.dtZrBx/timeline.json`, SHA-256
`448a4f4025d172eeaf3db3dc9aa43b37be35c6f119127eaa29f4fff98030fdc9`.

**İkinci gerçek model:** aynı aday kütüphanesiyle mevcut TinyLlama-1.1B
paketi de Ubuntu/4090'da çalıştı. 22 katman ve 154 projeksiyon; bu pakette
özelleştirme koşuluna uyan **0** paket var. Dolayısıyla bu bir genel-yol
regresyon testidir, TinyLlama hızlanma ölçümü değil. “The sky is” sonrası
`the limit.\n`, “The sun is” sonrası `rising in the east`: bağımsız
kuantize yoğun referansla **8/8 token** aynı. Ayrı özgün FP32 kontrolü,
ilk istemde aynı; ikincisinde `shining, the` üretti. Hassasiyet sırası
W4/W6/W6/W6; her geçişin okuması 537.788.416 B. Geçersiz dış dosya
özetiyle hiçbir token yayımlanmadı. Model indirilmedi.
