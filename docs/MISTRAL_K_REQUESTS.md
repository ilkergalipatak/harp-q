# Aynı Mistral paketleriyle yeni girdilerde serbest üretim

Soru: [kabul edilen dosya doğrulama ve bir demet önden okuma
yolu](MISTRAL_K_VERIFY.md) yeni bir istekte gerçek token geçmişini,
paket kaynağını veya skoru değiştiriyor mu? Kullanılan Q4_K/Q6_K
kodları dış kontrolle aynı. Bu, yürütme deneyi; yeni kuantizerin
daha iyi dil öğrendiği hipotezini sınamaz.

## Ölçümden önce sabitlenen tasarım

- WikiText-2 **train** ve Tiny Shakespeare metinlerinden ikişer
  pencere, PCG64 tohumları 620341 ve 620342. Seçim model çıktısı görmez.
  Altı önceki mühürlü deneydeki metinlerle ortak 12-token dizisi yok;
  aynı kaynakta bilinen eski aralıklarla en az 64 token boşluk.
  Önceki WikiText geliştirme paneliyle yeni train pencereleri aynı değildir.
  65 tokenlık satırın ilk 16'sı giriş, sonraki 8'i gerçek hedef.
- Ortak geçmişte bir sonraki girdi kaynak metindendir. Serbest üretimde
  her motor kendi greedy seçimini besler. EOS varsa kaydet, doldurma.
  İki serbest koşuda ilk farklı **çıktının** dağılımları karşılaştırılabilir;
  takip eden adımlarda geçmişler artık aynı değildir.
- 4 pencere × 2 geçmiş × 3 çalışma: 2/4 GiB host sınırıyla aday;
  aynı sıkıştırılmış ağırlıkları açıp FP32 çarpım yapan 4 GiB iç referans.
  Her biri yeni süreç ve swap kapalı; paket istemcisine özgün model,
  GGUF, dış skorlar veya başka bir koşunun tokenları verilmez.
  Batch 1, bir ilk forward ve en çok yedi sıcak adım; 32 blok,
  GPU'da aktif KV, 32.000 skorlu bütün çıkış dağılımları.
- Mekanizma kontrolü: bütçeler arasında bit eşliği; iç referansa göre
  her skorda mutlak fark ≤ 0,002 + 0,002 × |referans| ve aynı argmax;
  her konumda önceki doğrulanmış yerleşimin paket sırası, kaynakları,
  dosya ve H2D baytları. Süreleri betimle; dış hız üstünlüğü sınama.
- Bağımsız llama.cpp b6000 Q4_K_M hibrit (14/33 katman GPU): aynı
  dört istekte iki geçmiş; ikinci bir ikili gerçek tüketilen girdilerden
  skorları tekrar hesaplar. Ortak geçmişte argmax ve **gerçek hedef**
  NLL farkı; serbest üretimde istek başına ilk fark ve ortak önek.
  Dört isteği onlarca bağımsız dil kalitesi örneği gibi sayma.
  Toplam fiziksel GPU istemci tavanı WSL'de kanıtlanmadığından
  [dış sistem ve yeni aile kararı](CROSS_FAMILY_DECISION.md) açılamaz.

## Sonuç: aynı paketlerde doğru yürütme, dış motorla bir ayrışma

24 yeni paket süreci ve sekiz dış motor isteğinin hiçbiri erken EOS veya
hata ile bitmedi. İç kontrolde 64 konum × 32.000 skor, iki bütçe arasında
**bit düzeyinde eşit**; ağırlığı açıp çarpan referansa karşı 64/64 argmax
aynı, en büyük mutlak skor farkı 0,00004006. Dış kontrolde aynı argmax,
skor dağılımının bit düzeyinde aynı olduğu anlamına gelmiyor.

| Metin (ikişer istek) | Ortak geçmiş: eşleşen seçim | Gerçek hedefte göreli PPL, paket / llama.cpp − 1 | Serbest: aynı ilk 8 token |
|---|---:|---:|---:|
| WikiText train | 15/16 | +%0,040 | 2/2 istek |
| Shakespeare | 16/16 | −%0,214 | 2/2 istek |
| Toplam | 31/32 | −%0,087 | 4/4 istek |

İkinci WikiText isteğinde ortak geçmişin **üçüncü** seçiminde paket
yolu 988'i, llama.cpp 392'yi seçti (iki token arasındaki skor farkı
sırasıyla 0,05948 ve ters yönde 0,08087). Aynı isteğin serbest yolu
bu geçmişi izlemek zorunda değil; orada sekiz seçim de aynıydı.

**Ayrışma görüldükten sonra ayrı kontrol:** Özgün Mistral shard'ları,
TF32 kapalı FP32, KV'siz tek nedensel geçiş, batch 4, her girişte
sadece ilk 23 token. 224 projeksiyon tek yoğun ağırlık tamponundan
sırayla geçti. Konum 15–22'deki skorlar hedef 16–23'ü tahmin eder.
Özgün model ayrışmada 392'yi birinci, 988'i ikinci sıraya koydu
(0,14470 skor farkı). Metindeki hedef 1254; ikisi de doğru değil.
32 gerçek hedefte özgün modelle aynı birinci seçimi paket yolu 31,
llama.cpp 32 kez yaptı; metinle eşleşme üçünde de **15/32**. Özgün /
paket / llama.cpp PPL sırasıyla **13,086 / 13,284 / 13,295**. Bu dört
istekte paketin özgüne göre PPL farkı +%1,512; bu, iki bağımsız
64×64 panel yerine geçmez ve tek uyuşmazlığın çekirdek içindeki
sayısal nedenini belirlemez. Özgün kontrol serbest üretimi puanlamadı.

### Bellek hiyerarşisinde ne oldu?

Fiziksel RTX 4090 GPU 0, sürücü 610.88, WSL2 Linux 6.6.87.2, ext4,
PyTorch 2.7.1+cu126, önceki sm_89 çekirdeği ve TF32 kapalı.
Her bütçede sekiz taze aday sürecinin 56 sıcak adımı; ek ısınma yok.
Paket okumaları `/proc/self/io` okunmuş bayt farkıyla her adımda
eşleşti. Bunlar doğrudan dosya baytlarıdır, fiziksel NAND sayacı değil.

| Host RAM tavanı | Sıcak adımda GPU / RAM / dosyadan projeksiyon | Dosya / H2D bayt/sıcak adım | Sıcak ort. / p50 / p95 | İlk forward ort. |
|---|---|---:|---:|---:|
| 2 GiB | 62 / 104 / 58 | 1.916.223.488 / 2.839.019.520 | 1.112 / 1.096 / 1.283 ms | 9,138 s |
| 4 GiB | 41 / 183 / 0 | 0 / 2.831.155.200 | 446 / 396 / 693 ms | 9,470 s |

İlk forward'da iki bütçede de 224 projeksiyonun **hepsi** ilk erişimde
dosyadan geldi: 4.187.357.184 dosya, 4.185.391.104 H2D baytı
(projeksiyonlar; ayrı kurulan sözlük ve normlar hariç). Hiçbirinde
bütün modelin baştan GPU'ya alınması gerekmedi. 4 GiB ile sıfırlanan
**sıcak dosya okuması**; RAM→GPU maliyeti sıfırlanmadı. Adayların en
yüksek host cgroup zirveleri 2.031.042.560 / 3.873.632.256 B, swap/OOM/
limit olayı yok. Süreler yalnız bu paket uygulamasının forward süreleri;
ilk forward servis başlangıcını içeren TTFT değil. Eski Ubuntu SSH
bu deney sırasında zaman aşımına uğradı. Eşit toplam GPU bellekli
rakip hız kıyası yapılmadı. Bu verilerle başka model ailesine geçilmiyor.

## Yeniden üretme

WSL çalışma alanı `$r/krequests.qsSTeu`, küçük yerel kanıtlar
`build/krequests-qsSTeu`. `scripts/freeze_k_requests.py` için
argüman sırası tokenizer dizini, sabit WikiText train parquet, Shakespeare
metni, **yeni** çıktı dizini, ardından allocation / causal / confirmation /
tail / fill / rank panel dizinleridir. Girdi dosyaları ve önceki altı
envanter SHA-256 ile bağlanır. Yeni pencere başlangıçları: WikiText
371453, 1807912; Shakespeare 37972, 294845. Token dizisi SHA-256
`24a8798800c5c579a8d117ca61dd3b2bd5025a2b5a6add77cacaf3934d8a3f51`.
Deneyden önce iki özgün Mistral shard'ının SHA-256'sı tekrar hesaplandı:
ikisi de `src/harpq/mistral_spec.py` içindeki sabitlerle eşleşti; indirme yok.

GPU istemcisinin bağımlılıkları ve maskesi [önceki deneydekiyle](MISTRAL_K_VERIFY.md)
aynı. `scripts/launch_k_requests.py --help` kaynakları gizleyen yeni
süreçleri tarif eder. Ardından `scripts/score_k_requests.py STUDY GGUF WIRE SCORER`
mevcut [iki llama.cpp ikilisini](ANCHOR_CLOCK.md) yalnız bağımsız kontrol
için kullanır. Aynı GPU'da bu iki evreyi aynı anda çalıştırma.
CPU üzerinde yeniden denetim, depo kökünden:

```sh
export PYTHONPATH=src:scripts
python scripts/audit_k_requests.py build/krequests-qsSTeu build/kverify-bt7zva \
  build/anchor-allocate-LRK8uR/panels build/anchor-causal-jtPIT7/panels \
  build/anchor-causal-jtPIT7/confirmation/panels build/ktail-q0eNje/panels \
  build/kfill-lJ4jcW/panels build/krank-kP7yli/panels
```

Ana rapor SHA-256
`ae3b4d290e14b6414c020fc2064573cd4ae393b5feda1a24a77dea72ef85dde1`.
İkincil kontrol: WSL'de `scripts/original_k_requests.py MODEL PANEL_NPY NEW_OUT`,
yerelde `scripts/audit_original_k_requests.py build/krequests-qsSTeu`.
İkincil denetim SHA-256
`55ad52893b26fab0101d548b02cb40a845c95a668b469634475d9e8b03c5cb69`.
İki rapor da WSL ile Mac'te bayt bayt aynı. Özgün puanlayıcının eski
4.096 hedefteki kontrolü de yeniden geçti; 64 pencerenin kayıpları
arşivle en fazla 2,49 × 10⁻¹⁴ nat farklı.
Önceki WSL tekrarıyla 64 pencere kaybı birebir aynı. Son testler:
WSL Python 731/731; Mac Python 722 geçti, 9 platform testi açık nedenle
atlandı; Mac CTest'te 13 geçti, 20 platform testi atlandı.
