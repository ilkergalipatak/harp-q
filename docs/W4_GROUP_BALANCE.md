# Mistral-7B: W4 grup toplamını aynı baytla düzeltmek

## Sonuçlar açılmadan sabitlenen deney

Soru: Gerçek Mistral-7B'nin kalibrasyonsuz W4 paketinde 128 girişin
yuvarlama hatası aynı yönde birikiyorsa, ilk aşamayı ya da ölçekleri
değiştirmeden grup toplamını düzeltmek sonraki-token kaybını düşürür mü?
Bu bir yenilik veya üstünlük iddiası değildir.

- Her projeksiyonun 2-bit base kodları ve iki FP16 ölçeği sabit. İkinci
  aşamada her kod en fazla bir adım, aynı grup yönünde, [-2,1] içinde
  değişebilir. Özgün ağırlık ile W4 toplam farkını ikinci aşama ölçeğine
  böl, en yakın tamsayıya (eşitlikte çifte) yuvarla, mümkün adımla sınırla.
  Bu kadar değişikliği ağırlık kare hatasına en az ek maliyetle yap;
  eşitlikte küçük sütun indeksi. Sıfır ölçekte değişiklik yok. Ölçek,
  ek maske, LUT veya başka bir düzeltme taşınmaz. Kaynak ve W4 referansı
  aynı sabit model makbuzuna bağlıdır. Bu yalnız iki aşamalı bir aday
  paketidir; eski W6/W8 residual'ları yeni W4 üzerine takılmaz.
- Bir aday, tek deneme. WikiText-2 **train** üzerinde daha önce dondurulmuş
  [32×64 hedef](KV_SHIFT.md), cal.npy SHA-256
  `e98c37407c1b27a40133f53dcd8a8c74ffc58e69baf595b6f8b1416ad4aad576`.
  Test açılmaz. W4 ve aday tüm 224 projeksiyonda, aynı FP32/TF32 kapalı
  yoğun referansla. Her iki kolun kaybını aynı etiket ve bağımsız FP64
  log-sum-exp ile yeniden hesapla. Adayın eksi W4 farkı ≤−0,05 nat/hedef,
  en az 24/32 pencere kazanımı ve pencere bootstrap %95 üst sınırı <0
  birlikte gerek (10.000 örnek, seed 20261125). Geçmezse aynı veride
  ayar arama; geçerse yeni bağımsız örneklem ve üst aşama onarımı gerekir.
- Kalite kapısından bağımsız olarak iki aşamalı gerçek v2 paketlerini
  yaz/geri oku. Tüm matrislerde base birebir, stage-2 ölçekleri birebir,
  prefix yüklerinin hizalı boyutları eşit olmalı. İlk eğitim penceresinin
  ilk dört konumunu gerçek SSD→RAM→GPU projeksiyonlarıyla tek bir prompt
  olarak çalıştır. Her konumda tüm 32.000 skor ve argmax'ı yoğun adayla
  karşılaştır (atol=rtol=0,002). Bu bir kalite/mekanizma deneyi; yoğun
  ölçümü JIT gecikme, RAM veya VRAM sonucu olarak raporlama.

## Kalibrasyon sonucu: geçti

Bu modelde, ek bayt kullanmadan grup toplam hatasını azaltmak belirgin bir
kalite farkı yarattı. 224 projeksiyonda 6.979.321.856 ağırlığın
313.470.180'inde (%4,49) yalnızca ikinci aşamanın bir kodu bir seviye
değişti. İlk aşamanın **pack dosyası**, iki aşamanın FP16 ölçek bitleri ve
projeksiyon başına hizalı paket boyutları aynıdır. Ağırlık paydası embedding,
norm ve çıkış başlığını içermez. “Aynı boyut” eski paketin W4 prefix'iyle
ilgilidir; dört aşamalı eski paketin bütün boyutuyla değil.

| Aynı 2.048 sonraki-token hedefi; düşük daha iyi | NLL (nat/hedef) | PPL |
|---|---:|---:|
| Önceki HARP-Q W4 | 5,21467 | 183,95 |
| Grup toplamı düzeltilmiş HARP-Q W4 | 3,15367 | 23,42 |
| llama.cpp Q4_K_M (ek kontrol) | 2,84279 | 17,16 |
| Özgün BF16 ağırlıklar, FP32 hesap (ek kontrol) | 2,82587 | 16,88 |

Eşlenik fark **−2,061 nat/hedef**, 30/32 pencere kazanımı, %95 pencere
bootstrap aralığı **[−3,172; −1,098]**. Dondurulan üç koşul geçti.
Son iki satır, birincil sonuç alındıktan sonra **aynı** girdilere eklenmiş
betimleyici kalite karşılaştırmalarıdır. GGUF farklı temsildir; eşit
depolama, gecikme veya bellek karşılaştırması değildir. Aday Q4_K_M'yi
geçmedi. Örneklem train bölümünden, dil modeli ağırlıklarında eğitim
yapılmadı; bunlar tam corpus veya dokunulmamış değerlendirme sonuçları değil.

**Mekanizma:** bütün paketlerdeki kod farkları ve ölçekler geri okundu.
Her matriste ilk, ortadaki ve son sabit grup olmak üzere 672 grupta
kaynak BF16'dan bağımsız skaler yeniden hesaplanan kodlar aynı çıktı.
Bu gruplarda toplam hatasının karesinin toplamı öncekinin **%0,43'ü**;
tek tek ağırlıkların kare hatası toplamı ise **%7,50 arttı**. Yani ölçülen
kazanım yalnız ağırlık MSE'sini düşürmekle açıklanamaz. Bu betimleyici
enerji ölçümü tüm gruplar için veya başka modeller için tahmin değildir.

**Gerçek akış:** ilk dört giriş pozisyonu tek grupta, 224 native projeksiyon,
sıfır ağırlık cache'i, aynı anda yalnız o projeksiyonun oturumu açık. 23.552
paket, native sayaçta 3.795.845.120 B hizalı okuma ve 3.708.235.776 B ağırlık
H2D. Bunlar dört pozisyonun **toplamı**, token başına değil. SHA taramalarını,
başlangıcı ve tüm süreç I/O'sunu kapsayan donanım ölçümü değildir. 32 katmanın
1.048.576 B aktif KV'si GPU'da; dört argmax aynı, 128.000 skorda en büyük
mutlak fark 0,00005079. 2.048 hedefin tamamı yoğun kalite yolunda puanlandı;
hepsinin native yoldan geçirildiği veya yeni yöntemin hızlandığı iddia edilmez.

## Çevrimdışı tekrar ve karar

Ubuntu 24.04.4, RTX 4090 (sürücü 580.178.04), ext4/NVMe, Torch 2.7.1+cu126,
Transformers 4.51.3. HARP-Q kalite hesabı 32 bağımsız pencere × 64 pozisyon,
FP32, eager attention, TF32 kapalı; JIT kontrolü batch=1 × 4 pozisyon.
Warm-up veya gecikme ölçümü yoktur. Üretim biçimi/varsayılanı değişmedi.
Kaynak ve sonuçlar: Ubuntu `/home/ilkergalipatak/harpq-w4-dc.UYVR9o`.
Protokol `d11c394`, aday ve native ölçüm `f222d61`. Yeni deney için
aşağıdaki `OUT` yeni ve bu çalışmaya ait olmalı:

```bash
E=/home/ilkergalipatak/harpq-w4-dc.UYVR9o
cd "$E/verified"
OUT=$(mktemp -d /home/ilkergalipatak/harpq-w4-repeat.XXXXXX)
PY=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
P=/home/ilkergalipatak/harpq-mistral.1EkKjY
L=/home/ilkergalipatak/harpq-stageio.TTTuRI/src/build/cuda/native/cuda/libharpq_torch_projection.so
I=/home/ilkergalipatak/harpq-kvshift.5AnKxY/inputs/cal.npy
G=/home/ilkergalipatak/harpq-budget.Vff0L5/fixtures/q4.gguf
X=/home/ilkergalipatak/harpq-frontier.JjUrQ1/score-control
export PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
set -e
"$PY" scripts/mistral_w4_balance.py --pilot "$P" --library "$L" --out "$OUT/parts"
C=$(sha256sum "$OUT/parts/receipt.json" | cut -d' ' -f1)
args=(--pilot "$P" --library "$L" --ids "$I")
for arm in w4 balanced native original; do
  "$PY" scripts/score_w4_balance.py "$arm" "${args[@]}" --parts "$OUT/parts" \
    --receipt-sha "$C" --out "$OUT/$arm"
done
"$PY" scripts/score_w4_balance.py q4_k_m "${args[@]}" --gguf "$G" --exe "$X" --out "$OUT/q4_k_m"
"$PY" scripts/audit_w4_balance.py "${args[@]}" --root "$OUT" --receipt-sha "$C" \
  --with-controls --out "$OUT/final-audit.json"
```

Sabit aday receipt SHA-256:
`418cf1bb4883e619529365b059761ca6feca989ba175cdf4de7a0de7d7d5c639`.
Ek kontrolleri içeren `final-audit.json` SHA-256:
`0464412ae71c2a9e5d8fa7ba1b1758e7e760879ffa3418d1baf7a1ab6941070f`.
Mac ve Ubuntu'da 350 Python testi, smoke ve iki golden kontrolü geçti.
Mac CPU native testlerinde 12 geçti; Linux/CUDA gerektiren 19 test atlandı.
Farklı receipt ile native koşu henüz çıktı yaratmadan reddedildi.
Bir sonraki karar için aynı kodlar sabit tutularak daha önce kullanılmamış
metinde eşlenik doğrulama gerekir. W6/W8 için yeni W4'e göre üretilen
residual'lar ayrıca sınanmalı. Bu kapılar geçmeden servis davranışı değişmez.
