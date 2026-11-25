# Mistral-7B: ilk sekiz aktivasyonla eşit maliyetli residual seçimi

**Ölçüm öncesi protokol – 25 Kasım 2026.** Mevcut group128 paketleri, aynı
224 projeksiyon, W4 taban (iki stage), W6 ek üçüncü stage. İki ayrı soru:
erken iki bloğu yükseltirken kayıp attention mı MLP mi değişince büyüyor;
ileride okunacak sekiz bloğu belirlemek için önceden gözlenebilir tek bir
aktivasyon özeti yeterli mi? Önceki başarısız profil terfi ettirilmiyor.

- WikiText-2 raw, sabit Mistral tokenizer, 129 ID, yeni ve ayrık 32'şer pencere:
  train-fit/gate ve yalnız gate geçerse test-confirm. Merkezler
  `floor(N*(8*i+k)/256)`, k sırasıyla 1/3/7; başlangıç merkez−64.
  Önceki iki Mistral protokolüyle örtüşen aralıklar veya aynı pencere yasak.
- Her koşulda konum 0..7 W4, aynı nedensel geçmiş; 8..127'de seçilen
  projeksiyonlar W6. Sadece bu 120 konumun sonraki-token kaybını puanla
  (3.840 hedef/split). Statik kontroller orta (blok 12..19), düzenli
  (0,4,..28), W4 ve 8. konumdan itibaren tümü W6. Fit üzerinde ayrıca
  yalnız 0–1 attention, yalnız 0–1 MLP ve ikisini birlikte çalıştır;
  W4'e göre NLL ana etkilerini ve sonlu etkileşim farkını raporla.
  Bu tanı eşit bayt çalışması değil; hangi projeksiyon ailesine müdahalenin
  downstream kaybı değiştirdiğini ölçer, özgün BF16'dan ilk sapmayı değil.
- Tek özellik: W4 blok 1 çıkışında ilk sekiz tokenın her birinde
  `max(abs(h))/sqrt(mean(h²))`, ardından sekiz değerin ortalaması (FP64).
  GPU'da toplanabilir; hedef, sonraki girdi veya başka profilin ileri geçişi
  gerekmez. Fit'te en iyi sabit kolu seç (eşitlikte orta); üç kesim: sıralı
  32 değerin 8/16/24. ve sonraki değerlerinin ortası. Her iki yön; her yaprakta
  ≥8 pencere. Ortalama NLL kazancı en iyi sabite göre ≥0,02 değilse sabit kal.
  Eşit adayda önce küçük kesim, sonra düşük özellikte orta kol tercih edilir.
- Gate'te ilk sekizden hesaplanan karar tüm kalan konumlar için sabittir.
  Dinamik kol iki eşit-bayt sabitin **her birine** karşı ortalama ≥0,05 nat
  kazanmalı; W4'ten iyi olmalı. En iyi fit sabitine karşı en az 2/3 pencerede
  kayıp artışı ≤0,01 nat olmalı; gerçekten iki kol da kullanılmalı. Oracle
  (pencere başına sonradan en düşük kayıp) yalnız üst sınırdır. Geçmezse
  test-confirm puanlanmaz. Geçerse aynı şartlar ayrı testte uygulanır. Eski
  skorlar yeni veri sayılmaz, WikiText farklı bir corpus değildir.
- Ayrı mühendislik deneyi, kalite terfisi değil: fit sinyal medyanında
  düşük→orta / yüksek→düzenli sabit anahtar; gate sinyalinin en küçük ve en
  büyük olduğu iki pencerede 8 W4 + 2 seçilmiş adım. Oturumdaki önbelleğin
  doluluğu korunur, pencereler arasında KV ve sinyal sıfırlanır. Seçilen
  koldaki 20×32.000 logit bağımsız yoğun karşılığa (tüm argmax aynı,
  atol=rtol=0.002) ve adım başına aşama/SSD/H2D sayımlarına uymalı.
  Böylece kalite sonucu olumsuz olsa bile yeni mekanizmanın gerçekten
  etiket kullanmadan SSD→RAM→GPU kararına bağlanıp bağlanmadığı ayrı ölçülür.

**Ek keşifsel zaman müdahalesi.** 32 fit penceresinde W4 geçmiş altında
attention ve MLP müdahalelerinin büyük bir kayıp artışı vermediği görüldükten
sonra tanımlandı. Aynı fit ID'lerinde attention, MLP ve ikisi için ilk iki
blokta ayrı ayrı dört koşul: hiçbir konumda, yalnız 0..7, yalnız 8..127,
bütün konumlarda W6. Diğer tüm bloklar W4. Yine yalnız 8..127 için puanla.
W4 ve yalnız-sonra sonuçlarını ilk deneyden kullan; tekrarlanan W4'ün her
logitini ve kaybını kontrol et. Yalnız-başlangıç eksi W4, sonrasında tamamen
aynı ağırlıklar varken prompt geçmişinin etkisini izole eder. Bu, hangi KV
başı veya hangi konumun sebep olduğunu kanıtlamaz. Bu ek analiz eşit-bayt
kıyasına, öğrenilen kurala veya kabul kararına girmez.

## Ölçülen kalite ve ulaşılabilir üst sınır

**Kalite hipotezi reddedildi.** 32 fit penceresinde en iyi sabit düzenli
yerleşimdi; tek aktivasyon özelliğinden öğrenilen eşik, ona göre 0,02 nat
kazanamadı. Kural sabit kaldı. Ayrı 32 kabul penceresinde ilk sekiz W4
konumu sonrasındaki 3.840 hedefte:

| 8. konumdan itibaren yerleşim | Kabul PPL ↓ |
|---|---:|
| W4 | 85,61 |
| Orta sekiz W6 | 82,05 |
| Düzenli sekiz W6 (öğrenilen kural da bunu seçti) | 79,17 |
| Her pencere için kaybı önceden bilen en iyi sekizli seçim | 78,74 |
| Tüm bloklar W6 | 16,31 |

Sonradan seçme üst sınırı bile en iyi sabitten yalnız **0,00543 nat/hedef**
iyi (eşik 0,05). Dolayısıyla bu veri, W4 başlangıcı ve iki yerleşim için daha
iyi bir prompt sınıflandırıcısı tek başına hedefi sağlayamaz. Bu, her token
için veya başka maliyet/yerleşimlerdeki politikaların üst sınırı değildir.
Ayrı test konumları donduruldu, puanlanmadı. Üretim varsayılanı değişmedi.

**Hata ne zaman oluşuyor?** Aynı fit metninde, ilk iki bloğa yapılan müdahalenin
sonraki 3.840 hedefteki ortalama NLL farkı (W4'e göre, pozitif daha kötü):

| İlk iki blokta W6 olan projeksiyonlar | Yalnız ilk 8 girdi | Yalnız sonraki 120 | Tüm 128 girdi |
|---|---:|---:|---:|
| Dikkat (Q, K, V, O) | +2,51174 | −0,01488 | +2,50463 |
| MLP (gate, up, down) | +0,46573 | −0,00752 | +0,46104 |
| İkisi birlikte | +3,75799 | −0,02111 | +3,74801 |

Yalnız başlangıç değiştiğinde puanlanan konumlardaki ağırlıklar **tamamen
aynı W4**. Buna rağmen sonraki PPL W4'te 58,31 iken ilk iki bloğun dikkati
için 718,75, MLP'si için 92,90, ikisi için 2.499,31 oldu. Bu keşifsel
karşılaştırmada bozulmanın büyük kısmı sonraki adımın ağırlığından değil,
prompt işlenirken oluşan geçmişten taşındı. Bir KV bileşenini tek başına
belirlemedik; KV'nin diskten okunduğu veya genel olarak daha hassas promptun
kötü olduğu sonucu çıkmaz. Sonraki araştırma bu farkı *aynı* giriş ve ağırlık
programında bağımsız K/V veya katman-geçmişi değişimleriyle ayırmalıdır.

## Gerçek ağırlık yolu: mekanizma geçti, kalite terfisi yok

Fit medyanı 23,07116 ile önceden belirlenen **mühendislik** kuralı kullanıldı;
bu, yukarıdaki öğrenilen sabit kural değil. Kabul pencerelerinden en düşük/en
yüksek sinyallilerde (indeks 20, 21) ilk sekiz token GPU KV ile W4 yürüdü.
Native ölçülen 15,82740 ve 33,20864 değerleri bağımsız yoğun referansla
eşleşti. Sekizinci forward tamamlandığında bir defa FP64 skaler host'a alındı;
sonraki ikişer adım birincide 12–19, ikincide 0,4,..28 bloklarının üçüncü
stage'ini istedi. 224 projeksiyonun her çağrısındaki gerçek prefix izlendi.
KV her istek için sıfırlandı; 256/256 MiB seçici paket cache'i oturumda kaldı.
Bu 20 teacher-forced ileri adımda **640.000 logit**, 20/20 argmax ve
paket sayaçları doğrulandı; en büyük mutlak logit farkı **0,00011623**.

| Adım türü | Hizalı doğrudan SSD okuması (B) | Ağırlık H2D (B) |
|---|---:|---:|
| İlk soğuk W4 | 3.795.845.120 | 3.708.235.776 |
| Ilık W4 | 3.292.528.640 | 3.440.828.416 |
| Ilık, sekiz W6 bloğu (her iki yerleşim) | 3.767.009.280 | 3.904.357.888 |

İki farklı paket dizisi aynı maliyetle çalıştı. Tüm 20 adım 4 GiB hizalı
ağırlık okumasının altında kaldı; bu toplam bellek, toplam istek veya NAND
trafiği sınırı değil. Doğrulama için logit kopyaları ve native durum sayacı,
karar için prompt başına tek skalere ek ve ayrı trafiktir. Hız iddiası yok.

## Kaynaklar ve tekrar

Ubuntu RTX 4090, sürücü 580.178.04, PyTorch 2.7.1+cu126, Transformers 4.51.3,
ext4/NVMe; native doğruluk batch=1, kalite FP32 teacher forcing, TF32 kapalı.
Kaynak `6548ba6`; deney kökü `/home/ilkergalipatak/harpq-signal.UUfSZJ`.
Mac özetleri: `build/mistral-causal-evidence/`. Etiket/kayıp yeniden hesabı
ham logits'ten NumPy FP64 ile bütün hedeflerde; sinyal yeniden hesabı gerçek
W4 aktivasyonlarından. Kontrol koşuları kısmen eşzamanlı; zamanlama yapılmadı.
Mac ve Ubuntu: 276/276 Python testi, smoke ve iki golden geçti. Ubuntu CUDA:
26/26 native test, atlanan yok. Temiz Git kopyası üç ID dosyasını ve protokolü
yeniden üretti. Kabul, zaman müdahalesi ve native denetim raporları ham
dosyalardan bayt bayt yeniden üretildi. Reddedilen kuralın ölçüm komutu,
test ID dosyası mevcut olmadığında bile dosyayı açmadan doğru nedenle durdu.

| Kanıt | SHA-256 |
|---|---|
| Girdi protokolü | `9681bdb9e7091b160c159d34de9e7bcc8394e9bbd9f3bb3ee3f367c14e4ae82d` |
| Fit | `bd70a1cc6b8da8d3d5bb7c2d982791ccd102b56a2fd5517d0a657de4dec6f1f4` |
| Kabul | `503b6864418e2d13bb24fbb63b6a35e2a052f98c9c35e5f9ab4befc6470df938` |
| Zaman müdahalesi | `a5a66197f9436e20e66086da494a39a243cbd52a0e5046bf219d8f37923efb43` |
| Native rapor | `4f64fda0b703d9f86cb079c206b1988c4698a7c5ff8d9140de87474ddb140621` |

Mevcut paketlerle, Ubuntu depo kökünden Bash:

```bash
set -e
export PYTHONPATH=src HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
mixed=/home/ilkergalipatak/harpq-mixed.IZ5ueW
interactions=/home/ilkergalipatak/harpq-interactions.KlDTtd
pilot=/home/ilkergalipatak/harpq-mistral.1EkKjY
assets=/home/ilkergalipatak/harpq-model-pilot.XXprIs
train=/home/ilkergalipatak/harpq-calibration.kDmHUl/collection/data/wikitext-2-raw-v1/train-00000-of-00001.parquet
py="$assets/venv/bin/python"
out=$(mktemp -d -p /home/ilkergalipatak harpq-signal-replay.XXXXXX)
opts=(--root "$out" --pilot "$pilot" --library "$mixed/src/build/cuda/native/cuda/libharpq_torch_projection.so")
"$py" scripts/freeze_mistral_signal.py --pilot "$pilot" --mixed "$mixed" --interactions "$interactions" --train "$train" --test "$assets/assets/data/wikitext-2-raw-v1/test-00000-of-00001.parquet" --output "$out/inputs"
for phase in fit gate temporal; do
    "$py" scripts/run_mistral_signal.py "${opts[@]}" --phase "$phase"
    "$py" scripts/audit_mistral_signal.py "$phase" --root "$out" --output "$out/$phase.json"
done
"$py" scripts/check_mistral_signal_stream.py "${opts[@]}" --output "$out/native"
"$py" scripts/audit_mistral_signal_native.py "$out" --output "$out/native-audit.json"
```
