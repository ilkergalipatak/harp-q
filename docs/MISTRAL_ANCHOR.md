# Mistral: statik W4'ü geri kuran sıralı paketler

**Ön kayıt — model sonucu okunmadan.** Bu yeni bir deney biçimidir
(`HQRA0001`); mevcut v2 dosyalarını, varsayılan çalıştırıcıyı ya da
önceki başarısızlık ölçütünü değiştirmez. Önceki gram taramasını
uzatmıyoruz. Amaç, bilinen RTN doğruluğunu kaybetmeden isteğe bağlı
2-bit okumayı gerçekten mümkün kılmak; bit ayırma tek başına yenilik iddiası değil.

- 128×128 tile, çıktı satırı boyunca 128 girişlik grup. Tek paylaşılan
  FP16 ölçek: özgün ağırlığın grup absmax/7 değeri. RTN büyüklüğü
  `m=clip(round_even(abs(w)/s),0,7)`. İlk iki bit işaret ve
  `h=m//4`; tek başına büyüklük `4h+1`. Düşük iki bit gelirse
  büyüklük `4h+m%4`: tam statik RTN-W4. Sıfıra yuvarlanan özgün
  negatif ağırlığın işareti de base'dedir. W6/W8 kalan büyüklük
  hatasını sırayla 1/4 ve 1/16 ölçek biriminde [-2,1]'e en yakın
  tamsayıyla düzeltir. Sıfır kodu mevcut; ek ölçek yok.
- Stripe = aynı 128 çıktı satırındaki tüm giriş tile'ları. Her aşama
  kendine ait dosyada, her stripe/aşama kaydı 4 KiB hizalı. Sabit başlık,
  projeksiyon kimliği, başlangıç satırı, sütun sayısı, aşama, önceki
  tam kaydın SHA-256'sı, payload SHA-256 ve CRC32C. Sıfır dolgu denetlenir.
  2-bit kodları, ölçek, başlık/dolgu, dış manifest ve özgün tutulan
  embedding/norm/başlık ayrı sayılacak.
- Aynı doğrulanmış iki shard; 32 katmanın **224** projeksiyonu. Önce
  seri hale getirilmiş W4'ün bağımsız RTN ile **her ağırlıkta** eşliği.
  W2 tek başına yürümeli. GPU'da yalnız gereken sıralı paketler ve bir
  yoğun çalışma matrisi kullanılır. Etkinleştirmeler GPU'da; bu çalışma
  teacher-forced, KV cache ve serbest üretim gecikmesi ölçmez. Buffered
  dosya okuması fiziksel SSD trafiği olarak sunulmayacak.
- Önceden kullanılan, SHA-bağlı WikiText paneli (64×64 hedef);
  özgün ve Q4_K_M kaybı önceki doğrulanmış arşivden. Birincil
  W4 tüm projeksiyonlar. W2/W6/W8 sabit yolları ayrı tanısal noktalar;
  önceden belirlenen tek karma yol attention W6 / MLP W4. Sonuçlara
  bakıp başka yerleşim veya eşik seçme. Her kolun pencere NLL'si, PPL,
  okunan paket ve H2D payload baytları. Q4_K_M'ye karşı pencere kayıp
  farkı: komşu pencere çiftlerini küme olarak yeniden örnekle
  (32 küme, 10.000 çekiliş, PCG64 620300). Tek yönlü %95 üst sınırı
  ≤ln(1,01) ise **bu geliştirme panelinde** %1 PPL toleransı geçildi.
  W6/W8 geçse bile W4 maliyetiyle başarı yazılmaz. İki yeni panel,
  eş bellek, hız ve ikinci makine için [asıl kapı](CROSS_FAMILY_DECISION.md) değişmedi.

## Gerçek tam-model sonucu

**W4 temsil eşliği geçti; W4 dil kalitesi geçmedi.** Ayrı RTN koduyla
karşılaştırılan 6.979.321.856 katsayının hepsi eşleşti. Dosyadan tekrar
okunan paketler GPU'ya sıkıştırılmış olarak taşındı; GPU'da açılan
224 matrisin her birinin FP32 özeti bağımsız RTN referansına eşitti
(±0 özdeş sayıldı). W2'de hiçbir residual dosyası açılmadı. W2 ile
yürütülebilirlik, kullanılabilir dil kalitesi anlamına gelmedi.

4.096 gerçek hedef; küçük PPL iyi. Pack okuma / H2D aşağıda **bir tam
panel ileri geçişi için projeksiyon ağırlığı** baytlarıdır; token başına
SSD, fiziksel NAND, sürücü sayacı veya tepe VRAM değildir. Paketlerin
tamamı GPU'da tutulmadı. Fiziksel GPU 0 RTX 4090; WSL2 Ubuntu 26.04,
ext4, sürücü 610.88, PyTorch 2.7.1+cu126; FP32, TF32 kapalı,
batch 64, bağlam 64, teacher-forced. Isınma/zamanlama yok.

| Yol | NLL | PPL | ΔNLL / %95 tek yönlü üst sınır¹ | Dosyadan okunan B | GPU'ya giden payload B |
|---|---:|---:|---:|---:|---:|
| Özgün BF16 ağırlık, FP32 hesap (arşiv) | 2,91695 | 18,485 | — | — | — |
| llama.cpp Q4_K_M (arşiv) | 2,93072 | 18,741 | 0 / — | — | — |
| W2 | 9,20334 | 9930,235 | +6,27262 / +6,44084 | 1.897.922.560 | 1.853.882.368 |
| W4 = statik RTN | 3,09168 | 22,014 | +0,16097 / +0,18040 | 3.686.793.216 | 3.598.712.832 |
| Attention W6, MLP W4 | 3,05411 | 21,202 | +0,12339 / +0,14199 | 4.032.823.296 | 3.934.257.152 |
| W6 | 2,95910 | 19,281 | +0,02839 / +0,03914 | 5.475.663.872 | 5.343.543.296 |
| W8 | 2,92288 | 18,595 | −0,00784 / −0,00209 | 7.264.534.528 | 7.088.373.760 |

¹ Aday eksi Q4_K_M, nat/hedef. Üst sınır ≤0,00995 olmalıydı.
Yalnız W8 geçti; **bu panelde** fark −%0,78 PPL. Fakat HARP W8,
HARP W4'ün yaklaşık 1,97 katı dosya baytı gerektirdi; Q4_K_M'nin
baytları bu koşuda ölçülmedi. Hızlanma veya Pareto üstünlüğü yoktur
diye de, vardır diye de bu deneyden hüküm verilemez.

Manifest 103.821 B; base ölçekleri dahil (ağırlık başına 1/64 B).
Paket dışındaki 524.820.480 B özgün embedding/norm/çıktı başlığı,
GPU'da 1.049.640.960 B FP32; en büyük yoğun projeksiyon çalışma alanı
234.881.024 B. Bunların toplamı tepe bellek değildir. Açılım geçici
tensörleri, aktivasyon ve logitler de yer tutar. W4 tam eşlik kontrolü
28.554.821.632 B **tanılama amaçlı ağırlık D2H** yaptı; bu iş yükünden
servis süresi türetilmez. PyTorch stripe açılımı native fused kernel,
buffered okuyucu ise O_DIRECT backend değildir.

**Yeniden üretim:** WSL projesi `$r/mistral-anchor.XdKuDc`; önceki
çalışma `s=$r/dense-mistral-goal.4mPGTo`. Çevrimdışı ortamda
`PYTHONPATH=src:scripts`, yalnız [önceki deneydeki](DENSE_GRAM_SCREEN.md)
GPU UUID'si, CUBLAS/TF32 ayarları ve doğrulanmış CRC kitaplığı kullanılır.
Aşağıdaki çıktı yolları yeni/boş olmalı.

```sh
"$py" scripts/prepare_mistral_anchor.py "$s/model" "$lib" "$new/packs"
"$py" scripts/score_mistral_anchor.py "$s/model" "$new/packs" "$lib" \
  "$r/assets/inputs/ids.npy" "$s/mistral-mlp-confirm-x9piwh-scores.json" \
  "$new/run1" a1a345721964d54fface132e65e414224b8bc2cf2364a0a55b01e7d3ab9ddd44
"$py" scripts/audit_mistral_anchor.py "$new/packs/manifest.json" \
  "$s/mistral-mlp-confirm-x9piwh-scores.json" "$new/run1"
```

Ön kayıt + encoder `624137b`, GPU koşusu `64453d9`, bağımsız denetim
`fb49979`. Mac ve WSL'de beş sonuçtan **aynı** rapor SHA-256'sı:
`60a358c6052c93eb7254d06c47fadba97afe36d0aab5664e84c58366f39d2359`.
Küçük Mac kanıtları `build/mistral-anchor-XdKuDc/`; ağırlıklar ve
paketler WSL'de. 639 taşınabilir test iki makinede geçti.

**Karar:** Bu RTN-W4 sürümüyle aile genellemesine geçme. Bir sonraki
deneyin sorusu, W8'i her yere yüklemeden kalitesini koruyabilmek.
İlk aday seçimi için sadece ayrı **kalibrasyon** metninde, projeksiyon
başına ek residual'ın çıktı hatasını kaç bayt karşılığında azalttığını
ölç. Önceden belirlenmiş bütçede tek yerleşim seçip kaliteyi dış
kontrolle karşılaştır; kazanç çıkarsa native decode ve iki bellek
zarfını sınamadan bir sistem başarısı sayma.
