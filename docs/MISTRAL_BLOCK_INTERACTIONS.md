# Mistral-7B: sekiz W6 bloğunu uçtan uca kayıpla seçmek

**Ölçüm öncesi protokol, 25 Kasım 2026.** Önceki 8-blok başarısızlığından
doğan araştırma; yeni ağırlık, indirme, runtime varsayılanı veya hız iddiası yok.
Soru: aynı doğrudan okuma maliyetinde, W4 modelin hangi iki dörtlü blok
grubuna üçüncü residual aşaması verilirse sonraki-token kaybı azalır?

1. Sabit Mistral tokenizer ve WikiText-2 raw revizyonu önceki deneyle aynı.
   129 ID'lik pencereler, BOS/EOS eklemeden. Seçim: train'de sekiz merkez
   `floor(N*(8i+1)/64)`; kabul: train'de 16 ayrı merkez
   `floor(N*(4i+3)/64)`. Yeni doğrulama: test'te 32 merkez
   `floor(N*(4i+1)/128)`. Başlangıç merkez eksi 64. Eski Mistral deneyindeki
   aynı-split aralıklarıyla kesişim ya da seçilen ID dizilerinde birebir tekrar
   varsa dur. Konumlar farklıdır, corpus ve model bağımsız değildir.
2. 32 ardışık bloğu sekiz sabit dörtlüye ayır. Seçim pencerelerinde tüm W4,
   sekiz tek dörtlü ve 28 olası dörtlü çiftini tam modelde puanla
   (1.024 hedef/kol). Esas aday: en düşük ortalama NLL'li çift; eşitlikte
   küçük grup indeksleri. Toplamsal tahmin: tek başına en düşük NLL'li iki
   farklı grup. Etkileşim: L(AB) − L(A) − L(B) + L(W4), birim nat/hedef.
   Bu belirli gruplar ve girişler için sonlu fark; tek katman nedenselliği değil.
3. Aday dondurulduktan sonra kabul pencerelerinde (2.048 hedef) seçilen çifti,
   toplamsal seçimi, önceki yerel skorlu 8 bloğu, her dört blokta biri
   kontrolünü, W4'ü ve W6'yı karşılaştır. Başarı için seçilen çift **hem W4
   hem düzenli kontrole karşı en az 0,05 nat/hedef** kazanmalı, yerel seçimden
   iyi olmalı ve düzenli kontrolden pencerelerin en az üçte ikisinde daha iyi
   olmalı. Toplamsal seçimle aynıysa çift etkileşimini ölçmenin ek üstünlüğü
   sayılamaz. Tüm sonuçları sakla.
4. Kabul başarısızsa bu aday için doğrulama metninde kayıp hesaplama. Geçerse
   aynı koşulları ve **özgün checkpoint'i** yeni test pencerelerinde değerlendir
   (4.096 hedef); aynı eşikleri uygula. Aynı corpus üzerinde ikinci araştırma,
   yayıma yeterli bir bağımsız tekrar değil. Her aşamada FP32 logits ve kimlikleri
   koru; kaybı NumPy FP64 ve CUDA CE ile her hedefte karşılaştır. Kalite
   ölçümü dense, bir projeksiyon matrisi GPU'da; JIT trafiği bu yoldan türetilmez.

Yalnız iki kapı da geçerse sabit adayla native bağlantı: yeni doğrulama
pencerelerinin ilkinde ve sonuncusunda ilk dört logit vektörü, batch=1,
GPU KV (her pencerede sıfırlanır), aynı 256/256 MiB selektif base oturumu.
Sekiz argmax ve 256.000 logit `atol=rtol=0.002` içinde eşleşmeli.
Sekiz W6 bloklu gerçek yol soğuk adımda tam 4.270.325.760, sıcak adımda
3.767.009.280 B hizalı ağırlık okuması yapmalı. Bu bir hız deneyi değildir.

Ek **keşifsel** tanı: ilk dörtlünün eğitim NLL'si görüldükten sonra, eski
başarısız profili doğrudan sınamak için yalnız sekiz seçim penceresinde
2×2 müdahale tanımlandı: W4, yalnız 0–1, yalnız 26–31 ve ikisi birlikte.
Hangi bileşenin kaybı artırdığını ve toplamın basit toplama ne kadar uyduğunu
ölçer. Bu dört kol, 28 çiftin sırasını, kabul eşiğini veya doğrulama
seçimini değiştiremez; bağımsız doğrulama ya da eşit-maliyet yarışması değildir.

## RTX 4090 sonucu: ortalama iyileşti, aday kabul edilmedi

Seçim metnindeki 37 kolun (W4 + 8 tekli + 28 çift) tamamı puanlandı.
En iyi çift grup 3 + grup 4, yani **12–19. bloklar** (sıfırdan numaralı).
En iyi iki tek grubu birleştirmek de aynı listeyi verdi. PPL: W4 341,42;
yalnız grup 3 249,61; yalnız grup 4 242,75; birlikte 20,84. Birlikte
NLL, iki etkinin basit toplamının öngördüğünden 2,142 nat/hedef düşük.
Dolayısıyla bu metinde etkileşim var, fakat 28 çifti taramak aday seçimi
açısından sekiz tekliyi sıralamaya ek bir kazanç sağlamadı.

**Kabul metni** (16 ayrı eğitim penceresi, 2.048 hedef, bu bir test PPL'si değil):

| Profil | PPL ↓ | Doğru top-1 / 2.048 |
|---|---:|---:|
| Tümü W4 | 16,5980 | 946 |
| Eski yerel-hata seçimi: 0–1 ve 26–31 | 309,5527 | 539 |
| Düzenli aralıklı sekiz blok | 79,3238 | 737 |
| Uçtan uca seçilen 12–19 (tekli sıralama da aynı) | **14,6851** | 975 |
| Tümü W6 | 12,0370 | 1.052 |

W4'e göre ortalama NLL kazancı +0,12245 nat/hedef (15/16 pencerede daha iyi);
eşit baytlı düzenli kontrole göre +1,68670; eski yerel seçime göre +3,04829.
Ancak düzenli kontrolü **7/16** pencerede geçti, önceden konmuş sınır **11/16**.
Düzenli kontrol eksi aday pencere NLL farkının medyanı −0,01155; en büyük
dört pozitif fark toplam net kazancın %97,64'ü. Ortalama PPL bu nedenle
tipik pencereyi temsil etmiyor. Aynı çift için iki ayrı batch dalının
logit dosyaları bayt bayt aynıydı. Profil **reddedildi**: yeni 4.096 test
hedefi tokenize edilip donduruldu ama puanlanmadı; özgün checkpoint bu
aşamada çalıştırılmadı. Aday için native trafik, canlı üretim, hız veya
bağımsız test başarısı iddiası yok. Mevcut canlı program değişmedi.

**Eski profil için keşifsel tanı** (yalnız 1.024 seçim hedefi): W4, yalnız
0–1, yalnız 26–31 ve ikisi birlikte PPL sırasıyla 341,42 / 9.692,09 /
273,06 / 279,02. W4'e göre ilk iki blok tek başına +3,34594 nat/hedef,
son altı blok tek başına −0,22344; etkileşim −3,32433, toplam −0,20183.
Son altı zaten W6 ise ilk ikisini eklemek yalnız +0,02161 nat/hedef getirdi.
Bu eğitim örneklerinde birlikte seçim W4'ten kötü değildi; önceki ayrı
testteki çöküşü tek bir bloğa veya evrensel bir sayısal hataya bağlamıyoruz.

## Kanıt ve tekrar

Ubuntu: `/home/ilkergalipatak/harpq-interactions.KlDTtd`. Ubuntu 24.04,
RTX 4090, sürücü 580.178.04, PyTorch 2.7.1+cu126, ext4/NVMe. Aynı doğrulanmış
paketler; TF32 kapalı, eager FP32, 128 giriş konumu, pencereler arası KV yok.
Seçim iki GPU geçişinde 19×8 ve 18×8 bağımsız batch satırı, kabul 6×16,
faktöriyel 4×8. İleri geçiş başına tüm 224 projeksiyon denetlendi. Zamanlama
deneyi değil; bağımsız tanı ve kabul süreçleri kısmen eşzamanlıydı.

Kaynak: protokol `f818d74`; deney ve ek tanı `7652f89`; olumsuz sonuçta
test ID'lerini açmadan durma kontrolü `d8f1c7f`. Kimlikler ve bütün hedef
kayıpları ham FP32 logits üzerinden CPU/FP64 ile doğrulandı. Küçük raporlar
Mac'te `build/mistral-interactions-evidence/`; ham ağırlık ve logits Git dışı.
Temiz kaynak kopyası giriş ID'lerini ve protokolü yeniden üretti; ham veriden
seçim, kabul ve tanı özetleri bayt bayt eşleşti. Mac ve Ubuntu'da 270/270
Python testi, smoke ve iki golden geçti. Test ID'leri bulunmayan bir dizinde
üç giriş noktası (ölç, denetle, native bağla) reddedilen adayı aynı açık
gerekçeyle durdurdu. Ortak native kontrol kodu için **eski** cal8 örneği
yeniden RTX 4090'da çalıştırıldı: 256.000 logit ve trafik raporu önceki
dosyalarla bayt bayt aynı. Bu, reddedilen **yeni** adaya ait bir ölçüm değildir.

| Dosya | SHA-256 |
|---|---|
| inputs/protocol.json | `e096efaaeac2a09bcdc5e28c28aceff10fc8572af516fcd7005de9e6cab47d9b` |
| search.json | `de16f6b0024af49eb133273856b91efea12eb492dc4ac9f726e92932e97254aa` |
| gate.json | `437bbc9d01e077f2e4f256953265649b5270ca3656b5cbe9f443392880eeb8fc` |
| diagnose.json | `41c620c1881134873deb89f41de50cf6dd93429ba20f55761f1b8433c4e94b52` |

Yalnız mevcut yerel varlıklarla, depo kökünde Bash:

```bash
set -e
export PYTHONPATH=src HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
prior=/home/ilkergalipatak/harpq-mixed.IZ5ueW
pilot=/home/ilkergalipatak/harpq-mistral.1EkKjY
assets=/home/ilkergalipatak/harpq-model-pilot.XXprIs
py="$assets/venv/bin/python"
lib="$prior/src/build/cuda/native/cuda/libharpq_torch_projection.so"
train=/home/ilkergalipatak/harpq-calibration.kDmHUl/collection/data/wikitext-2-raw-v1/train-00000-of-00001.parquet
out=$(mktemp -d -p /home/ilkergalipatak harpq-interaction-replay.XXXXXX)
"$py" scripts/freeze_mistral_interactions.py --train "$train" --test "$assets/assets/data/wikitext-2-raw-v1/test-00000-of-00001.parquet" --pilot "$pilot" --prior "$prior" --output "$out/inputs"
opts=(--root "$out" --prior "$prior" --pilot "$pilot" --library "$lib")
run_phase() { "$py" scripts/run_mistral_interactions.py "${opts[@]}" --phase "$1" --wave "$2"; }
audit_phase() { "$py" scripts/audit_mistral_interactions.py "$1" --root "$out" --prior "$prior" --output "$out/$1.json"; }
run_phase search 0; run_phase search 1; audit_phase search
run_phase gate 0; audit_phase gate
run_phase diagnose 0; audit_phase diagnose
# gate.json: passed=false. Bu sabit örnek için confirm veya native-confirm çalıştırma.
```
