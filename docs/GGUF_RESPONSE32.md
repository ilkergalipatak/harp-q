# Aynı iki Mistral isteğinde HARP-Q ve llama.cpp

Soru: 2 GiB sistem belleği ve 2.560 MiB GPU istemci tavanında HARP-Q'nun
kısa isteğe hızlı başlayan veya uzun isteği hızlı bitiren yolu, mevcut
llama.cpp Q4_K_M ve Q6_K'ye karşı nerede duruyor? [Ölçümden önce
belirlenen protokol](AUTH32.md#bir-sonraki-karşılaştırmanın-önceden-belirlenen-sınırları):
sabit WikiText-2 ID dosyasının 7. ve 31. satırları; 16 girdi; ilk EOS
veya en fazla 32 yeni token. İki motor aynı istemden kendi tokenlarını
serbestçe seçer. Eşit çıktı uzunluğu, aynı metin veya eşit kalite değildir.

**Donanım ve yöntem.** Ubuntu 24.04.4, Ryzen 9 7950X, RTX 4090 (sürücü
580.178.04), Samsung 980 PRO/ext4. HARP-Q CUDA toolkit 12.0.140,
Torch 2.7.1+cu126. llama.cpp CPU mmap + GPU: Q4 için 14, Q6 için 10/33
katman, 8 CPU iş parçacığı, bağlam kapasitesi 256; istek batch 1.
Her istemde Q4/Q6/Q6/Q4; ayrı süreç, swap yok, modelin dosya sayfaları
soğuk, ısınma yok. Tek model istemcisi, gerçek CUDA tahsis denemesi
(16 MiB başarılı, 2.561 MiB reddediliyor, 16 MiB başarılı), Linux cgroup
zirvesi ve OOM olayları kontrol edilir. Zaman, süreç başlatmadan token
hazır olana kadardır. llama.cpp 16 girdiyi birlikte, HARP-Q 8+8 işler.
Motorlara aynı tavanlar uygulanır; hesap yerleşimi ve veri biçimi aynı
değildir. HARP-Q süreleri aynı makinedeki **önceki sabit seriden** gelir;
iki motor aynı zamanlama bloğunda iç içe çalıştırılmadı.

**İkincil kalite kontrolü.** Ayrı, süre ve bellek kıyasına dahil olmayan
süreçte aynı GGUF ve katman yerleşimiyle dört geçmiş yeniden skorlanır:
iki gerçek HARP-Q geçmişi ve motorun kendi iki geçmişi. Her biri iki
farklı gelecek dolgusu ile iki kez; kullanılan konumlardaki 32.000
skorun dolgudan etkilenmediği doğrulanır. Girdi yalnız prompt ve son
üretilen hariç geçmiş çıktılardır. Ortak HARP-Q geçmişinde özgün
Mistral'ın FP32 skorlarıyla greedy eşleşme ve KL(özgün‖aday) hesaplanır.
Kendi geçmişinde toplu referansın argmax'ı tek-tokenlı gerçek üretimle
karşılaştırılır; bir fark çıkarsa saklanır. Bunlar corpus PPL veya
görev doğruluğu yerine geçmez.

## Sekiz kontrolün sonucu

Sekiz llama.cpp ve önceki 12 HARP-Q koşusunun **hepsi 32 token**
üretti. Dolayısıyla ortak uzunlukta ölçülen süre burada gerçek bitiş
süresiyle aynı. A/B'de her motor kendi token dizisini yeniden üretti.
Her hücre **ilk token / 31 devam aralığının medyanı / 32. token** (s).
HARP-Q sütununa uzun isteği daha erken bitiren tam doğrulama yolu kondu;
ilk-tokenı en erken veren yardımcılı yol bile 11,70–11,72 s idi.

| İstem, tekrar | HARP-Q W4, tam doğrulama | llama.cpp Q4_K_M | llama.cpp Q6_K |
|---|---:|---:|---:|
| 7, A | 16,231 / 2,935 / 107,223 | 3,452 / 0,620 / 23,104 | 4,732 / 0,992 / 35,963 |
| 7, B | 16,282 / 2,941 / 107,463 | 3,881 / 1,119 / 38,242 | 4,709 / 1,010 / 36,542 |
| 31, A | 16,282 / 2,938 / 107,342 | 3,925 / 1,182 / 40,349 | 5,299 / 1,621 / 55,986 |
| 31, B | 16,236 / 2,932 / 107,193 | 4,428 / 1,544 / 52,611 | 5,055 / 1,768 / 60,411 |

İlk tokenda ve bitişte iki kontrol de HARP-Q'nun üç yolunu dört
karşılaştırmanın tamamında geçti. En hızlı bitiren HARP-Q süresinin
Q4 süresine oranı 2,04–4,64; Q6'ya oranı 1,77–2,98. Q4 her zaman
Q6'dan hızlı değildi (7/B). Geç koşularda dalgalanma var; hiçbir
örnek atılmadı. Linux sürecinin sıcak decode başına ortalama blok
okuması Q4 tekrarlarında 2,442–2,447 GB, Q6'da 4,045–4,046 GB
(ondalık). HARP-Q'nun sabit hizalı paket okuması 3,255 GB/token.
GGUF'nin bu sayacı HARP-Q'nun paket sayacıyla aynı ölçü değil.
Q6 daha çok süreç blok baytıyla daha erken bitebildi: salt bayt
saymak gecikmeyi açıklamaz. Bu koşular disk servis süresi, CPU çekirdek
maliyeti ve GPU beklemesini iki motor için ayrıştırmıyor.

### Kalite: aynı geçmişte aynı skor sorusu

Toplu 128-konum skorlama, farklı gelecek dolgularıyla aynı geçmiş
skorlarını verdi. Buna rağmen kendi akışını yeniden hesaplarken Q4'te
istem 31'in **7. ve 26.**, Q6'da istem 7'nin **7.** adımında gerçek
greedy seçimden ayrıldı. Eski süre ve skor dosyaları korunarak ikinci
bir **zamanlama dışı** kontrol yapıldı: aynı llama.cpp kitaplıkları ve
14/10 katmanla tam 16-token prefill, ardından tek-token KV adımları;
yalnız son konumun 32.000 sonlu FP32 skoru çıkarılır. Her geçmiş
ayrı yeni süreçten başlar. Bu hesap gerçek motorun ayrı ayrı ürettiği
**4×32 kararın 128/128'ini** yeniden verdi. Dolayısıyla aşağıda
GGUF için bu artımlı skorlar kullanılır. Bu farkı belirli bir CUDA
kernel'ine veya tek başına yuvarlama hatasına atfetmedik.
Yeni derlenen **aynı** programı eski toplu kipinde yeniden çalıştırınca
iki GGUF'nin toplu skor dosyası da eski programla bayt bayt aynı çıktı.
Dolayısıyla gözlem yalnızca eski/yeni program ikililerinin farklı
olmasına bağlanamaz; aynı ikili içinde iki yürütme düzeni farklı sonuç verdi.

| Aynı HARP-Q geçmişinde özgün Mistral'a göre | İstem 7: aynı seçim / 32 | İstem 31: aynı seçim / 32 | Ortalama KL, istem 7 / 31 (nat) |
|---|---:|---:|---:|
| HARP-Q W4 | 21 | 23 | 0,60812 / 0,38774 |
| llama.cpp Q4_K_M | 31 | 31 | 0,01539 / 0,01578 |
| llama.cpp Q6_K | 30 | 30 | 0,00381 / 0,00381 |

Q6'nın olasılık dağılımı iki istemde de özgün modele en yakındı;
Q4'ün tam greedy eşleşmesi birer fazla. İki ölçüt farklı şeyler
ölçüyor. Burada 64 konum ve **iki** istem var; metin HARP-Q tarafından
üretildiği için doğal bir test korpusu da değil. Bu karşılaştırma bir
makale düzeyinde kalite sonucu değildir.

**Geliştirme kararı.** Mevcut, yalnız o ana kadarki tokenlara bakan
2–4 token son-ek eşleşme kuralı her iki ölçülmüş HARP-Q geçmişinde
aynen tekrar edildi. İstem 7'de bir taslak token önerildi, hiçbiri
kabul edilmezdi (31 → 31 geçiş); istem 31'de 11 önerinin 8'i kabul
edilirdi (31 → 23). [Önceki bağımsız istekte](SUSTAINED_MISTRAL.md)
de 31 → 31 idi. Bunlar **çevrimdışı** sayımlar. Sonraki aday, bir
SSD paketini birden çok nedensel doğrulama satırında kullanıp yalnız
doğrulanmış tokenları yayımlamak. İlk deneyde iki istemi de tut;
reddedilen taslak KV'sini geri al, gerçek lojit/greedy eşliğini ve
SSD/H2D baytlarını doğrula. Hiç tasarruf beklenmeyen istemi çıkarma.
Bu ölçümde çalışan bir spekülatif hızlanma veya varsayılan politika yoktur.

**Bir sonraki mekanizma deneyi için donmuş kapı.** İki istem, 2 GiB
zarf ve yardımcılı talep yolu korunacak; her istemde seri/hedef-aday,
sonra aday/seri. Her token için özgün seri W4 hedefinin kararını ve tüm
skorlarını kontrol et (`atol=rtol=0.002`), önerinin ilk reddinde kalan
KV'yi geçersiz kıl ve önceki kabul edilen KV'yi GPU'da tut. İstem 7'de
31, istem 31'de 23 gerçek decode ağırlık geçişi ve manifestten hesaplanan
SSD/H2D toplamları bekleniyor. Aynı koşuldaki iki tekrarda da istem 31
tamamlanmasında en az %5 azalma ve istem 7'de en fazla %5 gerileme
olmadan hız kapısını geçti deme. Bunlar önceki geçmişleri görülen iki
mekanizma vakasıdır; olumlu sonuç başka istemlerde yeniden sınanmalıdır.

## Tekrar

Ubuntu kanıt kökü ve komutlar (çıktılar yeni olmalıdır):

```bash
R=/home/ilkergalipatak/harpq-cross32.uzZwnC
B=/home/ilkergalipatak/harpq-budget.RfLvEi
P=/home/ilkergalipatak/harpq-response32.1FJege/proof
I=/home/ilkergalipatak/harpq-upper-test.IIZMMv/inputs/ids.npy
C=/home/ilkergalipatak/harpq-sustained.5kbMvU/src/build/sustained-control
PY=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
cd "$R/verified"
export PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
"$PY" scripts/audit_gguf_response32.py --root "$B" --ids "$I" --control "$C" \
  --measured "$P/measured.json" --out "$R/replay-timing.json"
H=$(sha256sum "$R/replay-timing.json" | cut -d' ' -f1)
"$PY" scripts/gguf_response_scores.py audit --root "$B" --ids "$I" --control "$C" \
  --timing "$R/replay-timing.json" --sha256 "$H" --proof "$P" --output "$R/scores" --report "$R/replay-scores.json"
S=5d74a75d52dbeea412d45f9c5c2660023cc32a31fea44fd9ba35fb57fc76dc7d
"$PY" scripts/gguf_incremental_scores.py audit --root "$B" --ids "$I" --proof "$P" \
  --experiment "$R" --scorer "$R/incremental-control" --scorer-sha "$S" \
  --out "$R/incremental" --report "$R/replay-incremental.json"
```

Yeni zamanlama için [özel fixture](REPAIRED_ENVELOPES.md) ile yeni bir kök
ve deney checkout'unda `build/sustained-control` için yukarıdaki sabit
programı kullan. `scripts/gguf_response32.py --root YENİ_KÖK --ids "$I"`
sekiz koşuyu başlatır; var olan sonuçların üzerine yazmaz. Yeni kalite
çalışması için `audit` yerine `score`, yeni bir çıktı dizini ve rapor yolu
verilir. Ağırlık, ham skor ve büyük benchmark dosyaları Git dışındadır.
Artımlı skor aracının kaynağı `fc8d6b9` (yalnız kontrol programıdır);
[aynı GCC12 derleme tarifi](CONSTRAINED_W6.md#tekrar-ve-iz-sürme) ile
ayrı bir dosyaya derlenir. Zamanlama aracı eski sabit ikilidir. İkisinin
bağlandığı beş llama/ggml kitaplığı `controls.sha256` ile kontrol edildi.
Kaynak `14a85b6` zamanlamaları; denetçiler `00c1da1` ve `fc8d6b9`.
Mac ve Ubuntu'da 395'er Python testi, smoke, demo ve iki golden geçti.
Sekiz GGUF zamanlaması ve iki skorlama kipi gerçekten Ubuntu GPU/CPU
hibrit yolunda çalıştı. HARP-Q CUDA kernel'inde değişiklik yok.

Rapor SHA-256: zamanlama `b9dc7bad17472aa7c2f49882384fee606932af1355d0fc78dc1dfae193cc21de`;
toplu skor `415dec59c8eb77ac14c762bcf6100d4e0fccf78e3769b0b1831abe61a29b6fcc`;
artımlı skor `0acc8d24e7cc5627679388be148075299945bd3fcdfcdd7a04a7f1c236d59654`.
