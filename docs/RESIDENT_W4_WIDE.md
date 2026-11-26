# Yerleşik W4: dört aktivasyonu tek seferde okuyan CUDA adayı

**Ön kayıt.** Bu deney [gerçek statik W4 ölçümündeki](RESIDENT_W4.md)
%85 hedefine yöneliktir. SSD'den gelen tek aşamalı paket çekirdeğiyle
karıştırılmamalı: bu kez iki sıkıştırılmış aşama GPU'da zaten hazırdır.
Tam modeli GPU'ya yüklemek bir seçenek veya önkoşul değildir.

Yalnız üç tam Mistral şekli, batch=1, 128×128 tile, grup 128, prefix=2
ve 16 bayta hizalanmış FP32 girdi. Thread başına bir bayttaki dört
int2 kodu (her iki aşamadan) ve dört FP32 aktivasyon. Dört bağımsız
akümülatör, genel çekirdeğin 256 mantıksal thread'inin FMA sırasını korur.
Fiziksel olarak satır başına 64 thread; blok başına dört satır.
Hizalanmayan görünüm, diğer prefix, geometri ve çok tokenlı yollar
genel çekirdekte kalır. Format, hassasiyet, önbellek ve JIT politikası değişmez.

Daha önce dondurulan üç şekil, veri SHA'ları, ggml b6000 Q4_0 ve Q4_1,
altı dengeli sıra, sıcak ve L2'yi aşan dönüşümlü bankalar **aynı**.
Her bankada tüm satırlar bağımsız tamsayı referansına tam eşit olmalı.
Ayrı bir CUDA testi kesirli aktivasyonlar, bağımsız FP16 ölçekleri ve
opsiyonel bias ile hizalı ve hizasız girdileri üç şeklin **her satırında
bit düzeyinde** karşılaştırır. İzde her HARP aralığında beklenen geometride
tam 256 yeni kernel çağrısı ve sıfır kopya şart. Statik kollarda aktivasyon
hazırlığı ayrıca ölçülür. Her şekil × çalışma biçimi için, iki statik
çarpmadan hızlı olanının cihaz süresi / HARP süresi altı sıranın
her birinde ≥0,85 ve saat kontrolleri geçmeden o hücre başarılı değildir.
Tüm metrikler raporlanır; eski genel ölçüm tarihsel bağlamdır, taze eş değil.

Deney anahtarı varsayılan olarak kapalıdır. Ölçülen çekirdek hakkında
uçtan uca token hızı, dil kalitesi veya GGUF'a genel üstünlük iddiası yapılmaz.

Ön kayıt ve negatif iz testi: `5a71300`. Yeni, boş bir hedef yoluyla Ubuntu'da:

```sh
bash scripts/run_resident_w4.sh /home/ilkergalipatak/harpq-scaling.jt8xOD "$PY" "$NEW_STUDY" --wide
PYTHONPATH=src:scripts "$PY" scripts/audit_resident_w4.py "$NEW_STUDY" "$NEW_AUDIT" --wide
```

İlk komut testleri açık Release/SM89 ile derler. Herhangi bir CUDA testinin
atlanması yürütmeyi durdurur; bir iz dosyasının dışa aktarılması başarısız
olursa ölçümün üstüne yazılmaz. Ana model paneli ve yoğun referans
çalışırken bu komutu çalıştırma.

## RTX 4090 sonucu: altı koşuldan biri %85 eşiğini geçti

Ölçülen kaynak `52f041d`, Ubuntu 24.04.4, RTX 4090/SM89, sürücü
580.178.04, CUDA 12.0.140, Release, G++12. Gerçek ggml b6000 Q4_0 ve
Q4_1 kütüphaneleri kullanıldı. 33/33 native test atlanmadan, 497 Python
testi ve iki golden kontrolü geçti. Her bankadaki bütün satırlar üç hesapta
da tam sayı referansıyla eşleşti. İz her HARP aralığında özel çekirdeğin
256 kez gerçekten çalıştığını doğruladı.

| Çıktı × girdi | Aynı matris: medyan [min–maks] | L2'yi aşan bankalar: medyan [min–maks] |
|---|---:|---:|
| 4.096 × 4.096 | %47,67 [44,44–48,06]¹ | %81,01 [74,97–81,22] |
| 14.336 × 4.096 | %40,53 [40,08–42,75] | **%99,74 [98,33–101,59] — geçti** |
| 4.096 × 14.336 | %36,41 [35,28–37,78] | %75,58 [73,79–76,53] |

Payda her tekrarda daha hızlı statik çarpmadır; Q8_1 aktivasyon hazırlığı
dahil değildir. Her hücrede altı ayrı sıra var. ¹ Kare/sıcak koşulda bir
sıra saat kontrolünü geçmediği için resmi karar “saatler nedeniyle
belirsiz”; gözlenen altı oran da %85'in altında. Diğer beş hücrede
saatler 6/6 eşleşti; bunların dördü eşik altında kaldı.

Geçen koşulda bir çarpmanın medyan cihaz süresi: HARP-Q **37,931 µs**,
Q4_0 **37,847 µs**, Q4_1 **41,689 µs**. Aynı sayıda ağırlığı olan
ters şekil yalnız %75,58 verdi. Tek bir şeklin başarısı genel W4 kabulü
değildir. Veriler önceden GPU'da: SSD okuma, aktarım, KV veya uçtan uca
üretim zamanı ölçülmedi. Aday varsayılan olarak kapalı kalır.

Ubuntu `harpq-wide-w4.dsYivM/study/audit.json`, SHA-256:
`d2c800c33a52343585f7212c2ad7b05730a770b2e4feaeecc14e2b181533da31`.

**Eğitilmiş ağırlıklarla ayrı sayısal kontrol.** Statik karşılaştırma
tamamlanınca, aynı arşive bağlanan küçük bir yürütücü Layer 0 `q_proj`,
`up_proj` ve `down_proj` matrislerini tek tek alır. Girdileri rastgele
değildir: mevcut paketli W4 yolu “The sky is” isteminin dört ID'sini gerçek
Mistral bloğunda GPU KV ile işler; son konumdaki gerçek aktivasyonlar ve
üç çıkış saklanır. Her matris için W2/W4/W6/W8'in tamamı NumPy ile
`atol=rtol=0.0002` içinde, hizalı/hizasız yerleşik sonuçlar ise bit düzeyinde
aynı olmalıdır. W4 ayrıca paketli bloğun kendi çıktısıyla karşılaştırılır.
Nsight, sekiz çağrı arasında yalnız hizalı W4'ün yeni çekirdeği kullandığını
her şekil için doğrular. Bu **bir bloktaki üç matrisin** sayısal doğrulamasıdır;
tam modelde yeni bir hız, kalite veya bellek sonucu değildir.

```sh
g++-12 -std=c++17 -O2 -Wall -Wextra -Werror scripts/wide_trained_probe.cpp -I native/include \
    "$NEW_STUDY/build/native/cuda/libharpq_progressive_gemv.a" "$NEW_STUDY/build/native/libharpq_native.a" \
    -lcudart -o "$PRIVATE_PROBE"
PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1 \
    "$PY" scripts/check_wide_trained.py "$NEW_STUDY" "$MATCHED_PACKET_STUDY" "$PRIVATE_PROBE" "$NEW_OUTPUT"
```

**Eğitilmiş matris sonucu:** Kaynak `fe733fa`, girdi ID'leri
`[1, 415, 7212, 349]`. Üç matris × dört hassasiyetin hepsi geçti.
Tüm satırlarda hizalı ve hizasız yürütme bit düzeyinde aynıydı. NumPy'ye
en büyük mutlak fark q/up/down için sırasıyla 1,91e-6 / 2,38e-7 /
5,59e-9; gerçek W4 paket çıktısına karşı en büyük fark 9,54e-7.
Üç ayrı CUDA izi her matrisin sekiz çağrısından yalnız hizalı W4'te
özelleştirilmiş çekirdeği gördü. Bu deneme gerçek eğitilmiş ağırlıklarla
sayısal kontroldür; yukarıdaki hızlar ise kontrollü test matrislerinindir.
`trained/summary.json` SHA-256:
`6f99bf471a90410bc95125d28095da2e0d63633e19646047e3944f52c0bba89a`.
