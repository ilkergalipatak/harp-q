# Mistral-7B: ilk token ve tamamlanma süresi için üç doğrulama politikası

[Dört tokenlık deneyde](AUTH_WORKER.md) hızlanan yolun yeni istemlerde ve
uzun yanıtlarda ne yaptığını ölçüyoruz. Araştırma sorusu şu: açılışta
tam dosya doğrulaması yapan sistem daha geç başlasa da devam tokenlarında
farkı kapatıyor mu; kapatıyorsa **gerçek ölçülen** hangi tokenda?

## Önceden seçilen koşullar

Kısa çalışmanın yayımlandığı `12ed51a` kontrol noktasında iki istem ve
deneme sırası sabitlendi. Aynı dondurulmuş 64×65 dosyasında 7 ve 31
(sıfır tabanlı) satırlarının ilk 16 tokenı kullanılır. Bunlar yeni
**zamanlama** istemleri, yeni kalite test kümesi değil. Her istem için
hızlandırılmış tam tarama / seri talep / tek yardımcılı talep ve tam
tersi. Özel soğuk kopya, ısınma yok, ayrı süreç; batch 1, iki sekizli
prompt grubu. EOS veya en çok 32 greedy çıktı. Erken EOS veren istem
atılmaz. Üç yol da ağırlıkları hesaba ihtiyaç duyuldukça taşır; tam
tarama, açılışta diskteki dosyaları kontrol eder, modeli GPU'ya koymaz.

Tek Ubuntu 24.04.4 makinesi, Ryzen 9 7950X, RTX 4090, sürücü 580.178.04,
CUDA toolkit 12.0.140, Torch 2.7.1+cu126, Samsung 980 PRO/ext4. Her
istemci 2.560 MiB GPU ve 2 GiB swap'siz sistem belleğiyle sınırlı;
256 MiB GPU paket cache'i, 256 MiB kompakt RAM paket cache'i, dört
256 KiB pinned yuva. İleri geçiş başına 4 GiB hizalı ağırlık okuma
tavanı, W4/W6 adayları. Eski kütüphaneler, çalışma hızı seçenekleri
ve model ailesi [kısa deney](AUTH_WORKER.md) ile aynıdır.

## Doğruluk ve kalite ayrı sorular

1. **Yürütme.** Manifestten her ileri geçişin W2/W4/W6/W8 okuma
   teklifleri yeniden hesaplanır. Seçilen prefix, gerçek SSD/H2D,
   cache, kaynak açma ve grup sayıları, GPU KV, model ve kütüphane
   özetleri kontrol edilir. Aynı istemde altı çıktının logits dosyaları
   bayt bayt aynı olmalıdır. Zamanlama bittikten sonra ayrı RTX
   sürecinde KV paylaşmadan tam nedensel yoğun kuantize referans
   hesaplanır. Her konumda argmax eşitliği ve 32.000 skorda
   `atol=rtol=0.002` sınırı aranır.
2. **Özgün modele yakınlık (ikincil, betimsel).** Başka bir süreç, yerel
   özgün Mistral projeksiyonlarını yeniden kuantize etmeden FP32'ye
   yükseltir. HARP-Q'nun gerçekten ürettiği token geçmişinde her çıkış
   için özgün modelin greedy seçimi, üretilen tokenın özgün sırası ve
   iki dağılımın KL sapması hesaplanır. İlk farklı seçimden sonrası
   **ortak verilen geçmişte** değerlendirmedir, bağımsız serbest
   üretim eşleşmesi değildir. Bu iki istemden corpus PPL veya görev
   başarımı çıkarılmaz; referans süreçlerinin süresi performans
   sonuçlarına eklenmez.

### Neden önbellek seçimini ayrıca sınırlandırıyoruz?

Tek yoğun isteğin bir devam tokenında W4 projeksiyon paketlerinin her biri
bir kez gerekir. Soğuk ilk geçişteki benzersiz mantıksal paket baytı
`P`, geçişler arasında ağırlık saklayan GPU ve RAM bütçeleri `G,R`
ise ideal seçim dahi SSD'den en az `max(0,P-G-R)` mantıksal bayt,
GPU'ya en az `max(0,P-G)` ağırlık baytı getirmelidir. Bu iyimser sınır
paket bölünmezliğini, hizalamayı ve seçim/değiştirme maliyetini yok sayar.
Ölçülen hizalı bayttan ilk sınırı çıkarmak, azaltılabilecek **bayta
üst sınırdır**; gecikmeye veya SSD aygıtının iç trafiğine sınır değildir.
Paket biçimi/hassasiyeti, cache belleği, model, istek sayısı veya CPU'da
hesap değişirse hesap da değişir. Pinned yuvalar yalnız taşıma içindir;
aktif KV bir ağırlık cache'i değildir. Seçili uzmanların farklı olduğu
MoE'de bütün modelin boyutunu bu formülde kullanmak yanlış olur.

## Gözlenen 12 soğuk koşu

İki istem de iki sırada ve üç yolda 32 token sınırına ulaştı; erken EOS
veya OOM yok. Her hücre **ilk token / 31 devam aralığının medyanı /
32. token**, süreç açılışından ölçülen uç noktalarla, saniye. A ve B
ayrı süreçlerdir; istek düzeyindeki bağımsız girdi sayısı ikidir.

| İstem, sıra | Hızlandırılmış tam tarama | Seri talep | Yardımcılı talep |
|---|---:|---:|---:|
| 7, A | 16,231 / 2,935 / 107,223 | 13,210 / 4,186 / 142,950 | 11,696 / 3,484 / 119,691 |
| 7, B | 16,282 / 2,941 / 107,463 | 13,233 / 4,186 / 142,983 | 11,722 / 3,488 / 119,858 |
| 31, A | 16,282 / 2,938 / 107,342 | 13,224 / 4,178 / 142,760 | 11,698 / 3,485 / 119,718 |
| 31, B | 16,236 / 2,932 / 107,193 | 13,229 / 4,179 / 142,756 | 11,716 / 3,494 / 120,010 |

Her dört karşılaştırmada da ilk token yardımcılı talepte en erken,
32. token tam taramada en erken geldi. Tam taramanın gerçek kümülatif
süresi seri talebi dördünde de **4. tokenda**, yardımcılı talebi ise
sırasıyla **10, 10, 10 ve 9. tokenda** ilk kez geçti. Geçiş noktaları
tek-token medyanlarından tahmin edilmedi. Bu iki istemden genel “9
tokenda politika değiştir” kuralı çıkmaz: aynı istek içinde yol değişimi
denenmedi, farklı donanım veya rakip motor bu seride zamanlanmadı.

Yardımcılı talebin seri talebe göre **medyan devam gecikmesi azalması**
aynı satır sırasında %16,78 / %16,67 / %16,59 / %16,40. Açılış
oturumuna atfedilen süreç blok okuması seri ve yardımcılı talepte
24.518.656 B, tam taramada 7.614.697.472 B. Buna karşın ileri geçişlerin
paket trafiği aynıdır: istek başına 107.954.831.360 B hizalı okuma ve
113.814.745.088 B ağırlık H2D (iki prefill, 31 decode). Her koşuda
47 konum için son KV 12.320.768 B, GPU'da. Bunlar 33 kez farklı
ağırlık okunduğu anlamına gelmez: yoğun modelde çoğu paket sonraki
tokenda yeniden gerekir. Bunlar SSD NAND veya tüm PCIe aygıt sayaçları değil.

**Yürütme geçti, özgün modele eşit kalite çıkmadı.** Her istemin altı
native skor dosyası bayt bayt aynı. Ayrı yoğun W4 referansına karşı her
iki istemde 47/47 argmax ve üretilen 32/32 token eşleşti. 47×32.000
skorda en büyük mutlak fark, istem 7: 0,00030137'den; istem 31:
0,00005675'ten küçük. Özgün kaynak ağırlıklarıyla HARP-Q'nun geçmişi
koşul verildiğinde ise sırasıyla **21/32 ve 23/32** seçim aynıydı.
İki istemde de **ilk** çıktı farklıydı (HARP-Q seçimi özgün modelde
sırasıyla 2. ve 7. sırada). Ortalama KL(özgün‖W4) sırasıyla 0,6081
ve 0,3877 nat. Bunlar bağımsız üretilen dizilerde sırasıyla 21 ve 23
tokenın aynı olduğu veya genel dil kalitesinin korunduğu anlamına gelmez.

**Bellek kararı.** 372 sıcak tek-token geçişinin her birinde aynı profil:
P=3.708.235.776 B; her iki cache 268.435.456 B. Gerçek hizalı okuma
3.254.968.320 B, mantıksal okuma 3.172.580.232 B; iyimser SSD alt sınırı
3.171.364.864 B. Bu düzende yalnız cache seçimiyle kurtarılabilecek
hizalı bayt **en fazla 83.603.456 B/token (%2,57)**, mantıksal bayt
en fazla 1.215.368 B. Gerçek ağırlık H2D 3.440.828.416 B; onun
azaltılabilir kısmı en fazla 1.028.096 B (%0,030). Bunlar ölçülen
runtime'a yeni bir cache eklenerek elde edilmiş kazançlar değildir.
Sırada, eldeki GGUF'larla eşit tavan ve aynı istemler, ardından gerçek
MoE bloğunda kullanılmayan uzmanlara ait trafiğin ölçülmesi var.

### Bir sonraki karşılaştırmanın önceden belirlenen sınırları

[Bu protokolün gerçekleşen sonuçları ve artımlı kalite kontrolü](GGUF_RESPONSE32.md).

Eldeki ayrı, tek bağlantılı GGUF dosyaları Ubuntu'da
`/home/ilkergalipatak/harpq-budget.RfLvEi/fixtures/q4.gguf` (4.368.439.488 B)
ve aynı kökte `mistral-q6_k.gguf` (5.942.065.344 B). Her dosyayı
projenin sabit SHA'sıyla doğrula. Önceki dört-tokenlık `prefix-control`
yerine [doğrulanmış EOS/32 aracını](SUSTAINED_MISTRAL.md) kullan (SHA-256
`cef429d222b2e2ab75e6f35caee3cddf32d13cbb6252dbffd447ba2a54cc9b31`).
Sırasıyla satır 7 ve 31; her birinde Q4/Q6/Q6/Q4, 14/10 GPU katmanı,
batch 1, aynı 2 GiB / 2.560 MiB, her seferinde soğuk özel kaynak.
Yeni çıktı adları, EOS/32 dâhil tüm örnekler, serbest greedy üretim.
HARP-Q ve GGUF'nin tokenları ayrışabilir: ilk-token, gerçek bitiş ve
iki isteğin ürettiği en kısa ortak **uzunluktaki** (ortak metin değil)
gecikme ayrı raporlansın. Tek tokenda EOS varsa devam medyanı yoktur.
Yeni kontroller önceden ölçülmüş HARP-Q ile tarihsel karşılaştırmadır;
makalede zaman sırası etkisini dışlamak için motorları aynı blokta
ters sıralı olarak yeniden ölçmek gerekir.

## Tekrar ve kanıt dizinleri

```bash
R=/home/ilkergalipatak/harpq-response32.1FJege
B=/home/ilkergalipatak/harpq-budget.Q3WGPJ
W=/home/ilkergalipatak/harpq-authclock.wDE0M9
I=/home/ilkergalipatak/harpq-upper-test.IIZMMv/inputs/ids.npy
REF=/home/ilkergalipatak/harpq-native-extent.psIVkZ/src/build/e/native/cuda/libharpq_torch_projection.so
P=/home/ilkergalipatak/harpq-mistral.1EkKjY
SO=native/cuda/libharpq_torch_projection.so
export PYTHON=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
export PYTHONPATH=src:scripts HF_HUB_OFFLINE=1
cd "$R/verified"
# Yeni zamanlama için B yerine yeni özel fixture kullan; önceki örneklerin üstüne yazma.
"$PYTHON" scripts/sustained_auth.py --root "$B" --ids "$I" --serial "$W/serial/$SO" --helper "$W/helper/$SO"
# Mevcut 12 ham örneği doğrulamak için yalnızca bu komut yeterli. NEW_OUTPUT mevcut olmamalı.
bash scripts/finish_sustained_auth.sh "$B" "$I" "$REF" "$W/workers.json" "$P" "$R/new-proof"
# Onaylanmış measured.json SHA-256 ile, yalnız sıcak tek-token geçişleri:
MEASURED_SHA=521bdb2ab382b3ed8cccd7fb7f27a1dba1471985cbc6abdcfe95963667583c51
"$PYTHON" scripts/audit_dense_cache_floor.py --root "$B" --measured "$R/new-proof/measured.json" \
  --sha256 "$MEASURED_SHA" --out "$R/new-proof/cache-floor.json"
```

Her çalışmada `scope.json`, olay zamanları, sayaçlar ve `logits.npy`
saklanır; ağırlık ve büyük çıktılar Git'e alınmaz. `measured.json`
kümülatif gerçek zamanları ve sıralama değişimlerini, `quality.json`
özgün model karşılaştırmasını içerir. Zamanlama/özgün kontrol kaynakları
`499fd3f` / `5c57ecc`; CPU bayt analizi `16d1a44`. Çalışılan ağacın
348 kaynak dosyası Git sürümüyle özet üzerinden karşılaştırıldı.
Kuantize referans makbuzu `2fe5fca66a1364402b447f65271e6521c67d96fc2022b0c8b778967f484e9782`;
özgün kalite raporu `2623869eb352c7c03b04e58595efca54cbfb00aeec020f9cc4b8ca0cafff8dbe`;
cache sınırı `a46e86eb3d93924c677a182eb40aff8506afbee349576b3d6505e8aa2adbdb9a`.
Temiz Ubuntu kaynak ağacındaki CPU denetçileri ilk iki ana raporu bayt
bayt yeniden üretti. Mac ve Ubuntu'da 390'ar Python testi, smoke, demo ve
iki golden kontrolü geçti. Mac'te CUDA kapalı native kontrolde 13 test
geçti; 20 platform testi açıkça atlandı. Süre ölçümleri ve referanslar
bittikten sonra Ubuntu'da CUDA/SM89 ve io_uring açık her iki sürümde
(seri, tek yardımcı) 33/33 native test yeniden geçti, atlama yoktu.
