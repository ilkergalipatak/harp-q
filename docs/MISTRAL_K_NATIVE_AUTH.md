# Mistral-7B: aynı GPU açılımında ilk okuma doğrulamasını örtüştürmek

**İç karşılaştırmada ilk token iki bütçede de yaklaşık %18 daha erken geldi.**
Önceki [48 token deneyinde](MISTRAL_K_CURVE_48.md) darboğaz başlangıçtı.
Burada değişen tek işlem, ilk okunan çerçevenin SHA-256 özeti ile gövdesinin
SHA-256 özetinin iki işçide hesaplanması. CRC32C, bağımlılık zinciri,
başlık, dolgu ve manifest özeti yine doğrulanıyor. Bütün işler bitmeden
aynı okuma tamponu yeniden kullanılmıyor. Yeni projeksiyon veya sonraki
token için **soğuk önden okuma yok**; [önceki OOM veren
birleşim](MISTRAL_K_COLD.md) yeniden denenmedi. Sıcak yoldaki önden okuma
politikası iki kol için aynı.

| Host sınırı | İlk token: seri → paralel | İlk forward: seri → paralel | İlk token kazancı | Çiftler |
|---|---:|---:|---:|---:|
| 2 GiB | 9,465 → 7,798 s | 6,281 → 4,611 s | %17,62 | 4/4 |
| 4 GiB | 9,823 → 8,087 s | 6,635 → 4,850 s | %17,67 | 4/4 |

2 GiB'de tüketicide sıcak ortalama/p95 seri 787,14/824,41 ms, paralel
772,89/810,14 ms. 4 GiB'de seri 143,18/233,98 ms, paralel
129,83/211,92 ms. **Sıcak yürütmede SHA politikası değişmiyor**; bu farkı
sıcak doğrulamanın hızlanması diye yorumlamıyoruz. Önceden kullanılan iç
eşik: her bütçede dört ilk-token çifti de hızlı, toplam ortalama kazanç
≥%10, sıcak ortalama ve p95 oranı ≤1,05, doğruluk ve bellek geçerli.
Çift bazında ilk-token kazançları %15,91–18,67 / %16,49–20,16.

## Gerçekten aynı işi mi yaptılar?

Her istekte tam modelin 224 decoder projeksiyonu **ihtiyaç anında**, aynı
480 çerçeveden açıldı. Soğuk projeksiyon okuması 4.187.357.184 bayt.
2 GiB'de tekrar okunacak 116 çerçeve için 61.248 bayt özet saklandı;
her sıcak adımda aynı 116 çerçeve / 1.916.223.488 bayt yeniden doğrulandı.
4 GiB'de ağırlıklar ilk kullanımdan sonra RAM/GPU'ya sığdığı için sıcak
dosya okuması ve tekrar doğrulaması sıfırdı. Her kolda sekiz seçimin
32.000 skorunun dosya özeti önceki aynı hesapla **bit bit aynı**; yerleşim,
aktif GPU KV, her adımdaki CPU ve GPU işler listesi ve PyTorch bellek
sayaçları da eşleşti. 16 normal bitiş; OOM yok.

Fiziksel RTX 4090 GPU 0, Windows 610.88, WSL2 Ubuntu/ext4, Threadripper
PRO 9955WX, PyTorch 2.7.1+cu126, TF32 kapalı, batch 1. Mistral-7B-v0.1
tam HQKA0001 K öneği, **kaynak Q4_K_M kodlarının kayıpsız paketlenmesi**;
özgün dört aşamalı kuantizerin dil kalitesi iddiası değil. Aynı iki geliştirme
metni: satır 1 kendi greedy geçmişi, satır 3 ortak geçmiş; 16 girdi, sekiz
seçim, ek ısınma yok. Her metin/bütçe için kolların sırası ikinci tekrarda
ters. Her yeni süreçte ayrı sert host RAM sınırı, sıfır swap ve guest dosya
sayfalarının başta soğuk olduğuna dair kanıt. Host denetiminin geçmesi eşit
toplam istemci VRAM'i veya fiziksel NAND okuması kanıtı değildir.

## Değişmemiş llama.cpp ile taze karşılaştırma

İç kapıyı iki bütçe de geçti. Bu kez 16 **başka süreçte**, aynı iki metin,
aynı ters sıra ve sekiz seçimle adayın kendisini sabit b6000 Q4_K_M
(14/33 GPU offload, sekiz compute işçisi) ile karşılaştırdık. İlk seriden
süre alıp ikinci serideki en iyi süreyle birleştirmedik.

| Host / motor | İlk token (s) | Sıcak ort. / p50 / p95 (ms) | Sekizinci token (s) |
|---|---:|---:|---:|
| 2 GiB HARP | 7,816 | 776,30 / 767,87 / 819,65 | 13,250 |
| 2 GiB llama.cpp | 5,278 | 911,91 / 915,13 / 996,85 | 11,661 |
| 4 GiB HARP | 8,213 | 130,71 / 117,83 / 207,31 | 9,128 |
| 4 GiB llama.cpp | 4,666 | 55,74 / 54,43 / 61,17 | 5,057 |

2 GiB'de dört çiftte de sıcak aralıklar daha hızlı (toplu **%14,87**),
ancak ilk token ortalama 2,54 s geç; kısa istek kazanılmadı. Ayrıca
`w1-g2-r3-common-q4` kontrolünde Linux cgroup ölçülen zirvesi
2.147.733.504 B: ayarlanmış sınıra göre **249.856 B (244 KiB) fazla**.
Bu istemci tamamlandı, OOM ve swap yok; atılmadı, yerine tekrar yapılmadı.
Bu serinin tamamını ölçülmüş eşit-zirve başarısı saymıyoruz. 2 GiB sıcak
guest okumaları HARP / kontrol 1.916.223.488 / 2.442.652.526 B/token.
4 GiB'de HARP sıcak decode dört eşleşmenin tamamını kaybetti; ortalama
kontrolün **2,34 katı**. Guest okuma HARP'ta sıfır; kontrolde medyan sıfır,
ortalama 58.807 B/token. O halde 4 GiB darboğazı disk değil: HARP'ın
80 RAM FFN çağrısında yalnız CPU hesap bölümlerinin toplamı ortalama
**68,04 ms/token** (ayrıca 7,87 ms giriş ve 6,72 ms dönüş); CPU hesap
bölümleri tek başına kontrolün 55,74 ms'lik tüm sıcak aralığını aşıyor.
Bu ölçüler denetim altındaki çağrı süreleri, salt donanım sayaçları değil.

**Karar:** Paralel ilk okuma doğrulamasını bundan sonraki deneylerin
adayı olarak tut, genel varsayılanı değiştirme. Yeni aday için 48-token
başa baş noktası **ölçülmedi**; eski 30–32. token veya bu serideki yedi
aralıkla o noktayı hesaplamış sayma. 4 GiB'de sıradaki ayırt edici deney:
aynı 80 gerçek RAM ağırlığının her birinde satırların sabit dörtte
birini, yalnız o projeksiyon istendiğinde GPU'ya gönder; kalan dörtte
üçü düzeltilmiş CPU dot yolunda tut. Tam CPU, aynı bölünme seri ve aynı
bölünme örtüşmeli kolları ayır. Çıktı, kopya baytları, tepe bellek ve
uğraşın timer içinde kalması doğrulanmadan bu testi tam-model hızlanması
diye raporlama. Aile ve yayın kapıları açık.

## Yeniden denetleme

WSL kökü `$r/kshaexpand.YLA3z1`; Mac kopyası `build/kshaexpand-YLA3z1`.
İç ölçüm `launch_k_host.py --expand-lib … --expand-sha … --auth-parent <kexpand>`;
yalnız o bütçenin iç eşiklerini geçen kol dış çalıştırıcıda seçilebilir
(`launch_k_wire.py --native-auth`). Önceki model, derleyici ve kütüphane
kimlikleri [açılım deneyindeki](MISTRAL_K_COLD.md) ile aynı. Yeni indirme yok.

```sh
export PYTHONPATH=src:scripts
python scripts/audit_k_cold.py build/kshaexpand-YLA3z1 build/kwindow-Ofpsxu \
  build/kplace-D07IQj build/ktransfer-RIqH5J build/kanchor-Zb7skB/packs/manifest.json \
  --expand-sha a9a211ee34d62278c3911ea9cb9f327226fd79d1697466fc71dd698eb0e6bc17 \
  --auth-parent build/kexpand-8uVLIW
python scripts/audit_k_wire.py build/kshaexpand-YLA3z1 build/krequests-qsSTeu \
  build/kanchor-Zb7skB/packs/manifest.json \
  73566be62780fa9041a42e7780bf818ca38b858f36b7f53d89923b8d7913fb14 \
  7572e1200a3be69524115590d4f57ac2048ef7f51ac44ba8d1ab43cfb4a09e57 \
  --head-fixture build/ktransfer-RIqH5J \
  --expand-sha a9a211ee34d62278c3911ea9cb9f327226fd79d1697466fc71dd698eb0e6bc17 --native-auth
```

İç denetim her iki makinede:
`73566be62780fa9041a42e7780bf818ca38b858f36b7f53d89923b8d7913fb14`.
Dış denetim her iki makinede:
`db62053a48750a35b8160214768d42ca77641befcad2e30ff19a777e3bcaac78`.
WSL GPU 0: 804/804 Python testi geçti; Mac: 783 geçti, 21 açık platform
atlaması; CTest: 13 geçti, 20 açık platform atlaması. Yerel Ubuntu'ya
kimliği sabitlenmiş SSH kontrolü rota bulamadı; eşit toplam VRAM deneyi
yapılmadı. Arşivlenen ham model/ölçüm dosyaları Git'te değil.
