# Sekiz istemde gerçek tek-istek karşılaştırması

[Önceden belirlenmiş ölçüt](HISTORY_VERIFY32.md): Mistral-7B, WikiText-2
satırları **3, 11, 19, 27, 35, 43, 51, 59**, eşik veya istem değişikliği yok.
HARP-Q'nun seri yoluyla geçmişteki 2–4 tokenlık eşleşmeden en fazla üç token
önerip bunları doğrulayan yol karşılaştırılır. Her istem bağımsızdır; öteki
istemlerden KV, taslak veya paket önbelleği almaz. Her satırda iki ayrı soğuk
süreç; ilk çalışan kip artan satır sırasıyla seri/aday olarak değişir.
Her iki kipte aynı fiziksel paket doğrulaması, aynı CUDA kitaplığı ve
256/256 MiB GPU/RAM ağırlık önbelleği vardır. 16 girdi (8+8), tek istek,
ilk EOS veya 32 çıktı. Ubuntu 24.04.4, Ryzen 7950X, RTX 4090, sürücü
580.178.04, CUDA toolkit 12.0.140, Torch 2.7.1+cu126, Samsung 980 PRO/ext4.
Her süreçte soğuk model dosyaları, ısınma yok, 2 GiB cgroup, sıfır swap,
2.560 MiB CUDA istemci sınırı. Etkin KV GPU'dadır. Her ileri geçişte
4 GiB hizalı okuma sınırının gerçekten W4 seçtiği denetlenir.

Birincil ölçü süreç başlangıcından son tokenın yayımına kadardır. Sekiz
seri sürenin toplamına göre en az %8 azalma, hiçbir çiftte %5'ten fazla
gerileme olmaması, her çiftin gerçek çıktılarının, argmax'larının ve
skorlarının (atol=rtol=0,002) eşliği gerekir. Eksik veya başarısız örneği
atıp kalanlardan toplam çıkarmak yasaktır. İki geçmiş ayrışırsa ilk farklı
kararı üreten konum dahil yalnız aynı nedensel girdiyle hesaplanan skorlar
karşılaştırılabilir. Önceki sekiz-istekli toplu taramayla farklar ayrı
raporlanır. Bu kıyaslama llama.cpp ile eşzamanlı karşılaştırma değildir.

**Ayrı kalite kontrolü.** Yeni ağırlık indirmeden, zamanlama dışındaki RTX
sürecinde (1) aynı paketlerden KV kullanmadan yoğun W4 hesapla bütün skorları
karşılaştır, (2) özgün checkpoint'ten FP32 hesapla aynı istemlerden kendi
greedy cevaplarını üret ve tüm özgün geçmişleri KV kullanmadan tekrar skorla,
(3) özgün modele ayrıca gerçek HARP-Q geçmişini vererek koşullu greedy
eşleşmesi ve KL(özgün‖W4) hesapla. Aynı teklif kuralının özgün cevaptaki
geçiş fırsatı, HARP-Q'nunkinden ayrı ve **çevrimdışı** raporlanır. Amaç
tasarrufun özgün modelde de görülen bir özellik mi, yalnız kuantize
cevaplardaki tekrar mı olabileceğini ayırmaktır. İki model kendi geçmişinde
ayrıştıktan sonra aynı token ofsetindeki seçimleri kalite puanı sayma.
Bu kontrol, gerçek FP32 spekülatif hızlanma veya korpus perplexity ölçümü değildir.
Referans hesapları zamanlanan HARP-Q'nun 2 GiB/2.560 MiB sınırları altında
çalıştırılmaz; referansın RAM/VRAM kullanımı veya süresi performans puanı değildir.

Ubuntu zamanlama kaynağı `53b272e`. Özel deney dizini:
`/home/ilkergalipatak/harpq-confirm8.CatXKn`. Eski paylaşılan kopyalardan
art arda `git clone --shared` yapma: Git nesne zinciri sınırına ulaşabilir.
Bağımsız Git bundle'ından kurulmuş `proof-src` denetim kopyasını kullan.
Model, indeks, ham skorlar ve büyük çıktılar depoya eklenmez.

```bash
B=/home/ilkergalipatak/harpq-budget.Q3WGPJ
I=/home/ilkergalipatak/harpq-upper-test.IIZMMv/inputs/ids.npy
L=/home/ilkergalipatak/harpq-authclock.wDE0M9/helper/native/cuda/libharpq_torch_projection.so
P=/home/ilkergalipatak/harpq-response32.1FJege/proof
S=/home/ilkergalipatak/harpq-verify32.KL3D7C/proof/panel.json
D=/home/ilkergalipatak/harpq-native-extent.psIVkZ/src/build/e/native/cuda/libharpq_torch_projection.so
M=/home/ilkergalipatak/harpq-mistral.1EkKjY
export PYTHON=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
export PYTHONPATH=src:scripts HF_HUB_OFFLINE=1
# Yalnız koşu adları henüz kullanılmamış, model girdileri doğrulanmış özel fixture'da:
"$PYTHON" scripts/history_verify32.py --confirm-eight --root "$B" --ids "$I" --library "$L"
# Var olan zamanlama dosyalarını değiştirmez. Çıktı dizini yeni olmalıdır:
bash scripts/finish_confirm8.sh "$B" "$I" "$P" "$S" "$D" "$M" YENI_KANIT_DIZINI
```

## Sonuç: gerçek geçiş, gerçek süre

16/16 süreç tamamlandı, OOM yok. Her iki kolda sekiz istemin her biri
32 token üretti. Seri ve doğrulamalı yolun **256/256 yayımlanan ID'si**,
tüm giriş/çıktı karar konumlarındaki **376/376 argmax** ve 32.000
skorun tamamı belirlenen toleransta eşleşti (en büyük mutlak fark
0,00001622). Önceki sekizli toplu taramayla tek-istek yollarının
hiçbirinde token ayrışması olmadı. Hiçbir başarısızlık veya sıfır
kazançlı istem elenmedi.

| WikiText satırı | Seri (s) | Doğrulamalı (s) | Kabul / öneri | Kurtarılan decode geçişi | Süre azalması |
|---:|---:|---:|---:|---:|---:|
| 3 | 118,87 | 78,28 | 12 / 12 | 12 | %34,14 |
| 11 | 119,07 | 119,72 | 0 / 8 | 0 | −%0,55 |
| 19 | 118,78 | 116,35 | 1 / 9 | 1 | %2,04 |
| 27 | 118,81 | 105,64 | 4 / 6 | 4 | %11,09 |
| 35 | 118,98 | 85,51 | 10 / 23 | 10 | %28,13 |
| 43 | 118,98 | 119,30 | 0 / 0 | 0 | −%0,27 |
| 51 | 118,82 | 119,21 | 0 / 3 | 0 | −%0,33 |
| 59 | 119,18 | 108,95 | 3 / 8 | 3 | %8,58 |
| **Toplam** | **951,48** | **852,96** | **30 / 69** | **30** | **%10,35** |

Decode geçişleri **248 → 218**; 16 prompt geçişi iki kolda da aynı.
Manifest ve çalışma sayaçlarından hizalı ağırlık okumaları
**863.638.650.880 → 765.989.601.280 B**, ağırlık H2D
**910.517.960.704 → 807.293.108.224 B**. Linux süreç blok-okuma sayacının
ileri geçişlerindeki toplam farkı da **97.649.049.600 B** idi; bu, NAND
üzerinden ölçüm veya toplam süreç I/O'su değildir. H2D sayacı PCIe hat
ölçümü değildir: RAM önbelleği isabetinde de ağırlık GPU'ya taşınabilir,
SSD'den bir daha okunması gerekmez. İki istem 30 tasarrufun 22'sini getirdi.
256 yayımlanan tokena bölersek, prompt geçişleri dahil token başına
3.373.588.480 → 2.992.146.880 B hizalı okuma kalır. Soğuk başlangıç dahil
256 / toplam süre 0,269 → 0,300 çıktı tokenı/s; bu, saf decode hızı değildir.
Bir geçişin kaldırılması I/O yanında doğrulama ve GPU hesaplarını da değiştirir;
98,52 saniyenin tamamını yalnızca SSD servis süresine yazamayız.

**Karar:** bu panelde üç önkoşul da geçti (toplam zaman, en kötü gerileme,
seriyle aynı sonuç). Seçenek kullanılabilir; varsayılan ilan edilmedi.
Her istemde yalnız bir zamanlama çifti var; panelin geçmişleri ön taramada
görüldü. Genellenebilir p95, başka GPU'da üstünlük veya dergi düzeyinde
rekabet kanıtı değil. Tam zamanlama raporu `proof/measured.json`,
SHA-256 `af36a82440314e86230330e915bd5096c6655bd5159404097dc2d715c645bfdd`.

## Özgün Mistral da aynı tekrarları mı üretiyor?

Yoğun W4 referansı, aynı ağırlıklarla KV kullanmadan hesaplandığında
paketli seri yolun 376/376 argmax'ını ve tüm skorlarını yeniden üretti;
en büyük mutlak fark 0,00015831. Özgün checkpoint kendi geçmişinde
toplu ama istekler arası KV paylaşmadan 256 token üretti; KV'siz özgün
tekrar hesap da 256/256 özgün seçimi doğruladı (en büyük skor farkı
0,00010968). Bu iki kontrolden **FP32 ile W4 aynı dili üretir** sonucu çıkmaz.

| Satır | W4 geçmişinde özgünle aynı karar (32'de) | Serbest cevaplarda ilk farklı token (1'den) | Kurtarılan W4 geçişi (ölçüm) | Özgün cevapta kurtarılabilir (çevrimdışı) |
|---:|---:|---:|---:|---:|
| 3 | 28 | 4 | 12 | 4 |
| 11 | 29 | 7 | 0 | 2 |
| 19 | 26 | 7 | 1 | 0 |
| 27 | 27 | 5 | 4 | 4 |
| 35 | 29 | 1 | 10 | 9 |
| 43 | 25 | 6 | 0 | 3 |
| 51 | 25 | 15 | 0 | 0 |
| 59 | 24 | 2 | 3 | 0 |

W4'ün ürettiği geçmişte, özgün model aynı sonraki tokenı 213/256
(%83,20) konumda seçti. Token başına ortalama KL(özgün‖W4) 0,28182 nat.
Her model kendi çıktısını girdi olarak aldığında sekiz cevabın sekizi
de ayrıştı. Aynı geçmişteki %83,20 eşleşme bir metin başarı puanı değildir.
Teklif kuralı özgün cevaplarda **22/248**, W4 cevaplarda **30/248**
geçiş fırsatı buldu. Tekrarlar yalnızca kuantizasyonla ortaya çıkmıyor;
fakat hangi istemin ne kadar kazandığı farklı. Özgün modelde ölçülmüş
hız veya tasarruf iddiası yok. `proof/quality.json` SHA-256:
`b2bd878d7537cc4e973fc32c0cbb63c63f96f6e11dc2e834cd602f22576619c2`.

Son bütünleşik ağaçta Mac ve Ubuntu'da 415 Python testi, smoke, demo ve iki
golden kontrolü geçti. Mac native CPU: 13 geçti, 20 platform testi açıkça
atlandı. Zamanlamalar ve MoE tanılaması bittikten sonra aynı Ubuntu CUDA/
io_uring derlemesinde 33/33 test geçti; atlama yok.
