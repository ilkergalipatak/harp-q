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
