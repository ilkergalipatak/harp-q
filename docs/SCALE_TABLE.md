# Paket doğrulamasında FP16 ölçek dönüşümü

**Karar:** İsteğe bağlı derleme korundu; varsayılan yol değişmedi.
Gerçek Mistral-7B W6'da iki soğuk süreç çiftinde de sıcak token gecikmesi
azaldı. Bu, HARP-Q'nun kendi önceki sürümüne göre bir kazanım, Q6_K'ye
karşı bir üstünlük değil.

[RTX 4090 profili](MISTRAL_DECODE_PHASES.md) sıcak bir Mistral W6
tokenında host doğrulamasına yaklaşık 1,55 s yazdı. Buna CRC, geçici
kopyalar ve FP16 ölçeklerinin açılması dahil; bu ölçüm tek başına
her birinin maliyetini söylemez. Bu deney yalnız son işlemi değiştirir.

Kontrol her ölçeği okuduğunda mevcut `HalfToFloat` fonksiyonunu çağırır.
Aday derleme (`-DHARPQ_SCALE_TABLE=ON`) aynı fonksiyonu 65.536 olası
bit deseni için bir kez çalıştırır, sonraki çözmelerde sonucu okur.
Tablo host belleğinde 256 KiB'dir; bir model, ağırlık veya doğrulanmış
paket önbelleği değildir. Paket/CRC, geometri, her ölçeğin sonluluğu ve
işareti her okumada yine kontrol edilir. Disk formatı ve GPU kodu değişmez.
Önceki [ödünç tampon deneyini](SPEC_BORROWED_VALIDATION.md) açmaz.

## Deney kapısı

- Native test, bağımsız IEEE-754 bit hesabıyla 65.536 desenin tamamını
  gerçek paket decoder'ından geçirir. Geçerli ölçeklerde birebir FP32
  bitleri (eksi sıfır dahil), geçersizlerde eski hatanın türü ve mesajı
  gerekir. Değişken ölçek son konumdadır ve hizasız adresten okunur.
  Negatif kontrolde işaret bitini yanlışlıkla maskeleyen deney kopyası
  `0x8000` değerinde beklenen bit uyuşmazlığıyla kaldı.
- RTX 4090 / Ubuntu: [önceki protokolle](STAGE_SOURCE_REUSE.md) aynı
  Mistral-7B-v0.1, 16 sabit prompt tokenı, batch=1, 8+8 prefill, dört
  greedy çıktı, sıfır ısınma. Normal Release, tanılama kapalı, stage
  kaynağı kullanılır. Her süreç için model dosyalarının soğuk olduğu
  doğrulanır; 4 GiB host cgroup, swap kapalı, 2.560 MiB CUDA MPS
  istemci tavanı, 256/1.280 MiB GPU/RAM paket alanı.
- **Önceden seçilen eşik:** kontrol–tablo / tablo–kontrol sırasıyla
  iki çift; her çiftte üç sıcak token aralığının medyanı en az %5
  düşmeli. Dört sürecin her birinde tam 608.000 logit, çıktı ID'leri,
  GPU KV boyutu, manifestten hesaplanan pakete erişim ve aktarım
  sayaçları değişmemeli. Ek doğruluk kontrolü: TinyLlama W4, sıfır
  paket cache'i, dört gerçek çıktı ve bağımsız yoğun W4 referansı.
- Ayrı bir doğruluk tekrarı ikinci prompt'ta 32 gerçek greedy çıktı
  üretir. 31 sıcak okumayı, GPU KV büyümesini, SSD/H2D sayaçlarını ve
  ham logit dosyasını [yoğun referansla önceden doğrulanmış
  yörüngeye](SUSTAINED_MISTRAL.md) bağlar. Bu koşu üçüncü bir eşli
  zamanlama veya ayrı bir dil kalitesi örneklemi değildir.
- RTX 4090, sürücü 580.178.04, GCC/G++ 12, CUDA toolkit 12.0.140,
  PyTorch 2.7.1+cu126, Samsung 980 PRO/ext4. CPU test süreleri GPU
  performans kanıtı değildir. Sonuç dil kalitesini ölçmez.

### Neden bu küçük tablo ölçülebilir olabilir?

Bu manifestte 224 matrisin hepsinde grup boyutu 128. Sıcak tokendaki
35.328 paketten 1.024'ü GPU isabeti; 34.304 paketin ağırlığı yeniden
aktarılıyor. Her mantıksal pakette 20 bayt başlık; ölçek başına 128 adet
2-bit kod (32 bayt) ve bir FP16 değer (2 bayt) var. Dolayısıyla ölçülen
5.294.946.304 B H2D, **155.713.536 ölçek dönüşümüne** karşılık geliyor:
`(5.294.946.304 − 34.304 × 20) / 34`. Bu manifest ve sayaçlardan türetilir;
CPU talimat sayacı değildir. Tablo hiçbir ölçeğin veya kodun SSD'den
okunmasını ya da GPU'ya gönderilmesini önlemez.
Yoğun Mistral her tokenda tüm 224 projeksiyonu kullanır. MoE'de kazanç
hipotezi farklıdır: yönlendirilmeyen uzmanların paketlerine hiç dokunmamak.
Bu tablo deneyi, eğitilmiş bir Mixtral yönlendiricisinde bunu kanıtlamaz.

## RTX 4090 sonucu

| Koşu sırası | İlk token, açılış dahil (s) | Üç sıcak aralığın medyanı (s) |
|---|---:|---:|
| Skaler A | 44,513 | 5,021 |
| Tablo A | 43,852 | 4,595 |
| Tablo B | 44,093 | 4,610 |
| Skaler B | 44,839 | 5,015 |

Sırasıyla **%8,49** ve **%8,08** daha düşük sıcak medyan. Servis p95'i
değil. Dört koşuda da 19×32.000 FP32 logit bit düzeyinde aynı. Sıcak
adım başına 4.048.015.360 B süreç blok okuması, 5.294.946.304 B ağırlık
H2D, 484 kaynak açılışı; GPU KV son durumda 4.980.736 B. Torch CUDA
tahsis yüksek su işareti (1.093.042.176 B) ve ölçülen native paket/çalışma
alanı rezervasyonları değişmedi. Host'taki yeni statik tablo bunların
dışında, süreç cgroup tavanının içindedir.

İkinci girdide 32 tokenlık aday yürütmenin **47×32.000 logit dosyası**
önceki yoğun W6 ile karşılaştırılmış native dosyayla bit düzeyinde aynı.
31 sıcak adımın her birinde GPU KV büyümesi, SSD ve H2D de aynı. Bu tek
koşunun medyanı 4,589 s/token; eşli hız kapısına katılmadı. Önceki Q6_K
medyanı bu girdide 0,293 s idi; bu deneyde Q6_K yeniden zamanlanmadı.
TinyLlama W4 sıfır cache'te `[278,4046,29889,13]` üretti; 7 konumun
tamamında argmax bağımsız yoğun W4 ile aynı, en büyük logit farkı
1,431×10⁻⁵. Bunlar hesap eşdeğerliği testleri, dil kalitesi ölçümü değil.

Kaynak `5e975a2`; temiz Git kopyasından denetim bayt düzeyinde aynı:
`466de531a0016dcd77309de8ab6899032ff5e9dbe41c1f02d35c684b8c145dff`.
Ubuntu'da aday 29/29 native testten geçti. Mac'te 11 native test geçti,
18 platform testi açık nedenle atlandı; iki makinede 318'er Python testi,
smoke ve iki golden geçti. Son kaynağı OFF ile yeniden derleyince
eşli koşulda kullanılan skaler kitaplığın **aynı binary SHA'sı** elde edildi.
Ortak denetim koduyla önceki stage-source raporu da değişmeden yeniden üretildi.

## Tekrar

Ubuntu deney kökü `/home/ilkergalipatak/harpq-packetperf.2Ms48h`.
Derleme kapısı `HARPQ_ENABLE_CUDA=ON`, `HARPQ_ENABLE_IO_URING=ON`,
Release, CUDA mimarisi 89, C++ ve CUDA host derleyicisi `/usr/bin/g++-12`,
`HARPQ_ENABLE_CACHE_DIAGNOSTICS=OFF`. İki kitaplığı karıştırmamak için
ayrı dosyalara kopyala: ölçek tablosu kapalıyken `scalar.so`, açıkken
`table.so`. İki koşul aynı kaynak ve build seçeneklerini kullanır.

Ham veriler varsa **yeniden GPU çalıştırmadan** denetim:

```sh
E=/home/ilkergalipatak/harpq-packetperf.2Ms48h
B=/home/ilkergalipatak/harpq-budget.Vff0L5
Q=/home/ilkergalipatak/harpq-mistral-quality.15MQVA
C=/home/ilkergalipatak/harpq-compact.SwNGQu
T=/home/ilkergalipatak/harpq-st.gKCN4t
PY=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
cd "$E/verified"
PYTHONPATH=src "$PY" scripts/audit_scale_table.py --root "$B" --ids "$Q/protocol/ids.npy" \
  --prior "$C/clean-audit.json" --tiny "$T" --tiny-run "$E/tiny" \
  --sustained-prior /home/ilkergalipatak/harpq-sustained.5kbMvU/clean-audit.json \
  --scalar "$E/scalar.so" --table "$E/table.so" --output "$E/replay-new.json"
```

Yeni zamanlama için mevcut ham verilerin üzerine yazma: önce [özel
fikstür ve systemd servis tarifini](CONSTRAINED_W6.md#tekrar-ve-iz-sürme)
yeni bir deney köküne uygula. Dört serviste de `--arm harp --host-gib 4
--cache-ram-mib 1280 --compact-ram --sources stage`; ad/kitaplık
sırasıyla `scaleScalarA/scalar.so`, `scaleTableA/table.so`,
`scaleTableB/table.so`, `scaleScalarB/scalar.so`. Ardından, **ayrı**
süreçte `scripts/run_packet_prefill.py --model tiny --assets "$T"
--mode group --budget zero --reuse-stage-source --library "$E/table.so"
--output "$E/tiny"` kullan. Denetleyici iki kitaplığın SHA'ları, MPS
tahsis testi, süreç limitleri ve önceki bağımsız W6/W4 referansları gibi
kanıtları denetler. Önceki deneylerin ham verilerini yeni çiftler diye saymaz.
Uzun doğruluk tekrarının servis adı `scaleTableLong`; aynı 4 GiB bütçe,
tablo kitaplığı ve ek `--sustained` seçeneğiyle 480 s üst sınır kullanılır.
