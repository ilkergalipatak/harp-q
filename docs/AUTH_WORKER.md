# Talep üzerine yüklemede paket doğrulamasını paylaşmak

**Soru:** İlk tokenı erkene alan [talep üzerine açılışta](FAST_EAGER_SHA.md),
sonraki tokenların ek süresi gerçekten diskten mi geliyor? Aynı paketi, aynı
doğrulamayla iki CPU çekirdeğine paylaştırmak bu süreyi azaltıyor mu?

Ubuntu 24.04.4, Ryzen 9 7950X, RTX 4090, sürücü 580.178.04, CUDA derleyicisi
12.0.140, PyTorch 2.7.1+cu126, Samsung 980 PRO/ext4. Mistral-7B, batch 1,
16 sabit girdi (8+8), 4 greedy çıktı, ısınma yok. Önce 2, sonra 4 GiB
swap'siz cgroup; 2.560 MiB CUDA istemci tavanı, 256 MiB GPU paket
önbelleği ve sırasıyla 256/1.280 MiB RAM paket önbelleği. Her süreçte
özel kopyadaki kaynak sayfaların soğuk olduğu doğrulandı. Aktif KV GPU'da.

## 1. Süre nereye gidiyor?

Sekiz tanılama süreci: her bütçede tam tarama / talep / talep / tam tarama.
Her geçişte 224 projeksiyonun sayaçları paket defteriyle, READV grupları
native sayaçla ve saatler tokenın gözlenen duvar süresiyle uzlaştırıldı.
Tablo, üç devam tokenının medyanlarının A/B tekrar aralığıdır.

| RAM | Grup/token | Grup doğrulaması, tam tarama | Grup doğrulaması, talep | Talep eksi tam tarama, READV |
|---|---:|---:|---:|---:|
| 2 GiB | 5.311 | 228,1–228,3 ms | 1.474,4–1.475,7 ms | −0,7 ila +4,2 ms |
| 4 GiB | 6.328 | 283,6–284,4 ms | 1.830,9–1.834,6 ms | +1,6 ila +3,3 ms |

Grup başına ağırlıklı ortalama doğrulama, 2 GiB'de 42,9–43,0 µs'den
277,7–277,8 µs'ye; 4 GiB'de 44,8–44,9 µs'den 289,5–290,0 µs'ye çıktı.
Bu tekil grup yüzdelik dağılımı değil. Ölçülen bölge CRC32C, varsa
fiziksel paketin SHA-256'sı ve grup muhasebesini içerir; saf SHA süresi
veya tüm NAND servis süresi değildir. Rapor SHA-256:
`3f768b1a8a1cccf4a47f08230395c87e83c729e75efec424ea55be799bf1534d`.

## 2. Kontrollü değişiklik

`HARPQ_PARALLEL_EXTENT_AUTH=ON` yalnızca tamamlanmış, fiziksel SHA
gerektiren, 2–4 bağımsız dilimli ve toplam en az 128 KiB olan READV
gruplarında kullanılabilir. İlk uygun grupta oturuma ait tek bir yardımcı
açılır. Çağıran ve yardımcı dilimlerin ayrı yarılarını denetler. Ek paket
kopyası, ek pinned yuva, sonraki katmandan spekülatif okuma veya GPU'ya
erken yayımlama yoktur. Bu, GPU hesabıyla SSD okumasını örtüştürme sonucu
değildir. Eksik grup yayımlanmaz; iki yarıdan biri hata verirse ikisi de
tamponları bırakmadan önce tamamlanır. Varsayılan derleme kapalıdır.

Önceden belirlenen karar: aynı pin, logits, SSD/H2D planı ve 1 MiB pinned
tavanıyla **iki ters sıralı tekrarda da** sıcak token medyanında en az %5
iyileşme. Her iki kolda başlangıçta tam pack taraması yok; tüm
doğrulama aynı. Sayaçlı tanılama kütüphanesi bu sürelerde kullanılmaz.

Sekiz yeni sürüm koşusunun sonucu (A/B bağımsız süreçler):

| RAM | Yol | İlk token A/B (s) | Sonraki token medyanı A/B (s) | 4 token tamam A/B (s) |
|---|---|---:|---:|---:|
| 2 GiB | Seri | 13,221 / 13,206 | 4,172 / 4,175 | 25,736 / 25,733 |
| 2 GiB | Bir yardımcı | 11,703 / 11,726 | 3,479 / 3,497 | 22,140 / 22,214 |
| 4 GiB | Seri | 15,227 / 15,219 | 5,658 / 5,654 | 32,202 / 32,178 |
| 4 GiB | Bir yardımcı | 13,534 / 13,561 | 4,801 / 4,817 | 27,936 / 28,013 |

Eşleşmiş sıcak gecikme iyileşmesi %16,60 / %16,25 ve %15,15 / %14,80.
Yardımcı dar/geniş bütçede devam tokenı başına 5.311 / 6.328 gruba katıldı;
seri kolda sıfır. Her bütçede eski ve yeni 19 × 32.000 logits dosyaları
bayt bayt aynı; [yoğun kuantize referans](FAST_EAGER_SHA.md) ile doğrulanan
aynı yörünge. Bütün bütçeler ve 16 sürecin tümü OOM olmadan tamamlandı.
Cgroup bütçesi ve GPU/pinned payload değişmedi. Yeni x86-64 oturum
nesnesinde işaretçi ve sayaç toplam +16 bayt: denetim sadece bu kesin
farka izin verir. Yardımcı nesnesi, sıradan CPU iş parçacığı yığını ve
zamanlayıcı maliyeti bu nesne sayacına dahil değildir; bütün süreç
cgroup tavanına tabidir. Bu bir bellek tasarrufu iddiası değildir.

Kaynak hataları için en az 128 KiB'lik gerçek gruplarla test: son dilimin
dolgu baytını bozmak mantıksal CRC'yi korusa da reddedilir. Bozuk base ve
kısa okumada sıfır H2D, bozuk residual'da geçerli alt prefix; bozuk
paket cache'e girmez. İki yarı için ayrı hata enjeksiyonu, yardımcının
sonuna kadar bekleme ve sonraki sağlam işte tekrar kullanım sınanır.
Sürüm raporu SHA-256:
`859da9f8946db708fecc597c2cafe2f12faf5cd8d3738a49a4e10964753f1cda`.

TinyLlama-1.1B üzerinde ayrıca normal akışlı CLI ile “The sky is” ve
“The sun is” denendi. Her biri dört token üretti; ikisi de paketli
ağırlıklardan ayrı ve KV paylaşmadan hesaplanan yoğun referansla aynı.
Yanlış dış pinle sıfır çıktı. Modelin bu ikinci deneyi süre ölçümü
veya özgün FP32 modele eşitlik iddiası değil.
`tiny-dense.json`: `1e421a49d389f6923d744aec51bacf2e70b61011b7e1bf1429e575923bac0aa4`.

**Karar:** bu opt-in deney hattı %5 eşiğini geçti. Tek GPU, bir Mistral
istemi ve üç decode aralığı modeli veya yöntemi genellemeye yetmez.
Önce bağımsız istemlerde daha uzun cevapları hızlandırılmış tam tarama ve
seri talep yollarıyla eşleştir. Küçük istek sonucu 32 tokenlık kazanım
olarak raporlanmaz. Başka donanım ve eğitilmiş MoE kapıları ayrıca açık.

**Süreğen çalışma için sonuçlar görülmeden sabitlenen sıra.** Birincil
4-token zamanlamasında kullanılan sıfırıncı satırı tekrarlamak yerine,
aynı dondurulmuş `UPPER_IDS` dosyasının 7. ve 31. indekslerinin (sıfır
tabanlı) ilk 16 ID'sini kullan. Bunlar önceki **zamanlama isteminden**
farklıdır; yeni bir kalite test kümesi değildir. İlk bütçe 2 GiB.
Her istem için aynı soğuk özel dosyalar, aynı MPS ve no-swap tavanları:
fast/seri talep/yardımcılı talep, sonra tersi. İlk EOS'ta veya 32 tokenda
dur; erken EOS sonucunu başka istemle değiştirme. Bir istem EOS'u ilk
tokenda verirse o isteğin sıcak medyanı tanımsızdır. İki istem için de
her pozisyonda seçilmiş prefix, transferler, SHA, KV ve yoğun kuantize
referansla token/logits eşleşmesi şarttır. Her çiftin ilk tokenını,
gerçek bitişini, varsa hız sıralamasının değiştiği tokenı, sıcak
medyanını ve seri→yardımcı kazancını ayrı ver. Bu deney tamamlanmadan
otomatik yol seçme kuralı çıkartma.

İki yeni zamanlama isteminin uygulaması ve ayrı referans kontrolleri:
[Mistral-7B: ilk token ve tamamlanma süresi](AUTH32.md).

## Tekrar

Ubuntu'daki çalışma `W=/home/ilkergalipatak/harpq-authclock.wDE0M9`;
`B=/home/ilkergalipatak/harpq-budget.Q3WGPJ` özel paketler ve ham süreç
çıktıları. Önceki [serinin](FAST_EAGER_SHA.md) doğrulanmış kısa raporu
`P=/home/ilkergalipatak/harpq-fastscan.ITiJdE/verified-short.json`;
kimliği yeniden denetimde sabittir. Aşağıdaki denetimler salt okunurdur,
çıktıda var olmayan bir dosya adı kullanır.

Kaynak: C++ yolu `88ad388`, denetçiler `d7a81a7`. Her iki sürüm
derlemesi Release/SM89, GCC/G++ 12, açık CUDA ve io_uring, açık
`HARPQ_SCALE_TABLE` ve `HARPQ_FAST_EAGER_SHA` kullanır; native tanılama
kapalıdır. Yalnız `HARPQ_PARALLEL_EXTENT_AUTH` değişir. Sekiz tanılama
koşusunun kütüphanesi ise üst kaynak `c2afb15` ve açık
`HARPQ_ENABLE_CACHE_DIAGNOSTICS` ile oluşturulmuştur.

```bash
cd "$W/study"
export PYTHONPATH=src:scripts HF_HUB_OFFLINE=1
PY=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
SO=native/cuda/libharpq_torch_projection.so
"$PY" scripts/audit_auth_clocks.py --root "$B" --prior "$P" --library "$W/build/$SO" --out "$W/replay-clocks.json"
"$PY" scripts/audit_auth_workers.py --root "$B" --prior "$P" --serial "$W/serial" --helper "$W/helper" --out "$W/replay-workers.json"
```

TinyLlama için `--tiny` bir **üst dizindir**; içinde `prepared/receipt.json`
bulunmalıdır. `prepared` doğrudan verilirse model açılmadan yol hatası
alınır; bu yanlış pinin reddedildiğine dair kanıt sayılmaz.

```bash
T=/home/ilkergalipatak/harpq-demand.1x5jS4/tiny
"$PY" scripts/check_tiny_demand.py --tiny "$T" --library "$W/helper/$SO" \
  --pin e35274de8e0bc8eea78da9df43ee160b2b5f8e97f7b700e7d2a9753b8f4da237 --out "$W/new-tiny"
"$PY" scripts/replay_tiny_read_limit.py --tiny "$T" --library "$W/helper/$SO" \
  --cli "$W/new-tiny/report.json" --out "$W/new-dense.json"
```

Yeniden zamanlama için eski koşu dizinlerini silme: [özel fixture
hazırlama prosedürüyle](LAZY_OPEN_GATE.md) yeni bir kök oluştur. Aynı
makinede başka GPU işi çalışmıyorken `PYTHON="$PY" bash scripts/auth_clock_times.sh "$B" "$IDS" "$W/build/$SO"`
ve ardından `PYTHON="$PY" bash scripts/auth_clock_times.sh --workers "$B" "$IDS" "$W/serial/$SO" "$W/helper/$SO"`
çalıştır. `IDS=/home/ilkergalipatak/harpq-upper-test.IIZMMv/inputs/ids.npy`.
