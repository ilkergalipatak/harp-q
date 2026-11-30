# 2 GiB Mistral: paralel SHA ile soğuk başlangıçtan 48. seçime

**48 tokenlık kazanım iki farklı metinde tekrarlandı; kısa istek kazanılmadı.**
Fiziksel RTX 4090 GPU 0'da, süreç başına 2 GiB host RAM ve sıfır
swap altında HARP sekiz eşleşmenin tamamında 17.–21. seçimde öne
geçip 48'e kadar önde kaldı. Son seçimde ortalama **4,553 s (%9,50)**
daha az beklendi. İlk token ise ortalama 2,619 s daha geç geldi.

| Süreç başlangıcından token varışına | HARP (s) | llama.cpp Q4_K_M (s) | HARP önce |
|---|---:|---:|---:|
| 1 | 7,649 | 5,030 | 0/8 |
| 8 | 12,999 | 11,284 | 0/8 |
| 16 | 19,060 | 18,616 | 0/8 |
| 32 | 31,203 | 33,343 | 8/8 |
| 48 | 43,397 | 47,951 | 8/8 |

| İstek / geçmiş | İlk sıra: kalıcı geçiş | Ters sıra: kalıcı geçiş |
|---|---:|---:|
| WikiText (satır 1), ortak | 20 | 19 |
| WikiText, serbest | 20 | 17 |
| Shakespeare (satır 3), ortak | 18 | 21 |
| Shakespeare, serbest | 21 | 17 |

Bu sekiz çiftte ilk ve kalıcı geçiş aynı konumdaydı. Serbest geçmişte
48. seçim 43,272 / 47,874 s; ortak geçmişte 43,522 / 48,028 s.
Kol başına **376** sıcak aralık: HARP / kontrol ortalama **760,60 /
913,21 ms**, p50 **756,84 / 908,97**, p95 **786,83 / 971,33**.
Sıcak ortalama %16,71 daha düşük; istek çiftlerinde %15,76–17,36.
İlk-token oranı 1,05 sınırını geçiyor, dolayısıyla kısa isteğin genel
kapısı başarısız. Önceki uzun çalışmada geçiş 30–32 idi; hem metin hem
doğrulayıcı değişti. Bu iki zaman serisinden tek başına SHA'nın kaç token
kazandırdığı hesaplanamaz.

### Hangi maliyet kaldı?

Başlatma → READY HARP / kontrol için ortalama 3,109 / 3,230 s,
READY → ilk token ise 4,540 / 1,799 s. READY, her motorun kendi
işaretidir, eşdeğer model işi demek değildir. Yalnız Python süreç
başlatmasını hızlandırmak kalan açığı açıklamıyor.

HARP'ta ilk forward'da 224 decoder projeksiyonu / 480 hizalı çerçeve /
4.187.357.184 dosya baytı gerekti. Her sıcak seçimde dosyadan
1.916.223.488 B geldi ve 2.310.537.216 B ağırlık GPU'ya gitti;
RAM'den de besleniyor. HARP / kontrol süreç sayaçları ortalama
1.916.223.488 / 2.436.418.146 guest B/sıcak token (−%21,35).
HARP'ta 47 yeniden okumanın doğrulanan toplamı istek başına
90.062.503.936 B. Aktif KV hep GPU'da; son ileri geçişte 16.515.072 B.
Fiziksel NAND trafiği ölçülmedi. 16 ayrı cgroup'da ölçülen zirve
tam 2 GiB, OOM/swap/erken EOS yok; eşit toplam istemci VRAM'i
**kanıtlanmadı**.

### Skorlar ve ayrı öneri deneyi

HARP'ta sekiz isteğin 48 × 32.000 skorunda bağımsız tam-geçmiş GPU
referansına göre tolerans dışında skor veya farklı argmax yok; en büyük
mutlak fark 0,001152'den küçük. Her metin/geçmişin iki tekrarında
skorlar bit bit aynı. llama.cpp'nin zamanlama dışı tekrarında
192/192 seçim kendi zamanlı çıktısıyla eşleşti. Bu, iki farklı motorun
her zaman aynı kelimeyi seçtiği anlamına gelmez: ortak geçmişte iki
metinde sırasıyla 46/48 ve 47/48 seçim aynı. İki kısa metinden dil
kalitesi üstünlüğü çıkarılamaz.

Önceden sabitlenen geçmişten öneri kuralı eski iki serbest metinde
47 sıcak hedef dolaşımından 9 ve 22'sini, yenilerde **yalnız 1 ve
3'ünü** kurtarabilirdi (%2,13 ve %6,38). Bunlar iyimser dolaşım
sayılarıdır, ölçülmüş gecikmeler değildir. Her metinde %10 eşiği
geçilmedi; bu kurala GPU doğrulayıcısı yazılmayacak.

## Deney tasarımı

Ölçüm öncesi protokol. [İlk uzun çalışmanın](MISTRAL_K_CURVE_48.md) iki
metni (0 ve 2) burada kullanılmaz. Sabit panelin diğer iki metninde (1
ve 3, daha önce sekiz seçimde kullanıldı) her metin için hem kendi
greedy geçmişi hem de ortak geçmiş sınanır. İki ters sıra × iki metin
× iki geçmiş × iki motor = **16 yeni soğuk süreç**. Eski süreçlerden
süre taşınmaz. GPU 0, 2 GiB host cgroup, sıfır swap, batch 1, 16 girdi,
ek ısınma yok. Her başlatmadan önce modelin konuk dosya sayfaları
soğuk doğrulanır. Saat istemci süreç başlangıcından itibaren işler;
sayfaları soğutma işlemi bu sürenin dışında. HQKA0001 tam K paketleri, düzeltilmiş CPU dot, GPU'da
tek projeksiyon açılımı ve **paralel ilk-okuma SHA**; karşısında
aynı checkpoint'in sabit llama.cpp b6000 Q4_K_M, 14/33 GPU offload.

Birincil soru: ortak gözlenen son seçim **48 ise**, tüketicinin 48.
tokenı aldığı gerçek anda hangi motor önde? 8/8 olmadan tam tekrar
demeyeceğiz. İlk ve kalıcı geçişi ayrı raporla; geçiş olmayabilir.
İkincil sıcak kapı: sekiz çiftte de daha hızlı ve toplam ortalamada
en az %10. p95, ilk token, her iki geçmiş, gerçek okuma, bütün host
zirveleri ayrıca raporlanır. Erken EOS, limit aşımı ve süreç hataları
saklanır; doldurma/yeniden koşup yerine koyma yok. Süreç zirvesi
tavanı geçerse eşit ölçülmüş host bellek iddiası yok. WSL toplam VRAM
tavanını kanıtlamaz; bu bir yayın veya model ailesi geçiş kapısı değildir.

Zamanlama sonrası denetim: HARP'ın tüm skorları gerçek beslenen dizide
KV'siz yoğun nedensel referansa (mutlak 0,002 + 0,002 × |ref| ve
aynı seçim); kontrolün seçimleri kendi zamanlama dışı tam skorlarına.
Her iki tekrarda kimlik/sayaçlar ve ilk/tekrar çerçeve sertifikaları
aynı olmalı. Önceden sekiz seçim kaydı olan eşlerde ilk sekiz skor ve
token da eşleşmeli. Yeni koşulda daha erken geçiş görülürse eski
çalışmaya karşı neden-sonuç iddiası yapma: metinler de değişti.

### Ayrı kayıt üstü ön eleme: ağırlıkları birden fazla token için dolaşmak

Dört serbest üretim metni için tek kural, sonuçlara bakmadan sabit: son
iki tokenın geçmişteki en son ayrık eşleşmesini bul; eşleşmeden sonra,
mevcut son iki tokendan önce görülmüş en çok iki ID öner. İlk seçim
normal prefill'den gelir. Her doğrulama turunda ilk uyumsuzluğa kadar
kabul et ve hedefin seçtiği bir düzeltme/ek tokenı ekle. Gelecek prompt
etiketleri, ortak geçmiş, tekrarları bağımsız örnek sayma veya ek model
yok. 48. seçimde dur; erken EOS uzatılmaz. Önceki çalışmanın iki
serbest geçmişi ve bu çalışmanın henüz açılmamış iki serbest geçmişi
ayrı raporlanır. Her metinde ideal sıcak ağırlık dolaşımı en az %10
azalmazsa bu kural için GPU doğrulayıcı geliştirme. Geçse bile süre
veya bayt kazanımı değil; GPU'da nedensel çok-token doğrulama, KV
geri alma ve tüm I/O giderleri ayrıca ölçülmek zorunda.

## Ortam ve tekrar

Windows sürücüsü 610.88, WSL2 Ubuntu/ext4, Threadripper PRO 9955WX,
PyTorch 2.7.1+cu126, SM89, TF32 kapalı, düzeltilmiş CPU dot ve
kontrolde sekiz compute işçisi. İki motor da paketlenmiş Mistral-7B-v0.1
K kodlarını kullanır. **HQKA0001**, özgün 2+2+2+2 kuantizerin dil kalitesi
sonucu değildir. Yeni shard ya da model yok. İki metin, iki geçmiş ve iki
tekrar sekiz bağımsız metin değildir.

WSL `$r/kauthcurve.etO1uT`; kaynak sürümleri `8dbf338` ve `3df73e6`.
Yeni ve boş çalışma alanında `launch_k_wire.py` için uzun kontrol ikilisi
`kcurve.EhTvcV/wire-long`, kısa öncül `--auth-curve kshaexpand.YLA3z1`,
`--head-fixture ktransfer.RIqH5J`, önceki sabit host ve expand kütüphaneleri
kullanılır. Zamanlama tamamen bitince `reference_k_curve.py --auth-curve`
(kaynak checkpoint/GGUF gizli) ve `audit_k_curve_control.py generate
--auth-curve` (sabitlenmiş verify48) çalışır. Kayıtlardan yeniden hesaplama:

```sh
export PYTHONPATH=src:scripts
run=build/kauthcurve-etO1uT
panel=build/ktransfer-RIqH5J/panel/ids.npy
python scripts/audit_k_curve.py "$run" build/kshaexpand-YLA3z1 build/ktransfer-RIqH5J \
  build/kanchor-Zb7skB/packs/manifest.json --auth-curve
python scripts/audit_k_curve_control.py audit "$run" "$panel" --auth-curve
python scripts/screen_k_draft.py "$run" "$panel" 80a0a988cd1e593997f216bc6a9abbc311f8581ddf02a7fae58e563cb7c1ed6e
```

Ana denetim SHA-256: `80a0a988cd1e593997f216bc6a9abbc311f8581ddf02a7fae58e563cb7c1ed6e`;
kontrol denetimi: `1e8c38cda139ee89a1e5ed968423972434ce051e0ff300910a74aeb9ed0aaa3d`.
İki denetim ve geçmişten öneri raporu WSL ve Mac'te bayt bayt aynı çıktı.
WSL'de 815/815 test geçti. Mac'te 793 geçti, 22 açık platform atlaması;
native CTest 13 geçti, 20 platform atlaması. Eski uzun çalışmanın iki
denetim özeti değişmedi. Sonraki hedef kısa isteğin ilk tokenı: ikinci
projeksiyonu önceden tutmaksızın, yalnız halen istenen çerçevede sınırlı
parçalarla I/O ve doğrulamayı örtüştürmeyi sınamak. Önce SHA/CRC, eksik
residual, bozuk son parça ve tampon sahipliğini doğrula; sonra süre ölç.
Önceki 2 GiB OOM yolunu tekrarlama. [Aile geçiş kapısı](CROSS_FAMILY_DECISION.md) açık.
