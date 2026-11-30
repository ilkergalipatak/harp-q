# Mistral: kalibrasyonla öğrenilen 128 kanallı paketler

**Deney protokolü.** Mistral-7B-v0.1 blok 2, HQRA0001, W4 nedensel önek
(blok 0–1 ve blok 2 attention). Her metin penceresi bağımsız; ilk 64 kimlik
verilir, KV geçmişi pencereler arasında taşınmaz. Önceki 14 decode girdisi
yeniden kullanılmaz. Paketler önceden mevcut iki shard'dan türetilmiştir.

32 WikiText-train penceresinde her konumun |SiLU(W4 gate)| bakımından üst
dörtte birini işaretle, ardışık 16 konumun sayımlarından kanal imzası çıkar.
İmza uzayında iki uzak uç arasındaki izdüşüme göre eş kapasiteli böl;
128 kanalda dur. Tek sıra, gate ve up'a birlikte uygulanır; down ağırlıkları
değişmez. Eşitlikte özgün kanal kimliği önce gelir. Statik kontrol aynı
kalibrasyon pencerelerinin gerçek gated W4→W6 hata enerjisini kullanır.

Değerlendirme iki ayrı 64 pencerelik panelde (WikiText-test, Shakespeare).
Her aday 112 paketten tam 28'ini seçer. Statik seçim sabittir; nedensel
seçim yalnız gate'in o konumdaki kareler toplamını görür. Oracle gerçek
up hatasını görür, dağıtıma uygun bir politika değildir. Özgün sıralı
nedensel/statik kontrol de aynı konumlardadır. Her panelde hata enerjilerinin
**toplamları oranı** kullanılır: nedensel seçim gizli hatanın ≥%50'sini
geri almalı, öğrenilen yerleşimin statiğini ≥10 yüzde puanla geçmeli;
down sonrası ≥%30 kazanmalı ve orada da statiği geçmeli. Başarı için
iki panelin de geçmesi gerekir. Kapıyı kaçıran adayı uçtan uca hız veya
dil kalitesi deneyi için terfi ettirme.

Aşama baytları fiziksel olarak yeniden paketlenir. Her stage'de sıra geri
alındığında özgün kod/ölçekler birebir eşleşmeli; hesaplanan W4 gate ve
W4/W6 up eski sırada aynı olmalı (GPU mutlak/bağıl tolerans 0,0001).
Down öncesi geri sıralamanın aygıt zamanı ayrıca ölçülür. Bu çalışma yoğun
tanıktır: seçimin mantıksal baytını fiziksel SSD okuması gibi raporlama.
Tam model NLL, serbest üretim ve gerçek istemci hızı burada ölçülmez.

## Ölçülen sonuç

**Sıralama yararlı, 128 satırlı aday başarısız.** İki yeni panelde toplam
8.192 nedensel girdi konumu değerlendirildi. Yüzdeler, W4 up yerine W6 up
kullanıldığında düzeltilebilen farkın ne kadarının kazanıldığını gösterir;
model doğruluğunun yüzdesi değildir.

| Ölçüt | WikiText-test | Shakespeare |
|---|---:|---:|
| Gizli hata, özgün sırada gate seçimi | %32,41 | %33,23 |
| Gizli hata, öğrenilen sırada statik / gate / oracle | %37,52 / **%41,04** / %43,51 | %37,36 / **%40,81** / %43,49 |
| Down sonrası hata, öğrenilen sırada statik / gate | %36,55 / **%40,30** | %36,64 / **%40,27** |
| Down'da gate−statik farkı, eşlenmiş %95 pencere-bootstrap aralığı (yp) | +3,51 … +4,04 | +3,47 … +3,80 |

Gizli hatada statik üzerindeki fark **+3,52 ve +3,45 yüzde puan**:
gerekli +10 değil. Bu yerleşimde kusursuz paket seçici bile %50'ye
ulaşamıyor. Tekil kanallar ücretsiz seçilebilseydi %25 kanal bütçeli
hindsight üst sınırı %90,28/%90,38 olurdu. Bu bir çalıştırılabilir aday değil.

Gate/up'ın sekiz fiziksel aşama dosyası yeniden üretildi. Her ölçek ve
2-bit satır, ters permütasyonla kaynak paketteki baytlarına döndü. İki
panelde W4 gate sonrasında ve gated W4/W6 up sonrasında eski eksene dönüşün
en büyük sayısal farkı **0**. İleri sıra diskte 28.672 B (uint16);
metadata 1.239 B; GPU ters indeksi 114.688 B (int64), ayrı FP32 gather
çıkışı 57.344 B/konum. Aygıtta 20 ısınma + 200 çağrılık CUDA-event
ölçümünde tek konum 5,80–5,90 µs, 64 birlikte 9,66–10,05 µs. Bunlar
yalnız geri sıralama; zamanlamalar hassas bir hız karşılaştırması değil.

GPU 0 RTX 4090, WSL2 Ubuntu/ext4, Windows sürücü 610.88, Torch 2.7.1+cu126,
TF32 kapalı. Kalibrasyon ve her değerlendirme ayrı 4 GiB host cgroup,
sıfır swap; bu bir toplam VRAM sınırı değil. 32 veya 64 bağımsız
pencerenin W4 decoder öneği tek batch'te hesaplandı, her birinde 64
konum; projeksiyon tanığı her pencereyi ayrı işledi. Her süreçte W4
önek için 18 projeksiyon/252.706.816 hizalı dosya baytı doğrulandı.
Her iki kaynak shard'ın SHA-256'sı her süreçte kontrol edildi.
Kalibrasyon süreci iki test panelini göremedi. Holdout süreçleri haritayı
yalnız okunur ve önceden sabitlenmiş özetiyle aldı.

## Daha küçük paket: aynı hizalı baytta keşif

İlk testten sonra, **aynı** panelleri teşhis için kullandık; bu ikinci bir
bağımsız doğrulama değil. W4 parent ve öğrenilen sıra sabit. Yalnız W6
düzeltmesi için 1, 2, 4, 8, 16, 32, 64 veya 128 satırlı bağımsız çerçeve
varsaydık. Her çerçeveye en az HQRA başlığı kadar yer, sonra 4 KiB hizalama:
çerçeve başına `align4096(header + satır × 1024)`. Seçimler en çok
**3.784.704 B/konum** ile sınırlandı. Statik puanlar yine sadece eğitim
panelinden. Aşağıdaki baytlar hipotetik stage-2 çerçeveleri içindir;
indeks, istek kuyruğu, IOPS ve olası bitişik okumaların maliyeti ölçülmedi.
128 satırda önceki üç ayrı gizli hata skoru 1e-10 içinde yeniden üretildi.

| Satır/paket | Paket/konum | Gizli hata: gate Wiki / Shakespeare | Oracle Wiki / Shakespeare |
|---:|---:|---:|---:|
| 128 | 28 | %41,04 / %40,81 | %43,51 / %43,49 |
| 32 | 102 | %41,59 / %41,71 | %47,29 / %47,56 |
| 8 | 308 | %40,78 / %41,23 | %52,22 / %52,64 |
| 2 | 924 | **%45,69 / %46,37** | **%64,84 / %65,24** |
| 1 | 924 | %39,27 / %40,19 | %60,84 / %61,33 |

İki ve tek satır da 4 KiB'ye yuvarlanıyor: daha ince seçim daima daha
iyi değil. Sekiz genişliğin hiçbirinde nedensel sonuç iki panelde %50'ye
varmadı. Alt çerçeveler gerçek SSD'den seçilerek okunmadı ve down
sonucu bu taramada ölçülmedi. **Sıradaki soru:** gate enerjisini,
yalnız W4 girdisi ile eğitimde öğrenilmiş düşük maliyetli bir W6 düzeltme
tahminiyle çarpmak, hata bilinmeden bu farkı kapatabilir mi? Seçici
parametre baytlarını, hesap maliyetini, istek sayısını ayrıca bütçele;
tek adayı yeni ve ayrık iki panelde dondurulmuş statikle doğrula.
128 satırlı seçimi tam modele taşıma, yayın veya model ailesi kapısını açma.

## Tekrar ve denetim

WSL deney dizini: `qgroup.SN39rm`. `scripts/freeze_qgroup.py --help`
önceki altı paneli, dört istemli paneli, tarihsel aralıkları ve sabit kaynakları
gösterir. Çıktı panel mühürü
`b85f890aa9d69489f1c4bf2f224b8ab86bfddc36acab7b44ade9526b6fbf3f7d`.
Linux'ta `PYTHONPATH=$PWD/src:$PWD/scripts`, tek fiziksel GPU UUID maskesi,
`CUBLAS_WORKSPACE_CONFIG=:4096:8`, çevrimdışı model ortamı ve proje CRC
kütüphanesiyle; yeni deney dizininde `src`, `tmp`, `panels` hazır olmalı:

```sh
python scripts/launch_qgroup.py "$r" "$study" "$model" "$packs" "$crc"
python scripts/launch_qgroup.py "$r" "$study" "$model" "$packs" "$crc" --pages
```

Bir arşivi CPU'da, model veya GPU olmadan denetlemek için:

```sh
export PYTHONPATH=src:scripts
set -- aca97376b10a5e3e4427b1dda4db2fc61c535fe02a0f685d2c319548e42310df \
  cdb90f719f6e4c5f8da3397bbacd8f274285055d82b23592eedf1b47afbf34c6 \
  502e9733884ce907d84875758a6c55ccb0f56f7305041409dc895aee08fa672b
python scripts/audit_qgroup.py build/qgroup-SN39rm "$@"
python scripts/audit_qgroup_pages.py build/qgroup-SN39rm "$@" \
  497cac732bfbb8954ed826482048878e6808e3c99e6b07035c97fce99e697bb7 \
  ccc0a6346f4fcdf6502dfa29a90dc7b1a29d1eccb8f146696809b3fb938c4ae3 \
  8ebcb156e13fbd4348901e0ee6f121490320dac960c72deefccebe1b580b390c
```

Mac ve WSL denetimleri bayt bayt eşleşti: ilk SHA-256
`23ec8a301f212069e3653253547762efe64469924bab1811d6d07712004d2f84`, keşif
`2210e2add999a4df558ec02853c9b6c67d87cb84755f8daddee1246c51b9cf9a`.
