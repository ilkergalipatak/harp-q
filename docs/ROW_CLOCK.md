# Mistral-7B: giriş satırlarını getirmenin kullanıcı gecikmesine etkisi

Ön kayıt. [Dört tokenlık karşılaştırmada](JOINT_ROW_BUDGET.md) bulunan
hizalı okuma düşüşü gecikme sonucu değildi. Bu test aynı onarılmış model,
aynı RTX 4090 ve aynı ortak 4 GiB/forward tavanıyla iki yerleşimi ölçer:
yerleşik giriş + 256 MiB GPU paket cache'i (A), doğrudan satır + 704 MiB
GPU cache'i (B). RAM cache'i 2 GiB host sınırında 256 MiB, 4 GiB'de
1280 MiB. Swap yok, özel MPS 2560 MiB; yeni süreç ve soğuk model
dosyaları, batch 1, sekiz girdi tokenı/paket geçişi, varsayımsal taslak yok.
İzin verilen hassasiyet W4 ve W6. Etki iki değişikliğin birliktedir.

İstemler, sonuç bilinmeden sabitlenmiştir (modelin yerel tokenizer'ı, BOS dahil):

1. `On the first morning of the expedition, the team reached a narrow bridge over the river. On the far bank they could see`
2. `A database engineer is reviewing a slow query. The table has millions of rows, but the application only needs the five most recent records. The first thing to check is`

Her istem × her bütçe × iki tekrar × iki yerleşim = 16 koşu. Greedy üretim
ilk EOS veya 32 yeni tokena kadar. Karşılaştırma başına iki yerleşim arka
arkaya; tekrarlar ters sırada. Gözlemci yeni Python istemcisini başlatmadan
hemen önce monotonic saati alır ve her yayımlanan tokenı pipe üzerinden
geldiğinde zamanlar. MPS tanığı, özel model dosyalarını soğutma ve cgroup
kurma sayaçtan önce; Python başlatma, model açma ve prefill TTFT'ye dahil.
Skorlar iki kolda da GPU'da saklanır; dosyaya aktarım son tokendan sonra.

Her zarf/istem/tekrarda aynı tokenlar, tüm konumlarda birebir aynı
FP32 skorlar ve aynı hassasiyetler şart. Worker hatası veya eksik koşu
toplu sonucu geçersiz kılar; EOS'u uzatma veya örnek değiştirme yok.
Ölçüler: ilk token (TTFT), aynı çıktının son tokenı, TTFT sonrası
token aralıklarının medyanı, süreç blok okumaları ve forward başına
birleşik okuma. Her metrik için her zarftaki dört eşli farkın dördü de
olumlu ve medyan oransal azalma en az %5 ise **bu panelde** hız kazanımı
diyeceğiz. Tek tokenlık bir koşuda aralık yoksa o zarfta aralık üstünlüğü
iddiası yok. Bu bir dil kalitesi, rakip hız veya genel p95 iddiası değildir.

**Tekrar:** Yerel SHA'ları sabitlenmiş paket ve kütüphane yolları
`scripts/embedding_row_pilot.py` içinde. Aynı makinede başka GPU işi
yokken, yeni ve boş bir deney dizini seç; panel olsa bile seçili
koşuları tekrar çalıştırıp kaydın üzerine yazma.

```sh
export PYTHONPATH=src:scripts HF_HUB_OFFLINE=1
"$PY" scripts/row_clock_run.py panel "$INDEX" "$NEW_PANEL"
"$PY" scripts/audit_row_clock.py "$NEW_PANEL" "$NEW_REPORT"
```

İlk komutun ölçümü sabitlenen `d2e0124` ağacında çalıştırılır;
ikincisi `c1fe8d6` denetim ağacındadır. GPU'da tutulan skorlar
yalnız deney gözlemcisine özgüdür. Süreç blok sayacı Python içe
aktarımlarından sonra, model açılmadan alınan başlangıca göredir;
bu sayaç dosyaya istenen hizalı bayttan ve SSD'nin iç trafiğinden farklıdır.

**Canlı oturum notu (sonuç değildir):** İlk 2 GiB çifti 26 girdi ve
32 çıkış tokenıyla, OOM olmadan bitti. İki işçinin 57×32.000 FP32 skor
dosyası için yazdığı SHA-256 aynı:
`97a39c574ec01cda5b58cd8cf39624b3938b14ad9d154010831b8a9322bc4348`.
Nihai denetçi bu dosyaları yeniden hash'ler. İlk yerleşik koşu sürerken
denetleyicinin ayrı Git çalışma kopyası hazırlandı (pack envanteri
3.510 KiB) ve CPU denetim bekleyicisi başlatıldı. Bekleyici ilk
token yayımlandıktan sonra, son tokendan yaklaşık 1,15 s önce başladı.
Ayrıca küçük kaynak paketleri aktarıldı ve SSH ile durum okundu. Model
üzerinde ikinci bir GPU işi başlatılmadı. Eşlerden sonuç seçilmez;
bu denetim trafiği nedeniyle özellikle ilk çift, tamamen boş makinede
yapılmış bağımsız gecikme tekrarı olarak sunulmamalıdır.

## RTX 4090 sonucu

16/16 koşu tamamlandı; her biri 32 yeni token üretti, toplam 512 token.
İstemler BOS dahil 26 ve 35 tokendı. Her istem/zarfın her iki yerleşimi ve
iki tekrarında aynı ID'ler, aynı W4/W6 sırası ve **birebir aynı FP32 skor
dosyası** elde edildi (57 veya 66 konum × 32.000 sınıf). Denetleyici
her dosyayı yeniden hash'ledi. 16 ayrı no-swap cgroup'da OOM olmadı.
Ubuntu 24.04, RTX 4090/SM89, sürücü 580.178.04, CUDA 12.0 toolkit,
Samsung 980 PRO/ext4; batch 1, her koşuda yeni süreç, soğuk dosyalar ve
ısınma yok. Aktif KV GPU'da kaldı.

| Host RAM | Ölçü | A: yerleşik giriş, medyan (s) | B: satır + ek paket cache'i, medyan (s) | Dört eşte medyan azalma | Ön kayıt |
|---|---|---:|---:|---:|---|
| 2 GiB | İlk token | 21,055 | 19,914 | %5,43 | Geçti |
| 2 GiB | 32. token | 129,271 | 122,124 | %5,67 | Geçti |
| 2 GiB | Sonraki token aralığı | 3,491 | 3,295 | %5,72 | Geçti |
| 4 GiB | İlk token | 26,746 | 25,676 | %4,05 | Geçmedi |
| 4 GiB | 32. token | 177,719 | 171,279 | %3,59 | Geçmedi |
| 4 GiB | Sonraki token aralığı | 4,865 | 4,697 | %3,48 | Geçmedi |

Yüzdeler dört ayrı eşin `1 − B/A` değerlerinin medyanıdır; yan sütunlardaki
medyanların oranı değildir. Her zarfta dört eşin dördünde de üç süre kısaldı.
Ancak **yalnız 2 GiB zarfı** üç ölçüde de %5 eşiğini geçti. 4 GiB'nin
mutlak süreleri, ısındığında daha yüksek hassasiyet seçilen ayrı bir
çalışmayı gösterir; 2/4 GiB arasında aynı hassasiyette hız kıyası değildir.

32 tokenın tamamında, hizalı projeksiyon + giriş satırı okumalarının
eşli medyan azalması %10,36 / %6,06 (2/4 GiB). Native projeksiyon
H2D baytlarında %9,55 / %6,27; süreç blok okumalarında %10,71 / %6,38.
Bunlar SSD'nin iç NAND trafiği değildir. Sonuç, giriş tablosunu satır
satır okuma **ve** boşalan GPU belleğini paketlere ayırmanın birlikte
etkisidir. İki yeni nesil model veya iki ayrı donanım yok; Q4_K_M'ye
karşı hız veya dil kalitesi üstünlüğü buradan çıkmaz.

Ubuntu deney kökü: `/home/ilkergalipatak/harpq-row-clock.psnrkq`.
Denetimli `audit.json` SHA-256:
`4fb21899f38747c8fffcaf4ac55948f124784eb104e9e660809be960b95cea9d`.
Ubuntu'da sabit denetim kaynağının 464 Python testi ve iki golden kontrolü geçti.
