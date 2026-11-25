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
