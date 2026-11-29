# Tam önekte embedding ve çıkış başlığının GPU yerleşimi

## Ölçüm öncesi

Bu deney önceki rank-1 politikasını kullanmaz. Tam HARP-K kontrolünde
aynı GGUF kodlarıyla 32.000×4.096 FP32 embedding ve çıktı matrisi
kalıcı tutulduğunda toplam 1.048.576.000 B gerekir. Alternatif:
her iki matrisin yalnız doğrulanmış K kodları/ölçekleri GPU'da kalıcı;
embedding'de istenen ID'lerin satırları, başlıkta ardışık **128 çıkış
satırı** açılır. Başlık her seferinde bütün 32.000 sınıfı hesaplar.
Projeksiyonlar önceki gibi talepte okunur. KV asla SSD'ye gitmez.

İki yeni süreçte GPU 0, aynı 16 token prefill + 3 ortak geçmiş decode.
Her iki modda da **4 × 32.000** skor eski tam-K canlı ve KV'siz referansa
karşı aynı argmax ve atol=rtol=0,002 içinde olmalı. 224 projeksiyonun
her adımda kaynak ve bayt faturası aynı olmalı. İki ortak matris ilk
kurulumda bir kez tam okunup sonrasında dosyadan yeniden istenmemeli.
Kıyas: canlı PyTorch tahsislerinin model kurulumu sonrası düzeyi ve tüm
istek boyunca zirvesi; ayrılmış bellek (reserved) ayrıca. Başarı için
her iki tahsis metriğinde de **en az 768 MiB** azalma aranır; tüm
istemci VRAM'i, gecikme ya da native kabul tavanı bu sayılardan çıkmaz.
Başka veri, performans istemi veya yeni model indirme yok.

Dört adımdaki bellek ve skor kapısı geçerse, ek regresyon: eski sabit
iki K-tail panelindeki (WikiText, Shakespeare) bütün 8.192 hedef kaybını
arşivdeki aynı tam-önek FP32 sözlük sonucuna karşı sınayacağız. Her bir
hedefte mutlak NLL farkı ≤0,0001 nat ve panel başına göreli PPL farkı
≤%0,001 olmalı. Bunlar açılmış panellerdir; yalnız uygulama eşliği,
yeni kör kalite veya hız sonucu değildir.
