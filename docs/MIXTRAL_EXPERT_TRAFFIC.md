# Mixtral bloğu: seçilen uzmanları okumanın etkisi

**Sonuç:** RTX 4090'da, küçültülmüş bir Mixtral decoder bloğunun W6 tek
pozisyon adımında router 8 uzmandan 2'sini seçti. Seçilmemiş 6 uzman
için doğrudan ağırlık okuması yapılmadı. Sekizini de hesaplayan kontrol
ile gizli çıktı, router logitleri, top-2 ve KV bit düzeyinde aynıydı.
Bu, **sentetik ağırlıklarla** bir yürütme testi; eğitilmiş Mixtral çıktısı,
tam model üretimi, hızlanma veya rakiplere üstünlük sonucu değil.

## Hangi iki yol karşılaştırıldı?

İki ayrı süreç aynı paketleri, aynı dört girdiyi ve aynı gate'i kullandı.
Her biri üç pozisyonu birlikte, ardından bir pozisyonu mevcut GPU KV ile
işledi. Normal yolda yalnız seçilen uzmanlar kendilerine yönlendirilen
satırları işledi. Kontrolde sekiz uzman da bütün giriş satırlarını işledi,
ama toplama yine yalnız gerçek top-2 katsayıları ve ilgili satırlar girdi.
Bu kontrol, normal bir MoE kütüphanesini veya rakip bir yöntemi temsil etmez.
Dört attention projeksiyonu iki yolda da aynı; iki uzman oturumu açılabilir,
GPU/RAM ağırlık cache bütçeleri sıfır. Gate ve normlar yerleşik; model
aktivasyonları native projeksiyonlar arasında GPU'da kaldı.

| W6, tek blok (bayt) | Seçili, 3 pozisyon | Sekizi, 3 pozisyon | Seçili, 1 pozisyon | Sekizi, 1 pozisyon |
|---|---:|---:|---:|---:|
| Ayrı hesaplanan uzman | 3 | 8 | 2 | 8 |
| Uzman ağırlığı, doğrudan dosya okuması | 1.253.376 | 3.342.336 | 835.584 | 3.342.336 |
| Attention + uzman, doğrudan dosya okuması | 1.474.560 | 3.563.520 | 1.056.768 | 3.563.520 |
| Attention + uzman, native ağırlık H2D sayacı | 1.098.864 | 2.668.584 | 784.920 | 2.668.584 |

Üç girişin seçimi sırasıyla `[2,0], [2,0], [2,7]`, tek girişinki `[0,1]`.
Uzman okumalarının %62,5 ve %75 azalması bu seçimlerin sonucudur; bütün
blok için yüzdeler daha düşük, çünkü attention yine okunuyor. Dört prefix'in
tamamında iki native yolun beşer çıktı dosyasının hash'leri aynı. Bağımsız
yoğun kuantize referansa toleransla karşılaştırma da geçti. W6'da orijinal
sentetik ağırlığa göre sıralı top-2 **3/4** pozisyonda korundu: doğru
paketlerin okunması, kuantizasyonun router'ı hiç değiştirmediği anlamına gelmez.

## Ölçümün sınırı

Ubuntu 24.04.4, ext4, RTX 4090, sürücü 580.178.04, Torch 2.7.1+cu126,
Transformers 4.51.3; FP32 hesap, TF32 kapalı, batch=1, hidden=256,
FFN=512, 8 uzman. Zamanlama veya warm-up protokolü yok. Her native
koşudan önce yalnız deney paketinin 1.227 dosya sayfasının işletim sistemi
önbelleğinde olmadığı `mincore` ile doğrulandı. Prefix'ler W2/W4/W6/W8
sırasıyla aynı süreçte çalıştı; **her bir W6 adımı soğuk başlatılmadı**.

Her başarılı `io_uring_submit` için tanılama kütüphanesi gerçek
`O_DIRECT` SQE'sinin aygıt, inode, ofset ve uzunluğunu kaydetti. Ayrı
denetleyici bu sırayı doğrulanan v2 index'leri, referans top-2 ve çağrı
sınırlarından yeniden kurdu: iki ileri geçiş × dört prefix toplamında
630 seçili ve 1.720 kontrol isteği, sıfır uyuşmazlık. W6 decode izinde
aynı 12.288 B'lık, aynı ofsetteki uzman 0 kaydı uzman 7'nin gerçek inode'u
ile bellek içinde değiştirildiğinde 333 numaralı kayıt reddedildi. Ham
iz değiştirilmedi. H2D değerleri native sayaçlardır, ayrı bir PCIe ölçümü
değildir. Dosya okuması NVMe donanım sayacı değildir: ilk W2 seçili
geçişinde tüm sürecin Linux `read_bytes` artışı 2.973.696 B iken
doğrudan paket isteği 630.784 B idi; ilk uzman açılışındaki bütünlük
okumaları gibi maliyetler süreç sayacında ayrıca yer alır.

## Çevrimdışı tekrar

Kaynak `a0a9658`. Çıktı dizini **yeni** olmalı. Tanılama kütüphanesinin
derlemesinde `HARPQ_ENABLE_CUDA=ON`, mimari 89 ve
`HARPQ_TRACE_PACK_SUBMITS=ON` gereklidir. Normal kütüphane, bu tanılama
seçeneğinde herhangi bir paket üretmeden reddedilir.

```sh
E=/home/ilkergalipatak/harpq-moe-control.3hxD6h
F=/home/ilkergalipatak/harpq-mixblock.lzQO1n/mini-source
LIB=/home/ilkergalipatak/harpq-native-extent.psIVkZ/src/build/tr/native/cuda/libharpq_torch_projection.so
export PYTHON=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
cd "$E/verified"
bash scripts/mixtral_block_pilot.sh fixture "$F" "$F/model-00001-of-00019.safetensors" \
  "$LIB" "$E/fixture-repeat" --traffic
```

Entegre koşunun kanıtı: `$E/integrated-fixture/traffic.json`, SHA-256
`5f3d38e01879a83610779ff49b882f55149316dcf7e012ca66f884c6c96671fb`;
paket receipt `ed05c9d39e714d2ee746e56d34ffa66daf80ee4c7e281d3503422cbd8b812e13`.
Bu deneyin kapsamadığı, oturum açılışındaki bütünlük taramaları için
[isteğe bağlı uzman başına fiziksel paket doğrulaması](MOE_DEMAND_OPEN.md) ayrı ölçülür.
Aynı ham kanıt CPU'da yeniden okunabilir. Yeni dizinde yeni inode'lar
nedeniyle iz hash'leri değişebilir; eşlik, çağrı sırası ve paket baytları
karşılaştırılır. Mac ve Ubuntu'da 346 Python testi geçti; Mac native
derlemesinde 12 test geçti, 19 platform testi açıkça atlandı. Gerçek
ağırlıklarla sonraki deney için [tek shard kapsamı](MIXTRAL_CHECKPOINT_BLOCK.md)
geçerlidir; bu çalışmada model indirilmedi.
