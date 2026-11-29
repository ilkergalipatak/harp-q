# Mixtral: yeni metinlerde blok 2'den blok 4'e

## Doğrulanmış sonuç — 29 Kasım 2026, WSL2 / RTX 4090 GPU 0

**Evet, önceden belirlenen blok 2 → 4 karşılaştırmasında ek hata azaldı.**
Sekiz yeni metnin sekizinde de Δ₄ < Δ₂. Ortalama Δ₄−Δ₂ **−0,18499**
(eşlenmiş %95 bootstrap aralığı **[−0,53864; −0,00657]**).
Bu sayı BF16'ya göre normalize edilmiş hata farkıdır; yüzde doğruluk kaybı değildir.

| Blok | Sürekli V/O-W6 | Prefill V/O-W6 → decode V/O-W4 | Ek hata Δ |
|---|---:|---:|---:|
| 0 | 0,17811 | 0,21540 | +0,03729 |
| 1 | 0,64531 | 1,20146 | +0,55615 |
| 2 | 0,54192 | 0,90170 | +0,35977 |
| 3 | 0,46465 | 0,72080 | +0,25616 |
| 4 | 0,41460 | 0,58938 | +0,17478 |

Tablo her kolda 8 × 56 eşlenmiş decode konumunun ortalamasıdır. Blok
2→3 farkı −0,10362 [−0,31016; +0,00035], 3→4 farkı
−0,08138 [−0,22882; −0,00639]. Ortalama her iki geçişte de düştü;
ilk geçişin aralığı tek başına sıfırı dışlamadı. Blok 0→2 için yeni
panelde +0,32248 [−0,02099; +1,00730] bulundu: önceki paneldeki
[0→2 düşüşü](MIXTRAL_DEPTH_PILOT.md) burada tekrarlanmadı.
Beş katman boyunca sürekli bir azalma yok ve W4'e geçiş hiçbir katmanın
ortalamasında sürekli W6'dan daha düşük hata vermedi.

### Ortalama neden tek başına yanıltıcı?

İstek başına 2→4 farklarının medyanı **−0,00906**. Test başlangıcı
40000 olan metnin farkı −1,42087; sekiz metindeki toplam azalmanın
%96,0'ı buradan geliyor. Diğer yedi metnin ortalaması −0,00844. Bunlar
sonuç görüldükten sonraki duyarlılık kontrolleridir; birincil analizden
hiçbir metin veya token çıkarılmadı.

Bu metnin **29. decode tokenında** (1 tabanlı; ham dosyada altı prefill
sonrasında `hidden[34]`), blok 1'de çıkış L2 normları BF16 / sürekli W6 /
geçiş için **5,69 / 1.191,53 / 2.521,95**. BF16 top-2 seçimi [2,0],
iki kuantize yolunki [3,0]. Blok 4'te aynı tokenın normları
**17,90 / 1.202,42 / 2.531,71**: BF16 normu büyürken büyük kuantize
aktivasyonlar kaybolmuyor. Bu nedenle bu tokendaki göreli farkın küçülmesi
mutlak sapmanın düzeldiğini göstermiyor. Rota farkı gözlemidir; uzman 3'ün
veya V/O'nun tek başına sebep olduğu henüz gösterilmedi.

### Denetim ve yeniden üretim

- Yalnız üçüncü shard indirildi; WSL'de tam boyut ve aşağıdaki resmî
  SHA-256 doğrulandı. Blok 1/2 paketleri önceki koşudan, blok 0 ilk
  paketten yeniden kullanıldı. Fiziksel GPU:
  `GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8`; PyTorch 2.7.1+cu126.
  Mac ve WSL'de 604 taşınabilir test geçti. GPU kaynağı/ön kayıt:
  `52fae088d050a5a211e8cf79baca201a206c0985`.
- Beş kol tamamlandı: BF16, iki yoğun kuantize oracle, iki gerçek
  paketli politika. İki politika × 9 istek (ısınma dahil) × 5 blok:
  90 doğrulamada sıralı top-2 ve hidden/router/K/V kontrolleri geçti.
  Her kolun ardışık GPU aktivasyonlarının özetleri, ortak prefill
  ve KV değerleri doğrulandı. Tam ilk-okuma izi ve yeniden kullanım
  sayaçları denetimle eşleşti.
- Bu **katman başına talep önbelleği** ile iki kol da ısınma dahil
  beş blokta toplam **3.970.662.400 hizalı bayt** okudu
  (blok başına 794.132.480). Dolayısıyla bu ayarda geçişin **ilave SSD
  bayt tasarrufu yok**. Prefill'de istenen yüksek V/O paketleri zaten
  katman bitene kadar tutuluyor. Bu bir gecikme veya sıfır-cache
  karşılaştırması değildir.
- WSL kökü `~/harpq-wsl-preflight.LPsJWC/depth-04.mfd6TV/`, kanıt
  `evidence.sZbn4M/`; beş paket kimliğinin listesi `packs/pins.json`
  SHA-256 `c50a9af302c6fa9b711994d0b84431b67f1275d8dbf2fe92e07144a04c39e010`.
  `audit.json` ve aynı koşunun çevrimdışı `replay.json` dosyaları WSL ve
  Mac'te byte düzeyinde aynı: SHA-256
  `c3e6217e8aadb2ba594f8044a5f0c01ec80a96d734f2acbe0c2e9602051a011a`.
  Bağımsız FP64 hesabı ham hidden çıktılarından birincil ve komşu farkları,
  ortalamaları ve güven aralıklarını yeniden üretti. Küçük kanıt kopyası:
  `build/mixtral-depth5-sZbn4M/` (Git dışında).

Mevcut paketlerle aynı deneyi yeni bir kanıt dizininde çalıştırmak için:

```sh
base="$HOME/harpq-wsl-preflight.LPsJWC"
bash scripts/run_mixtral_depth_wsl.sh "$base" "$base/depth-04.mfd6TV" GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8 "$base/depth-012.umUm6K"
```

**Sıradaki araştırma sorusu:** Yeni shard almadan sorunlu tokenın blok 1
girdisini, router seçimini ve uzman çıkışını ayrı ayrı sabitleyip büyük
aktivasyonun nerede oluştuğunu bulmak. Tam 32 katman, logit, perplexity
veya serbest üretim kalitesi hakkında henüz sonuç yok.

## Ön kayıt — GPU sonuçları görülmeden

1. Kaynak önceki çalışmayla aynı resmi Mixtral-8x7B-v0.1 revizyonu
   `fc7ac94680e38d7348cfa806e51218e6273104b0`. Yalnız shard 3 yeni:
   4.983.004.016 bayt, SHA-256
   `09621567158d20692972a3458463550ea5a1ab2e327f4937aa27512e201fbdf1`.
   Shard 2/3 blok 3'ün 12/19 tensörünü, shard 3 blok 4'ün 31/31 tensörünü
   sağlar. Blok 5 eksik: çalıştırma. İlk üç paketi yeniden kullan.
2. WikiText-2 raw test'in yerel kopyası ve önceki tokenizer. Eski 64 pencereyi
   token token yeniden üret. Yeni başlangıçlar: 1000 (yalnız ısınma), 40000,
   80000, 120000, 160000, 200000, 240000, 280000, 320000. Her kesit 6 prefill +
   56 decode. Önceki 64 pencereye 64 token mesafe ve eski/yeni kesitler arasında
   12-gram tekrarı olmaması zorunlu. Dondurulan yeni kimlik dosyası:
   `ce5432904204c4369e31919b7dc99e14e55ee32dbf8a8d0a70d43427a1e8e3ef`.
3. Gerçek blok 0→1→2→3→4; aynı istek, aynı konum, her kol kendi aktivasyonunu
   sonraki katmana GPU'da taşır. W6 yalnız V/O içindir; Q/K ve uzmanlar W4.
   BF16 kaynak, sürekli W6 ve prefill W6 → decode W4. Her politika için ayrı
   tek geçişli nedensel yoğun oracle ve gerçek 6+1×56 paketli yürütme.
4. Birincil: aynı yeni girdilerde Δ₄−Δ₂. Δ, token başına BF16'ya göre göreli
   L2'nin karışık eksi sürekli W6 farkı. Sekiz istek üzerinden eşlenmiş 10.000
   bootstrap, tohum 20261129, iki taraflı %95 yüzdelik aralık. Üst uç <0 ise
   net azalış; alt uç >0 ise artış; aksi hâlde belirsiz. Δ₃−Δ₂ ve Δ₄−Δ₃'ü
   ayrıca bildir; net azalış tek başına monotonluk değildir. Eski panel ile
   yeni panel arasında metinleri eşleme. Bu son-logit veya dil kalitesi testi değil.
5. Tüm girdilerde birebir sıralı top-2, hidden/router/K/V için
   `atol=rtol=0.002`; aynı iki politikanın prefill'i bit düzeyinde eşleşmeli.
   Blok başına boş başlayan talep önbelleği: attention 256, seçildikçe açılan
   sekiz uzmanın her biri 576 adet 256 KiB GPU slotu; toplam en fazla 1216 MiB.
   RAM ağırlık önbelleği yok. Yeni blokta eski oturumlar kapanır. Beklenen
   ilk taleplerin dosya/ofset/uzunlukları gerçek okumalarla; tekrar talepleri
   GPU isabet sayaçlarıyla birebir eşleşmeli. Sıfır-cache koşusuyla hız/I/O
   kıyası yapma. Tam denetim ve aynı çıktıları kullanan çevrimdışı replay
   eşleşmeden kalite sonucu verme.
