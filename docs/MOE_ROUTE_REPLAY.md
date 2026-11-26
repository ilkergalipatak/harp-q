# Eğitilmiş MoE kararlarının HARP-Q önbelleğinde tekrarı

**Ölçümden önce:** Mixtral ilk shard'ı bu ortamda yok. Bunun yerine
[yayıncının iz kaydı](https://huggingface.co/datasets/carlosfelipe/moe-anywhere-routing-traces/tree/323f524347d1239825a03e267a2bcb1e026aa5d9)
üzerinde başka bir modelin gerçek seçimlerini incele. Yalnız
`e2-hidden.parquet` alınır: ismine rağmen aktivasyon veya ağırlık değil,
decode sırasında seçilen uzmanlar ve katsayılardır. SHA-256
`f54113bb036721b057756b44dcca07fd02326df8e2812d91e1a97ca65d626806`,
Apache-2.0. Kayıt yayıncıya göre llama.cpp Q4_K_M, greedy decode, RTX 5050
üzerinde Sage-A1.5'ten alınmıştır. [Model yapılandırması](https://huggingface.co/InternScience/Sage-A1.5/blob/3882c7b090dd36a8fa426d29c973014f7eacaa73/config.json):
40 katman, katman başına 256 yönlendirilebilir uzman, token başına 8
seçim, hidden 2.048, uzman FFN 512. Her konumda çalışan ortak uzman ayrı.

20 isteğin her birinde 256 ardışık decode konumu, tüm 40 katman. İstek
ve katman sınırında önbelleği sıfırla; hiçbir token veya katman seçme.
Her uzmanı tek bir anahtar olarak tut: üç projeksiyonunun iki sıralı
HARP-Q aşaması (W4) birlikte gelir. Bu varsayımsal W4 **boyutu**,
Q4_K_M ağırlıklarını HARP-Q ile aynı yapmaz, seçimler yeniden hesaplanmaz.

**Eşlenik iki yol:** Sıralı LRU sekiz router kimliğine sırayla dokunur.
Diğer yol, aynı token'ın kapıdan henüz çıkmış sekiz kimliğinden
önbellekteki isabetleri korur, sonra eksikleri kabul eder. Gelecek token
bilinmez. Token sonunda LRU sırası aynı; farklılık sadece o token içinde
henüz kullanılmamış bir isabetin erkenden dışarı atılmasıdır. İstek
başında soğuk, katman başına GPU/RAM toplam kapsayıcı koltuk sayıları
**8/32 ve 16/64**. GPU aynı uzmanı içeren RAM listesinin altkümesi;
RAM güncelliği GPU isabetlerinde de yenilenir. Disk için eksik RAM koltuğu,
H2D için eksik GPU koltuğu say. Ortak uzman, attention, başlık açılış
maliyeti, KV, disk OS-cache ve gerçek aktarım zamanlaması modele dahil değil.

Birincil ölçüler her iki bütçede seriye göre H2D ve SSD istek farkı.
Her iki bütçede de H2D en az %1 azalıp SSD artmazsa **fiziksel aktarım
mikrodeneyine** geç; aksi halde bu sonucu çalışma zamanına taşımayı ertele.
Ek tanı: komşu token'ların kesişimi ve dört ardışık token'ın farklı uzman
sayısı; dört token'ı birlikte okumak sıradan oto-regresif üretimde bedava
değildir. CPU LRU ve RTX 4090'da bağımsız son-kullanım sırası hesabı
tüm istekler için tam eşit olmalıdır. Veri hazır kullanıldığı için bu,
önceden görülmemiş dil kalite testi veya yayıncının tekrarından bağımsız
bir model üretimi değildir.

**Fiziksel takip koşusu (sonuçlar alınmadan sabit):** İlk istek (en küçük
kimlik), ilk katman, ilk 32 decode konumu, ilkinde boş önbellek. GPU/RAM
koltukları ve iki politika aynen korunur. Ayrı bir özel banka dosyasında
256 uzmanın her biri için gerçek boyut ve biçimde fakat **sentetik**
üç projeksiyon × iki aşama: uzman ağırlığı modelden gelmez. Bütün
bankayı GPU'ya veya RAM'e koyma. SSD'den her eksik uzman için tek
bitişik hizalı extent'i `O_DIRECT` ile gerçek pinned RAM koltuğuna al,
gerçek CUDA kopyalarıyla yalnız mantıksal paket baytlarını GPU koltuğuna
gönder. Kimliklerin sırası değişmesin. Her istenen uzmanın GPU'dan geri
okunan tam paket içeriği bağımsız kaynak SHA-256'sını vermeli. Dört
koşunun istek ve bayt sayıları o seçilen 32 konumun CPU hesabına birebir
uymalı. Ortalama tüm izdeki yüzdeyi bu alt örnekte şart koşma. Bu bir
aktarım mikrodeneyi; native `io_uring` serving, FFN hesaplama, dil kalitesi
veya gecikme ölçümü değildir. Geri okuma yalnız doğrulama içindir.

## Sonuç 1 — Tam yönlendirme izi, hesaplanan aktarımlar

5.120 decode token'ı, 204.800 katman–token, 1.638.400 uzman isteği.
Ardışık iki token aynı katmanda ortalama **2,83/8** uzmanı paylaştı
(204.000 çift). 51.200 ayrık dörtlüde 32 ayrı seçim yerine ortalama
**21,43 farklı uzman** vardı. Katmanlar arası aynı sayısal uzman kimliği
aynı ağırlık sayılmadı. Bu Sage izidir, Mixtral ölçümü değildir.

| GPU / RAM uzman koltuğu (katman başına) | H2D yüklemesi, seri → korumalı | Azalma | SSD okuması, seri → korumalı | Azalma |
|---|---:|---:|---:|---:|
| 8 / 32 | 1.230.667 → 1.061.823 | %13,72 | 629.438 → 616.156 | %2,11 |
| 16 / 64 | 873.235 → 834.281 | %4,46 | 377.196 → 372.124 | %1,34 |

Her istekte iki bütçe için de düşüş vardı. Bağımsız CPU ve CUDA
hesapları **800 istek–katman çiftinin her birinde** iki kolun tüm maliyet
ve dağılım sayaçlarında tam eşleşti. Bir W4 uzmanının fiyatı: 48 paket,
1.672.128 mantıksal / 1.835.008 hizalı bayt. Tüm 40 katmana ayrılmış
uzman koltukları için bu 0,498 / 2,188 GiB veya 0,997 / 4,375 GiB
GPU / RAM demek; bütün modelin bellek kullanımı değil. Ön eşik iki
bütçede de geçildi. İz tekrarı model kalitesini veya gerçek süreyi ölçmez.

## Sonuç 2 — Ubuntu / RTX 4090 üzerinde ölçülen gerçek aktarımlar

İstek 0 (kod), katman 0, konum 21–52, 32 ardışık token. Donanım:
Ubuntu 24.04.4, ext4 (`/dev/nvme0n1p4`), RTX 4090 24.564 MiB,
sürücü 580.178.04, Torch 2.7.1+cu126. Her kolun başında dosyanın
114.688 sayfası işletim sistemi cache'i dışında. Her bütçede bir eşlenik
çift, süre/ısınma kıyaslaması yok. Kaynaktaki gerçek yönlendirmeye uygun
sentetik paketler, önceden ayrılmış fiziksel RAM/GPU koltuklarına aktarıldı.

| GPU / RAM | Doğrudan okunan MiB, seri → korumalı | Azalma | GPU'ya kopyalanan MiB, seri → korumalı | Azalma |
|---|---:|---:|---:|---:|
| 8 / 32 | 339,50 → 327,25 | %3,61 | 390,69 → 374,75 | %4,08 |
| 16 / 64 | 271,25 → 266,00 | %1,94 | 366,77 → 358,80 | %2,17 |

Linux süreç `read_bytes` sayacı dört koşuda da dönen `O_DIRECT` baytlarıyla
birebir eşleşti. H2D baytları senkronizasyonu tamamlanan gerçek CUDA
kopyalarının boyut toplamıdır, PCIe donanım sayacı değil. Her koşudaki
256 tam teslimatta GPU içerik hash'leri kaynakla aynı; dört kolun teslim
sırası özeti de aynı. Eşitlik logit veya dil kalitesi eşitliği değildir.
Sürecin tüm 448 MiB'lık dosyayı hazırlarken veya offline hash alırken
okuması çalışma zamanı verisine dahil değildir.

**Karar:** Top-k geldikten sonra o adımda kullanılacak mevcut paketleri
korumak, gerçek bir yönlendirme izi ve iki sınırlı fiziksel düzenekte işe
yaradı. Bunu sıradaki Mixtral native deneyinde yalnız **isteğe bağlı** dene;
uzman oturumunun yeniden açılmasını, H2D ve fiziksel SSD okumalarını ayrı
say. Top-2/8 Mixtral ve top-8/256 Sage aynı değildir; gerçek Mixtral
ağırlığıyla native logits, KV ve gecikme karşılaştırılmadan hız/kalite
veya genel üstünlük iddiası yoktur.

## Yeniden çalıştırma

Ubuntu çalışma dizini `/home/ilkergalipatak/harpq-router-replay.G4AKZf`.
Ön kayıt `d9c12f5`, tam iz `37a0e46`, fiziksel deney `d8df4f6`.
Mac ve Ubuntu'da 552 Python testi geçti. İki doğrulama dosyası:

- `proof.json`: `6af0e7e02ae02109cbfb5c958f7148971035441bc983eb022bbecb1c9285ed79`
- `physical/audit.json`: `0f03a7e7b403b88a48968bfd54a386438e912bca00260fc52a142c56b94575de`

```sh
export PYTHONPATH=src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
"$PY" scripts/replay_sage_routes.py "$E/e2-hidden.parquet" "$E/new-proof.json"
"$PY" scripts/sage_transfer_probe.py "$E/e2-hidden.parquet" "$E/new-proof.json" "$E/new-physical"
```

Yeni hedefler kullan. Aynı Torch/CUDA'lı bu host için fiziksel deney
tam iz raporunun yayınlanan SHA-256'sını ister. Büyük banka, iz ve ağırlık
Git'e eklenmez; Sage model ağırlığı hiç indirilmedi.
