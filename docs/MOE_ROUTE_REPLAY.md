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
