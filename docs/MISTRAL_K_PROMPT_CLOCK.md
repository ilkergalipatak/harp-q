# Mistral: ilk 16 tokenın GPU açılım ve çarpım maliyeti

Ön kayıt. Tam K ve HQAT ilk erişim yolu, yalnız 4 GiB:
[önceki dış kontrol](MISTRAL_K_ATTEST.md). Aynı iki 16-token girdi,
sekiz seçim, tersine çevrilmiş sıra, her kolda dört taze süreç.
Her iki kol aynı doğrudan dosya okumalarını, tabloyu ve soğuk sayfa
kontrollerini kullanır. Aktif KV GPU'da. Yeni model veya shard yok.

Sorular: (1) İlk forward'daki 224 projeksiyonda, talep edilen düzlemler
yüklendikten sonra, FP32 ağırlığa açılım ve 16 vektörle matmul ne kadar
GPU stream zamanı kaplıyor? (2) Aynı koşuda host'ta okuma, doğrulama,
ikinci kopya ve bloklayan yükleme kaçar saniye? (3) Ölçüm ilk-token
gecikmesini değiştiriyor mu? CUDA olayları aynı compute stream'inde,
çağrı sınırlarında; bunlar salt çekirdek aktifliği veya doğrudan
kazanılabilir süre değildir. CPU ve CUDA saatlerini birbirine ekleme.

Kayıt geçerli olmak için her eşte tam skorları, GPU KV'yi, yerleşim ve
veri faturasını korumalı, OOM/swap veya host sınırı aşımı olmamalı.
Ölçümlü/ölçümsüz ortalama TTFT oranı [0,95; 1,05] dışında ise
profil büyüklüğüne dayanarak kernel yatırımı önerme. Yalnız ölçüm
temsil edici ve açılım + matmul süresi kontrol TTFT'sinin en az %10'u
ise fused prefill prototipi öncelik kazanır. Tamamı kaldırılsa bile
önceki dış kontrolde TTFT hedefine kalan 1,982 s farkı tek başına
kapsayıp kapsamadığı ayrı soru. Bu deneye dış motor hız yarışı veya
iki bütçede başarı denmeyecek.
