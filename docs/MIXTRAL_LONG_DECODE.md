# Mixtral ilk blok: 56 adımlık decode boyunca çıkış hatası

**Ön kayıt (ölçüm öncesi).** Tamamlanan koşu için bkz. [RTX 4090 sonucu ve denetim özeti](MIXTRAL_LONG_DECODE_WSL_RESULT.md).

[Sekiz adımlık deneyde](MIXTRAL_PHASE_VO.md)
prefill W6 → decode W4 packet okumasını azalttı, ancak blok çıktısının BF16'ya
uzaklığı sürekli W6'dan büyüktü. Yeni soru: aynı tokenlarda bu **ek hata** geç
adımlarda ilk adımlara göre artıyor mu? Tek katmana öğretmen zorlamalı girdi
veriyoruz; dil kalitesi, üst katmanlarda hata birikimi veya serbest üretim testi değil.

- Aynı mühürlü WikiText test korpusu (SHA-256 protokolü önceki raporda).
  Eski pilotun isteklerinden ayrı satırlar: 3, 11, 19, 27, 36, 43, 51, 59.
  Satır 63 yalnız ısınma. Her satırın [0:62] kesiti: 6 prefill + 56 ardışık
  tek-token decode; her istekte yeni KV, istek içinde kesintisiz GPU KV.
  Ölçüm: 8 istek × 56 = **448 decode konumu**. Satır/örnek değişimi yapılmaz.
- Kaynak BF16, düz W4 (22), sürekli V/O-W6 (33), yalnız prefill V/O-W6 (32).
  Gate/norm sabit, Q/K/uzmanlar W4. Yeni shard, kalibrasyon veya kernel yok.
  Her aday için bağımsız tek nedensel yoğun kuantize referans ve gerçek paketli
  6+56 yürütme. Top-2 kesin, hidden/router/K/V elemanlarında atol=rtol=0,002.
  Her istek ve adımda paket kimliği ve aşaması, seçilen uzmanlar ve gerçek GPU
  KV geçmişi doğrulanmalı. Isınma da doğrulanır ama sonuçlara katılmaz.
- Çıkış hatası her decode tokenında ayrı hesaplanır:
  ‖hidden_aday − hidden_BF16‖₂ / ‖hidden_BF16‖₂ (FP64 analiz).
  Her istek için art arda 7 adet 8-token ortalaması; ağır normlu konumlara
  fazladan ağırlık verilmez. Birincil fark: karışık eksi sürekli W6 hata farkının
  son sekiz adım ortalaması eksi ilk sekiz adım ortalaması. Pozitif değer
  konumla birlikte farkın arttığını gösterir; sebebini tek başına kanıtlamaz.
- Üç **pilot eleme** sınırı: son dilimde karışık−W6 ≤0,05; bu farkın ilkten
  sona artışı ≤0,02; son dilimde karışık−W4 ≤0,01. Üçünün de sekiz istek
  üzerinden eşlenmiş %95 yüzdelik bootstrap aralığının *üst ucu* sınırın
  altında veya eşit olmalı (10.000 tekrar, seed 20261129). Sayılar göreli L2
  farkının mutlak birimidir. Veri görüldükten sonra ayarlanmaz. Sekiz bağımsız
  istek azdır; eşiği geçmek kalite eşdeğerliği, geçmemek nedensel zarar kanıtı
  değildir. Rota sayıları ve doğrudan okuma baytları yardımcı ölçütlerdir.
  İzli hata çalışmasından gecikme iddiası çıkarılmayacak.

## Devir ve çalıştırma

Mac'te `make check` geçti: 589 Python testi, smoke ve golden kontrolleri;
native testlerde 13 başarılı, 20 Linux/CUDA'ya özgü açık atlama. Sentetik
denetimde yalnız geç adımlara eklenen 0,09 göreli hata farkı geri bulundu;
son paket tanığı kaldırılınca denetim başarısız oldu. Bunlar **model ölçümü
değil**, denetleyicinin kontrolleridir. Komut planı 7 ayrı işçiden
oluşur: bir BF16 referansı ve 22/33/32 kollarının her biri için bir yoğun,
bir gerçek paketli işçi. Yalnız BF16 işçisi shard yolunu alır. Sadece planı
görmek için (GPU, ağ, model dosyası ve çıktı oluşturma gerekmez):

```sh
bash scripts/mixtral_horizon_linux.sh --plan
```

Eski Ubuntu çalışma ağacına veya GitHub'a otomatik olarak yazılmaz.
Mac'te hazırlanan bağımsız Git bundle'ını Ubuntu'ya aktar; bundle'ın yanında
bildirilen SHA-256 ile dosyayı karşılaştır. Ubuntu'da yeni bir dizine
`git clone -b codex/crc32c-acceleration /tam/yol/dosya.bundle YENI_DIZIN`
ile klonla. Yeni kaynak ağacında aşağıdaki komut mevcut proje venv'ini,
ilk shard'ı ve sertifikalı CUDA iz kütüphanesini kullanır:

```sh
bash scripts/mixtral_horizon_linux.sh --run
```

Makine ve GPU hazır değilse durur; eksik bileşenleri indirmez. Yeni çalışma
dizini terminalde yazılır. İlk işçi başlamadan Linux CPU testleri çalışır.
Başarılı koşuda `audit.json` ve `replay.json` aynı olmalıdır. `fidelity`
alanında üç eşik, istek bazında farklar ve yedi dilimin hata ortalamaları;
`arms` içinde oracle karşılaştırması, her decode konumunun hatası, rotalar,
bayt sayaçları ve okuma izi SHA-256 bulunur. Yarıda kalan çalışmanın dosyalarını
silme veya tamamlanmış sayma. Varsayılan runtime politikası değişmedi.
