# Mistral-7B: istek üzerine dolan sıkıştırılmış önbellek

## Ön kayıt

[Doğrulanmış native üretim](ANCHOR_NATIVE_DECODE.md) ile aynı model,
kalite tablosu, GPU 0, tek akış, boş paket önbelleği, dört tokenlık prompt
ve dört greedy çıktı. İki BF16 kaynak dizini native sürece kapalıdır.
Önbellek yalnız seçilmiş tam projeksiyon öneklerini tutar. Manifestten
yer ayırmak veri okumaz; ilk gerçek çağrı gelince paketler doğrulanır.
Tek oturum, sabit manifest ve hassasiyet tablosu. GPU isabetinde depolama
ve H2D yoktur; RAM isabetinde depolama yoktur, sıkıştırılmış veri pinned
staging üzerinden yeniden H2D gider. Aktif KV cihazdan çıkmaz.

Önceden sabitlenen yerleşim: hizalı dosya baytı / sıkıştırılmış bayt oranı
azalan sırada, eşitlikte matris adı; önce GPU, kalanlardan RAM. Bu basit
yöntem optimumluk iddiası taşımaz. Sırasıyla 2 ve 4 GiB gerçek cgroup
RAM tavanı, sıfır swap. Her bütçede yeni süreçte üç kol: önbelleksiz,
yalnız 512 MiB GPU, aynı GPU + 384 veya 2.304 MiB pageable host RAM.
Kotalar yalnız ağırlık önbelleğidir, tüm süreç için bellek tüketimi değildir.

| Önceden hesaplanan B/ileri geçiş | Doğrudan paket dosyası | Sıkıştırılmış H2D |
|---|---:|---:|
| İlk prefill (her kol); sıcak, önbelleksiz | 5.475.663.872 | 5.343.543.296 |
| Sıcak, yalnız GPU | 4.922.671.104 | 4.807.000.064 |
| Sıcak, GPU + 384 MiB RAM | 4.508.975.104 | 4.807.000.064 |
| Sıcak, GPU + 2.304 MiB RAM | 2.433.875.968 | 4.807.000.064 |

Başarı: her token ve her projeksiyonda gerçek kaynak, okuma ve H2D
beklenenle eşleşmeli. Süreç blok-okuma sayacı ayrıca kontrol edilir.
Üretilen 32.000 logitin tamamı önceki native kaydın ham özetiyle aynı
olmalı; o kayıt tam-geçmiş oracle ile bağımsız denetlenmiştir. Hiçbir
shard veya paket yeniden indirilmez. Bu test p95, güç, fiziksel NAND,
PCIe veriyolu trafiği veya toplam GPU tavanına dair kanıt değildir.
