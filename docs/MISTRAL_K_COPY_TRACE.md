# Mistral ilk token: ikinci host kopyası mı, GPU yüklemesi mi?

Ölçüm öncesi protokol: mevcut tek-çerçeve okuması, paralel gövde/çerçeve
SHA ve aynı native açılım. Yalnız teşhis kolunda CPU monoton saatiyle
(1) aç/doğrudan oku/kapat, (2) değişmez gövdeyi oluştur/doğrula ve
varsa sonraki okumalar için parça özetlerini kur, (3) bu gövdeden
NumPy kopyası ve CPU tensörü oluştur, (4) bloklayan CUDA yüklemesi ve
reshape çağrısını ölç. Sonuncu GPU'daki önceki işin beklemesini ve
hedef tahsisini içerebilir; saf PCIe süresi değildir. Yeni eşitleme yok.
İlk decoder geçişinden sonra sayaçları çıkar. Norm, embedding ve LM head
bu bileşenlerin dışında ama uçtan uca sürede. Ağırlık indirme yok.

Mistral-7B-v0.1 tam HQKA0001, RTX 4090 GPU 0, batch 1, 16 giriş + 8
seçim. 2/4 GiB, swap yok, soğuk guest dosyaları, ek ısınma yok. Önceki
sabit iki metin/geçmiş, düz ve ölçümlü yol, ters sıralı iki tekrar:
16 yeni süreç. Sayısal eşlik, 224 projeksiyon/480 çerçeve, her aşamanın
okuma ve H2D baytları, doğrulaması, GPU KV/belleği denetlenecek.
Her bütçede dört eşleşme tam olmalı. Ölçümlü/düz ortalama TTFT oranı
0,95–1,05 dışındaysa süreleri o bütçedeki düz yola genelleme.
İkinci CPU kopyasına tek başına yatırım için iyimser tarama eşiği:
dört istekte ortalama kopya süresi / ortalama TTFT ≥%10. Aksi halde
sadece kopya kaldıran yeni bir GPU backend'i yazma. Bu bir hızlanma
ölçümü değil; pozitif çıkarsa ancak gerçek eşlenik A/B'ye izin verir.
