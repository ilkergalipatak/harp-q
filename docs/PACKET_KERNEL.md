# Mistral-7B: tek aşamalı paket çekirdeği

Ön kayıt: eski gerçek Mistral W6 decode izinde 35.328 paket çarpımı,
395,785 ms aygıt süresi; izlenen bütün geçiş 4146,58 ms. Bu eski paketin
ölçümüdür, yeni eşleşmiş karşılaştırmanın paydası değildir. Onarılmış modelin
224 matrisinde tek aşamada 9728 × (128,4096), 1024 × (128,7680) ve
1024 × (128,6656) paket var. Her birinde 128 sütun başına bir FP16 ölçek.

Hipotez: sabit geometride genel 64-bit tile adres hesabı yerine 32-bit
indeks ve kaydırmalar kullanılırsa **aynı** 256-thread toplama ve FP32 FMA
sırasıyla paket süresi düşebilir. Yalnız gerçek modelin tek-aşamalı
paket tüketicisinde deneysel derleme; başka geometri ve resident W4 testi
kontrol yolunda kalır. SSD, doğrulama, H2D, fallback, KV ve cache aynı.

İki Release/SM89 derleme; tek fark `HARPQ_CANONICAL_PACKET`. Ubuntu'da
“The sky is”, batch 1, 4 giriş + 4 çıktı, üç kaynağın ortak tavanı 4 GiB.
Çıkış başlığı akışlı, GPU paket cache'i 1152 MiB. Bütün 7×32000 skorlar
ve trafik önceki yoğun referansla doğrulanmış kayıtlarla **birebir** aynı
olmalı. Device testi 4 GiB düzenindeki ilk sıcak decode: ayrı süreç, MPS
yok; CUPTI'de 35.328 doğru kernel ve fırlatma geometrisi. Her ölçümde GPU
saatleri kaydedilir. Eş sırası A/B, B/A; her iki karşılaştırmada aygıt süresi
en az %15 azalmalı. Bu, statik ggml W4'e karşı %85 verim kapısı değildir.

Süre testi ayrı, profiler kapalı: 2/4 GiB no-swap cgroup, özel 2560 MiB
MPS, yeni süreç ve soğuk dosyalar; ilk ve son token ile üç decode aralığının
medyanı. Her bütçede iki ters sıralı eş. Her iki eşte en az %5 iyileşme
olmadıkça ilgili ölçü için kazanım yok. Tek istem kalite/latency Pareto
kanıtı değildir. Varsayılan değiştirilmez.
