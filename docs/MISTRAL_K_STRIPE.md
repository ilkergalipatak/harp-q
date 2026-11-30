# Mistral: RAM'deki FFN satırlarını istek anında CPU/GPU arasında bölmek

**Karar: dörtte bir satırı her tokenda GPU'ya gönderme.** Gerçek örtüşme
seri bölmeye göre ortalamayı %13,26 düşürdü ama mevcut yerleşimi değiştirmeyen
CPU kontrolüne göre süre %37,71 arttı. Birincil kapı 0/4; aday varsayılan
yapılmadı ve yeni bir dış kontrol serisine geçirilmedi.

| RAM FFN'lerinin hesabı | İlk token (s) | Sıcak ortalama (ms) | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|
| Tüm satırlar CPU | 8,061 | 125,00 | 110,84 | 199,80 |
| ¼ GPU + ¾ CPU, seri | 7,946 | 198,46 | 185,11 | 280,81 |
| ¼ GPU + ¾ CPU, örtüşmeli | 7,766 | 172,14 | 160,80 | 261,44 |

### Neden?

Her sıcak tokenda CPU kontrolünün ağırlık H2D'si 7.077.888 B iken bölme
her iki kolda da **tam 706.019.328 B (673,31 MiB) ekledi**. Üç kolda da
sıcak guest süreç okuması sıfır: bu maliyet SSD okuması değil. Seri kolda
GPU olayını beklemek ve durumunu sorgulamak ortalama 31,14 ms/token,
örtüşmeli kolda yalnız 0,12 ms/token. Örtüşmeli 2.240/2.240 çağrıda GPU
olayı CPU çarpımından önce bitmemiş, CPU'dan dönülünce bitmişti. Bu
iki noktadaki durum kanıtıdır; PCIe kullanım yüzdesi ölçümü değildir.

Örtüşmeli kolda düzlemleri geçici tamponlara kopyalayıp GPU hesabını
kuyruğa vermek 51,37 ms/token tuttu (saf DMA süresi değil). CPU
çarpımlarının süresi 68,29'dan 62,44 ms'ye indi; bu tasarruf taşıma
maliyetini karşılamadı. Ek GPU işi ancak decode'da başladığından küçük
TTFT farkını bölmenin sağladığı bir hızlanma olarak yorumlamıyoruz.

### Doğruluk, bellek ve kapsam

Fiziksel GPU 0 RTX 4090, WSL2/ext4, Windows sürücü 610.88, Threadripper
PRO 9955WX, PyTorch 2.7.1+cu126, TF32 kapalı, batch 1, ek ısınma yok.
12 normal bitiş, her süreçte soğuk guest sayfaları doğrulandı, sekiz
gerçek seçim yapıldı. Her kolda 28 sıcak aralık ölçüldü. İlk logit
satırları ve CPU kontrolünün tüm skorları dondurulmuş referansla bit bit
aynı; seri ve örtüşmeli skor dosyaları da birbirleriyle bit bit aynı.
Bölünmüş yol ve CPU arasında 32.000 sözcüklük tüm satırlarda tolerans
dışında skor yok; en büyük mutlak fark 0,001703'ten küçük. Bunlar iki
metindeki uyumdur, yeni bir dil kalitesi genellemesi değildir.

Üç kolda da kalıcı yerleşim, GPU KV ve transfer yuvaları aynı. Her kolun
gözlenen en yüksek PyTorch allocated/reserved değerleri 1.779,85 /
1.954,00 MiB; en yüksek host cgroup zirveleri sırasıyla 4.024,45 /
4.024,60 / 4.024,78 MiB. Tüm istemci VRAM'i veya fiziksel NAND trafiği
hakkında ek iddia yok. CPU kolu sadece RAM FFN'lerini tarif eder;
modelin geri kalanı aynı GPU yolunu kullanır.

## Ölçüm protokolü

Ölçümden önce belirlenen karşılaştırma: önceki [4 GiB SHA çalışmasındaki](MISTRAL_K_NATIVE_AUTH.md)
aynı iki istek (16 giriş, sekiz seçim, batch 1; bir serbest, bir ortak geçmiş).
Her istekte üç kol, iki ters sırada, toplam 12 soğuk süreç. Yeni model yok.
GPU 0, aynı donanım/sürücü, aynı sabit RAM/GPU ağırlık yerleşimi, 4 GiB
süreç grubu RAM tavanı, sıfır swap. WSL toplam istemci VRAM'ini sınırlamıyor.
İlk ileri geçişte aynı eşzamanlı SHA ve aynı yerel GPU açılımı kullanılır.

- **CPU:** yalnız RAM'e atanmış 80 FFN projeksiyonu tüm satırlarıyla CPU'da.
- **Seri:** decode sırasında bu projeksiyon çağrılınca mevcut çift transfer
  tamponu ile satırların ilk dörtte birini GPU'ya taşı ve hesapla. GPU olayı
  tamamlanınca kalan satırları CPU'da hesapla.
- **Örtüşmeli:** aynı baytlar, aynı satırlar ve aynı operatörler; CPU kısmı
  başlamadan GPU olayını bekleme. GPU KV ve ana aktivasyon yolu değişmez.
  Girdi vektörünün CPU kopyası ve CPU sonucunun dönüşü süreye dahildir.

Birincil karşılaştırma örtüşmeli / CPU: sıcak ortalamada en az %10 ve dört
eşleşmenin her birinde iyileşme; p95 ve TTFT en çok %5 kötüleşebilir.
Seri / örtüşmeli yalnız mekanizma kontrolüdür. Tüm kollarda aynı sekiz
seçim ve eşlenmiş 32.000 logitte mutlak hata ≤ 0,002 + 0,002 × |referans|.
Soğuk ilk satır ve CPU kontrolü sabit referansla, iki bölünmüş kolun
tüm skorları birbiriyle bit düzeyinde eşleşmelidir. Tam katman ve aktif
KV, okunan model baytları, aynı yuva boyutları, CPU/GPU taşıması, bellek
zirveleri ve sıcak süreç okuma artışları denetlenecek. OOM ve başarısız
eşleşmeler saklanır. Bu, özgün 2+2+2+2 formatının değil HQKA0001 K
kontrolünün ölçümüdür; tek başına model ailesini terfi ettirmez.

## Yeniden denetleme

WSL deney dizini `$r/kstripe.ejpp9z`; Mac'te ağırlıksız kanıtlar
`build/kstripe-ejpp9z`. Kaynak modelin iki safetensors dosyası WSL'de
yeniden SHA-256 ile doğrulandı; toplam 14.483.498.040 B, yeni indirme yok.

```sh
PYTHONPATH=src:scripts python scripts/audit_k_stripe.py build/kstripe-ejpp9z \
  build/kshaexpand-YLA3z1 build/ktransfer-RIqH5J build/kanchor-Zb7skB/packs/manifest.json
```

Mac ve WSL denetim çıktılarının SHA-256'sı aynı:
`48c6f2db93a9a8ea477a162ccdc705c38f0145aefc90a3eeab29bd253111049a`.
WSL 808/808 test. Mac 786 geçti, 22 açık platform atlaması; native CTest
13 geçti, 20 platform atlaması. İlk Linux testinde yalnız sentetik testin
kapanışındaki geçersiz `StageReader.close()` çağrısı düzeltildi; hiçbir
zamanlı süreç tekrarlanmadı. [Aile geçiş ölçütleri](CROSS_FAMILY_DECISION.md)
değişmedi.
