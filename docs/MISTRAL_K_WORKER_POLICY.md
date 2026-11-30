# Mistral-7B: CPU işçilerini bekletme maliyeti

**GOMP_SPINCOUNT=0 seçilmedi.** Aynı 4 GiB host RAM, sıfır swap ve fiziksel
GPU 0 ile HARP istemcisinin CPU zamanını azalttı, fakat dört eşlenmiş isteğin
dördünde de kullanıcı daha uzun bekledi. Rakibi aynı ayarla yavaşlatmak bir
HARP hız kazanımı değildir.

Model, batch, thread ayarları, GPU/host ve WSL2/ext4 kurulumu
[FFN deneyindeki](MISTRAL_K_FFN.md) gibi. HARP kontrolü gruplanmamış
RAM dot ve tek projeksiyonluk CUDA prefill; dış kontrol aynı b6000
llama.cpp Q4_K_M, 14/33 GPU offload. Her iki istemci: varsayılan veya
yalnız `GOMP_SPINCOUNT=0`; `OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=1`,
HARP native dot sekiz işçi. Çalışan çocuk sürecin ilgili çevre
değişkenleri doğrulandı. İki dondurulmuş 16-token istek, ikişer sıra tekrarı,
toplam 16 soğuk istemci; ek ısınma yok. İlk tokendan sonraki yedi tüketici
aralığında süreç ve tüm thread'lerinin toplam kullanıcı+sistem CPU süresi
guest /proc üzerinden 100 Hz çözünürlükle ölçüldü; GPU zamanı değildir.

| İstemci / bekleme | Sıcak ort. / p50 / p95 (ms) | İlk token (s) | CPU ms/token |
|---|---:|---:|---:|
| HARP, varsayılan | 147,69 / 128,70 / 224,35 | 9,884 | 1.022,14 |
| HARP, sıfır spin | 175,20 / 156,84 / 268,98 | 9,951 | 555,00 |
| Q4_K_M, varsayılan | 57,20 / 54,64 / 65,93 | 4,703 | 451,79 |
| Q4_K_M, sıfır spin | 140,85 / 139,92 / 146,65 | 4,968 | 502,50 |

HARP'ta CPU zamanı %45,7 düştü, ortalama gecikme %18,6 arttı. Tüm
geçmişler beklendiği gibi ve HARP tam sözlük skorları başvuruya bit bit
eşit; OOM yok. Sıcak guest süreç okuması HARP 0, Q4_K_M ort. 58.807 B/token;
fiziksel SSD ölçümü değildir.

Bellek muhasebesi neden dikkat gerektiriyor: Q4_K_M günlüğünde GPU
model tamponu 1.762,19 MiB, GPU hesap tamponu 120,16 MiB, KV 14 MiB GPU
ve 18 MiB CPU (bağlam kapasitesi 256). HARP'ta GPU projeksiyon payload'ı
1.291,50 MiB, ek embedding ve çıkış ağırlıkları toplam 181.248.000 B;
aktif KV GPU'da. Bunlar toplam istemci VRAM'i değildir, iki yerleşimin
eşit VRAM kullandığını göstermiyor. Güç veya enerji ölçülmedi.

WSL kanıtı `$r/kwait.NW3u7r`, Mac `build/kwait-NW3u7r`. [Soğuk
deneydeki](MISTRAL_K_COLD.md) primary/seal/expand ile:

```sh
PYTHONPATH=src:scripts python scripts/audit_k_wire.py build/kwait-NW3u7r \
  build/krequests-qsSTeu build/kanchor-Zb7skB/packs/manifest.json "$primary" "$seal" \
  --head-fixture build/ktransfer-RIqH5J --expand-sha "$expand" --spin-parent build/kexpand-8uVLIW
```

İki makinede denetim SHA-256: `ef5e10ad162800dd026c56e2ffe74e16562bfad85864a4ab8c1534fc8c392945`.
Bu sürümde 781 WSL testi geçti; Mac'te 763 geçti, 18 platform atlaması.
