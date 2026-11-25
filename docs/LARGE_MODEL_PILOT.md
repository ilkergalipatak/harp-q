# Büyük model pilotu: deney sırası ve indirme bütçesi

2026-11-25 — **Mistral-7B pilotu uygulandı; Mixtral hâlâ öneridir.** [Uygulama, ölçüm ve tekrar](MISTRAL_STREAMING_PILOT.md).

Mixtral için ağırlıksız Ubuntu ön kontrolü: [sabit index](https://huggingface.co/mistralai/Mixtral-8x7B-v0.1/blob/fc7ac94680e38d7348cfa806e51218e6273104b0/model.safetensors.index.json)
ve [config](https://huggingface.co/mistralai/Mixtral-8x7B-v0.1/blob/fc7ac94680e38d7348cfa806e51218e6273104b0/config.json)
yerel Transformers 4.51.3 ile tamamen `meta` model üzerinde doğrulandı.
995 adın tamamı eşleşti, 46.702.792.704 parametre. İlk bloğun 31 tensörünün
tamamı (8×3 uzman projeksiyonu, router, 4 attention, 2 norm) **tek dosyada**:
`model-00001-of-00019.safetensors`, 4.892.809.584 B, LFS SHA-256
`b43400ce8695edf089a8c276245f670ef0f39e798688e7cf9256636c8f5da053`.
On dokuz safetensors dosyası toplam 93.405.713.504 B (başlıklar dahil).
Blok 0'ın iki baytlık kaynak payload'ı 2.902.540.288 B; bir uzman 352.321.536 B.
İlk blok testi bütün 19 dosyayı gerektirmiyor. Bu kayıt indirilebilirlik,
canlı router kararı veya uzman çıktısı kanıtı değildir; preflight ağırlık indirmez.
Tarif: kaydedilen resmi JSON'larla `scripts/preflight_mixtral.py METADATA --output RAPOR`
(`METADATA/config.json`, `index.json`, `inventory.json`; sonuncusu HF revision API
`?blobs=true`). Ubuntu çıktısı: `/home/ilkergalipatak/harpq-signal.UUfSZJ/mixtral-metadata/preflight.json`.
24 Kasım tarihli ön kontrol ve kapsam aşağıda tarihsel kayıt olarak korunmuştur. Ubuntu 24.04.4 / RTX 4090;
çalışma bölümünde kontrolde yaklaşık 1,2 TiB boş yer vardı. Aşağıdaki disk
sınırları ölçüm değil, kaynak, paket, geçici çıktı ve yerel indirme önbelleği
birlikte düşünülerek seçilmiş deney başına üst sınırlardır.

| Deney | Sabit Hugging Face revizyonu | Kaynak ağırlıklar (ondalık GB) | Geçici dosyalar dahil yerel üst sınır |
|---|---|---:|---:|
| TinyLlama-1.1B, mevcut pilot | Mevcut B1 kaynağı / SHA envanteri | Yeni indirme yok | Mevcut dosyaları değiştirme |
| [Mistral-7B-v0.1, dense](https://huggingface.co/mistralai/Mistral-7B-v0.1/tree/27d67f1b5f57dc0953326b2601d68371d40ea8da) | `27d67f1b5f57dc0953326b2601d68371d40ea8da` | 2 safetensors parçası; ≈14,48 GB | 50 GiB |
| [Mixtral-8x7B-v0.1, MoE](https://huggingface.co/mistralai/Mixtral-8x7B-v0.1/tree/fc7ac94680e38d7348cfa806e51218e6273104b0) | `fc7ac94680e38d7348cfa806e51218e6273104b0` | 19 safetensors parçası; ≈93,41 GB | 250 GiB |

Her iki Mistral model kartında lisans **Apache-2.0**. [Dense indeksinin](https://huggingface.co/mistralai/Mistral-7B-v0.1/blob/27d67f1b5f57dc0953326b2601d68371d40ea8da/model.safetensors.index.json)
tensor payload toplamı 14.483.464.192 bayt; [MoE indeksinin](https://huggingface.co/mistralai/Mixtral-8x7B-v0.1/blob/fc7ac94680e38d7348cfa806e51218e6273104b0/model.safetensors.index.json)
93.405.585.408 bayt. Dosya başlıkları, tokenizer ve metadata buna eklenir;
bu rakamlar protokol/retry dahil ağ trafiği veya gerekli VRAM değildir.

**İndirme kuralı.** Her model ayrı onaya tabidir. Önce revizyon, indeks,
tam shard adları ve boyutlarını uzaktan metadata ile doğrula; yalnız indekste
geçen safetensors dosyaları, config/tokenizer/generation metadata'sı ve lisans
metadatasını al. Mantıksal indirme tavanı dense için 15 GB, MoE için 95 GB.
Sınır aşılırsa dur. `.bin`, `.pt`, kopya format, üçüncü taraf kodu ve tüm
repo clone yok. Ubuntu'da repo dışında özel deney dizini, tek fiziksel kaynak
kopyası; mevcut B1 dosyaları değişmez. Var olan dosyayı boyut/SHA-256 ile
doğrulamadan atlama. Ağırlık, kimlik bilgisi ve tensor dökümleri Git'e girmez.
Herkese açık dosyada önce anonim erişim; kimlik gerekirse kullanıcı Linux
host'ta kendisi yapılandırır. Yer açmak için kullanıcı dosyaları silinmez.

**Deney kapıları:**

1. TinyLlama: dört cache bütçesinde native eşdeğerlik, bağımsız kopya/bellek
   ölçümü, donmuş gerçek q/down matrisleri, ardından modeli bütünüyle GPU'ya
   kurmadan katman katman çalışan model adaptörü. İlk gerçek forward, greedy
   kısa decode, referans logits ve aynı paketlerde statik prefix karşılaştırması.
2. Mistral: önce bir katman ve sabit giriş, sonra kısa model çalışması.
   Checkpoint'i hazırlarken shard/tensor bazında oku; inferansta ağırlıkları
   sadece v2 paket yolundan getir. Bir referans sürecinin tam ağırlıkları
   kullanması ayrı, ölçülen HARP-Q sürecinin kullanması başarısızlıktır.
   Başlangıç SHA taramasını decode kaynaklı SSD baytlarından ayır.
3. Mixtral: ancak dense uçtan uca doğrulanırsa ve ayrıca onaylanırsa.
   Önce router/top-k ve bir MoE blok çıktısının referansla eşleşmesi.
   Seçilmemiş uzmanların ağırlık paketi talebini token başına denetle; model
   ağırlıklarının diskte bulunması, tüm uzmanların VRAM'e girmesi demek değildir.
4. Aynı prompt/tokenlar, sabit seed, batch=1. İki sabit bellek bütçesinde
   kalitenin yanında ilk-token gecikmesi, sonraki-token p50/p95, tepe GPU/RAM,
   fiziksel SSD ve ağırlık H2D bayt/token. Başlatma / prefill / decode ayrı;
   KV GPU'da. Kısa smoke çalışma makale veya Pareto üstünlüğü kanıtı değildir.

## Mistral-7B için Ubuntu ön kontrolü — 24 Kasım 2026

[TinyLlama dört-token kapısı](STREAMED_TINYLLAMA_PILOT.md) geçti. Aşağıdakiler
Mistral ağırlıkları indirilmeden doğrulandı; bu ön kontrol sırasında Mistral için henüz sayısal sonuç yoktu.

* [Sabit revizyonun dosya metadatası](https://huggingface.co/api/models/mistralai/Mistral-7B-v0.1/revision/27d67f1b5f57dc0953326b2601d68371d40ea8da?blobs=true)
  ve Ubuntu'dan anonim HEAD yanıtları revizyon, boyut ve LFS SHA-256 üzerinde eşleşti.
  Birinci safetensors: **9.942.981.696 B**, SHA-256 `9742cb4764964155b7a5f35eefad651f590006091ddeb536863d6c5865cca1b9`;
  ikinci: **4.540.516.344 B**, SHA-256 `9bcf56354ec0c68b5f8e97b4f3b02d16af899a65b0868d6dba5a51c1b30f01cb`.
  İki shard ve sekiz yan dosya (README, config, generation config, indeks,
  special tokens map, tokenizer JSON/model/config): **14.485.815.439 B**.
  Bunlar uzak kimliklerdir; indirilen dosyaları daha sonra yerel olarak hash'lemek gerekir.
* [Config](https://huggingface.co/mistralai/Mistral-7B-v0.1/blob/27d67f1b5f57dc0953326b2601d68371d40ea8da/config.json)
  ve yukarıdaki yoğun indeks kullanılarak Ubuntu'da yalnız `meta` tensörleriyle
  gerçek `MistralForCausalLM` iskeleti kuruldu. İndeksteki **291** adın tamamı
  eşleşti: 32 katmanda **224** projeksiyon, **67** ortak parametre.
  Katman 0'ın bütün parametreleri **birinci** shard'da: ikinciyi almadan önce
  sabit GPU girdisinde tek katmanın paketli ve yoğun çıktısı karşılaştırılabilir.
* TinyLlama paketlerindeki group=128 ile, çalışan v2 chunk planlayıcısında
  128×128 tile ve 256 KiB fiziksel paket sınırı uygulandı: **47.104 kayıt**
  (sınır 100.000); dört stage toplam **7.591.690.240 B** hizalı pack.
  Boş packet kullanıcı metadatası ve en uzun CRC32C metin alanıyla indeks üst
  sınırı **22.966.028 B** (biçim sınırı 64 MiB). Gerçek metadata eklenirse
  yazım sırasında yeniden kontrol edilir. Bu bir geometri hesabı, üretilmiş pack değildir.
* Tam yoğun FP32 ağırlıklar tek prefix için **28.966.928.384 B (26,98 GiB)**;
  RTX 4090 raporu 24.564 MiB. TinyLlama oracle'ı gibi iki yoğun prefix'i birden
  GPU'da tutmak bir yana, tek prefix bile sığmaz. Öneri: ayrı oracle sürecinde
  her seferinde bir katmanın yoğun FP32 ağırlıklarını kur, GPU'da hesapla ve
  serbest bırak. HARP-Q sürecinde yoğun projeksiyona geri dönüş yok. Ortak
  FP32 parametreler **1.049.640.960 B**; kısa, batch=1 bağlamda aktif KV token
  başına **262.144 B**. Bunlar tüm süreç tepe bellek ölçümü değildir.
* Ubuntu'da deney bölümünde **1.294.833.762.304 B** boştu. Kaynak + matris
  başına pack + birleşik pack + ortak tensörlerin payload toplamı yaklaşık
  **28,61 GiB**; indeksler ve çalışma alanı hariç. **50 GiB** deney tavanı
  değişmedi. Kalıcı yoğun FP32 kopya planlanmıyor.

**24 Kasım'da önerilen kapsam:** yalnız Mistral-7B-v0.1, anonim erişim, en çok 15 GB
mantıksal indirme / 50 GiB yerel kullanım. Önce ilk shard ve katman 0
karşılaştırması; sayısal kapı geçmezse ikinci shard'a geçme. Geçerse ikinci shard
ve tam modelde dört bağımsız greedy token. Mixtral için ayrı karar gerekir.

### Yoğun referansın GPU sınırı: mevcut TinyLlama ile doğrulama

Tek GPU tamponlu doğruluk yolu, kaynak `3f80ca1`, Ubuntu/RTX 4090'da **yalnız
TinyLlama** üzerinde sınandı. `--one-matrix-reference` sadece ayrı referans
sürecinde kullanılabilir. CPU, doğrulanmış sıkıştırılmış aşamaları tutar; her
çağrıda yalnız istenen matrisin prefix'ini NumPy ile FP32'ye açar. Aynı CUDA
stream'indeki en büyük projeksiyon boyutunda tek tampon, dense linear için
yeniden kullanılır. Bu, ölçülen HARP-Q/SSD yürütme yolunda dense fallback değildir.

* Aynı [sabit pilot](STREAMED_TINYLLAMA_PILOT.md), case 8: “Hello world”,
  prefill 4-bit → decode 8-bit, GPU KV korunur. 6 forward × 154 projeksiyon;
  dört greedy ID `[29991, 13, 13, 29909]`. 192.000 FP32 logit'in tamamının
  dosya SHA-256'sı eski yoğun referansla aynı:
  `108ca17df932b2504378ae12501096b6c8a4a84f9e8569609c98e424e3d0ace3`.
  Donmuş native streaming logits'ine göre maksimum mutlak hata 8,94e-6.
* Tepe **PyTorch allocated**: önceki iki prefix'i GPU'da tutan referansta
  8.310.052.352 B, yeni referansta 605.115.904 B (577,08 MiB). GPU ağırlık
  tamponu 46.137.344 B (44 MiB); CPU'da sıkıştırılmış diziler 1.029.439.488 B
  (981,75 MiB); yeni süreç peak RSS 2.344.156 KiB. Bunlar farklı sayaçlardır.
  Yeniden açma maliyeti vardır: bu altı adım 90,72 s, hazırlık ayrıca 75,30 s.
  Referansın süreleri HARP-Q hız ölçümü değildir.
* Gerçek CUDA'da iki şekil × dört prefix birebir eşleşti ve yabancı stream
  reddedildi. Mac ve Linux 244/244 CPU testi, smoke ve iki golden geçti.
  Mistral'ın 224 projeksiyonu veya kalite sonuçları bu doğrulamaya **dahil değil**.

Ubuntu kanıt kökü: `/home/ilkergalipatak/harpq-oracle.yuv6Qj`. Kaynak
dizininden tekrar için yeni bir çıktı dizini kullan:

```sh
pilot_py=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
baseline=/home/ilkergalipatak/harpq-st.gKCN4t
PYTHONPATH=src "$pilot_py" scripts/check_streamed_tinyllama.py --mode reference --one-matrix-reference --case 8 --prepared "$baseline/prepared" --output ../mixed-repeat
PYTHONPATH=src "$pilot_py" scripts/audit_one_matrix_cuda.py "$baseline" ../mixed-repeat
```
