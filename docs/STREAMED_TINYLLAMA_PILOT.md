# TinyLlama: RTX 4090 üzerinde dört tokenlık tam model pilotu

**24 Kasım 2026 — sonuç: 9/9 koşulda 4/4 greedy token aynı.** HARP-Q yolunda
22 katmanın tamamı çalıştı. Her forward'da 154 projeksiyon tek bir native oturumu
paylaştı; projeksiyonlar GPU'da yoğun ağırlık matrisi olarak açılmadı. Karşılaştırma
aynı paketlerin belirtilen hassasiyette FP32'ye açıldığı **ayrı** bir yoğun süreçle
yapıldı. Bu sonuç sayısal uygulama doğruluğudur; özgün checkpoint'in kalitesini
koruduğumuzu, modelin VRAM'e sığmadığını veya başka motordan hızlı olduğumuzu göstermez.

## Üretim ve karşılaştırma

Her süreç kendi argmax tokenını bir sonraki adıma verdi. Token enjekte edilmedi.
Prompt da tek tek işlendi; her adımda 22 katmanın K/V tensörleri CUDA FP32,
şekilleri `[1,4,geçmiş,64]`. Karışık koşulda geçmiş KV yeniden hesaplanmadı.
Sıfır-cache: ağırlık saklama bütçeleri G/R=0/0; sınırlı: G/R=8/32 MiB.
Tabloda yalnız **eklenen** metin var; `\n` gerçek satır sonunu gösterir.

| Girdi | Ağırlık hassasiyeti | Bütçe | Üretilen ID'ler | Metin |
|---|---|---|---|---|
| Hello world | 4-bit | ikisi de | 29991, 13, 13, 2277 | `!\n\n##` |
| Hello world | 8-bit | ikisi de | 29991, 13, 13, 29909 | `!\n\nA` |
| The sky is | 4-bit | ikisi de | 278, 4046, 29889, 13 | ` the limit.\n` |
| The sky is | 8-bit | ikisi de | 278, 4046, 29889, 13 | ` the limit.\n` |
| Hello world | prefill 4-bit → decode 8-bit | sınırlı | 29991, 13, 13, 29909 | `!\n\nA` |

Toplam **58 forward, 8.932 native projeksiyon, 1.856.000 logit**. Her 32.000
elemanlı vektör sonlu ve önceden sabitlenen `atol=rtol=0.002` içinde. En
büyük mutlak fark **0,0000089407**, karışık koşulda. Her iki yol ve bütün adımlar
üzerindeki en küçük birinci–ikinci logit farkı **0,00577354**. Nominal koşulda
prefix düşmesi yok. Yerel tokenizer prompt ID'lerini ve gösterilen devamları doğruladı.

## Ağırlık trafiği, bellek ve gecikme

* Çevrimdışı hazırlama: B1 katalog hash'i, 154 kaynak matris ve kaynak checkpoint
  dosyaları yeniden doğrulandı. Yeniden kuantizasyon yok. Yeni v2 dosyasında 12.320
  paket; indeks 5.956.893 B, manifest 35.851 B. Her mantıksal paket yeniden
  okunarak kaynak SHA ile eşleştirildi. Açılışta pack + indeks SHA taraması
  **1.081.533.725 B**; bu tarama token başı I/O'ya ve aşağıdaki TTFT'ye dahil değil.
* Sürekli yerleşik model ağırlıkları: embedding, normlar ve lm_head dahil 47 FP32
  tensör, **500,35 MiB**. Modele tek bir 256 KiB kayıtlı RAM ve ayrı 256 KiB
  GPU aktarım alanı ayrıldı. İsteğe bağlı cache bunlardan ayrı. KV token başına
  45.056 B büyüdü. Native projeksiyonun raporlanan en büyük hesap alanı 45.572 B.
* Dokuz profilsiz trafik koşusunda PyTorch peak allocated 533,08–533,19 MiB,
  peak reserved 534 MiB; süreç peak RSS 1.222.916–1.224.540 KiB. Bunlar farklı
  sayaçlardır; birbirine eklenmez. Tüm CUDA sürecinin kesin VRAM tepesi,
  allocator dışı bellek ve yalnız aktivasyonlara ait tepe ayrıca ölçülmedi.
* Her decode adımında 4-bit için 6.160 istek, **512,875 MiB** hizalı doğrudan
  okuma ve **490,992 MiB** mantıksal H2D; 8-bit için 12.320 istek, **1.025,75
  MiB** doğrudan okuma ve **981,985 MiB** H2D. Bunlar uygulamanın O_DIRECT
  extent baytlarıdır, SSD denetleyicisindeki NAND trafiği değil. **İki
  bütçede de GPU ve RAM cache isabeti sıfırdı.** Sıralı dense kullanımda bu
  saklama bütçesi veri taşımayı azaltmadı.
* Tam üretim aralığını izleyen bağımsız Nsight Systems kontrolü **ilk girdi,
  4-bit, sıfır-cache** için yapıldı. GPU'ya 3.089.057.664 B: ağırlık sayacıyla
  aynı. Host'a 37.884 adet 4 B doğrulama durumu ve dört 8 B token döndü.
  Başka D2H yok. Pozitif kontrolde ilk K tensörünün kasıtlı 1.024 B kopyası
  tam bir ek D2H olarak yakalandı. Girdi ID'leri ölçümden önce GPU'ya kondu.
  Diğer sekiz koşulda native sayaçlar var; bağımsız CUDA izi genellenmedi.

Zamanlar saniye, ayrı profilsiz taze süreçte, batch=1, warm-up=0 ve koşul başına
tek üretim. TTFT hazır modelde ilk prefill adımından ilk ID'nin okunmasına kadar;
sonraki üç sayı ardışık token aralıklarıdır. Kurulum, açılış SHA taraması ve logits
doğruluk kopyaları hariçtir.

| Prompt | Bit | G/R MiB | TTFT | ITL 1 / 2 / 3 |
|---|---|---|---:|---|
| Hello world | 4 | 0/0 | 3,654 | 1,178 / 1,176 / 1,176 |
| Hello world | 4 | 8/32 | 3,771 | 1,207 / 1,233 / 1,238 |
| Hello world | 8 | 0/0 | 7,099 | 2,320 / 2,322 / 2,325 |
| Hello world | 8 | 8/32 | 7,208 | 2,318 / 2,299 / 2,308 |
| The sky is | 4 | 0/0 | 5,178 | 1,176 / 1,173 / 1,175 |
| The sky is | 4 | 8/32 | 4,984 | 1,234 / 1,232 / 1,228 |
| The sky is | 8 | 0/0 | 9,408 | 2,323 / 2,321 / 2,316 |
| The sky is | 8 | 8/32 | 9,545 | 2,338 / 2,410 / 2,417 |
| Hello world | 4→8 | 8/32 | 3,741 | 2,353 / 2,399 / 2,400 |

## Kanıt ve tekrar

Ubuntu 24.04.4, RTX 4090, sürücü 580.178.04, sm_89, nvcc 12.0.140, G++ 12,
torch 2.7.1+cu126, transformers 4.51.3, safetensors 0.5.3, Samsung SSD
980 PRO 2TB/ext4. Eager attention, FP32 aktivasyon/ortak ağırlık, TF32 kapalı,
deterministik işlem; kaynak ve veri yerel, indirme yok.

Kaynak `d3ccdde6a6933445d5f53c8f4e4c61b86b66478a`: yeni temiz klondaki
pilot kodu deney kopyasıyla bayt bayt karşılaştırıldı. Yeniden denetimde sayısal
özet byte-identical çıktı. Ubuntu kanıt kökü `/home/ilkergalipatak/harpq-st.gKCN4t`:
`prepared/`, `oracle/`, `stream/`, `audit/`, `timing/`, `clean.sqlite`,
`control.sqlite`; büyük dosyalar yalnız Ubuntu'da, Git dışında.

| Kanıt | SHA-256 |
|---|---|
| Hazırlık makbuzu | `fd459ae0521f91a8a41ae5ef6cf206d79faa0c01701a295f47c4ccda2fb9a47e` |
| Birleşik manifest | `284f50f8bd66797540fc6436d4baf650f16c83463ffaea9fc760e53cb0e80da6` |
| CUDA köprüsü | `9512c43cc187febd7aa2dcb13cf3e6eb82f111eafdce68287d7f862647774a9b` |
| Sayısal özet | `5b45f5bcf66565dad1f7f7abaa27da901eb6297b1c4b0c3a45fc2bd9f46a6572` |

Kanıt kökünün `tested/` dizininden doğruluk ve transferleri yeniden denetlemek
için (çıktı dizini yeni olmalı):

```sh
pilot_py=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
PYTHONPATH=src "$pilot_py" scripts/check_streamed_tinyllama.py --mode audit --oracle ../oracle --stream ../stream --output ../audit-repeat
PYTHONPATH=src "$pilot_py" scripts/audit_streamed_transfers.py ..
```

Baştan çalıştırmak için [onaylı deney sözleşmesindeki](SPEC_STREAMED_TINYLLAMA.md)
hazırlama ve üretim komutlarını **yeni** bir çalışma dizininde kullan. Native:
`HARPQ_ENABLE_CUDA=ON`, `HARPQ_ENABLE_IO_URING=ON`, `CMAKE_CUDA_ARCHITECTURES=89`,
CXX ve CUDA host compiler `/usr/bin/g++-12`; Release; `harpq_torch_projection` hedefi.
Zamanlama komutu stream komutuyla aynı, fakat `--mode traffic --output ../timing`.
Nsight için aynı komuta `--case 0 --profile` ekle, çıktıyı ayrı tut ve
`nsys profile --trace=cuda --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi
--capture-range-end=stop` ile başlat. Pozitif kontrol için ayrıca `--positive-control`.
Ubuntu'nun 2022.4.2 Nsight paketinde otomatik importer bulunamadı; kurulu
`/usr/lib/nsight-systems/host-linux-x64/QdstrmImporter` ile QDSTRM → nsys-rep
dönüştürüldü ve `nsys export --type sqlite` kullanıldı. Yeni bağımlılık gerekmedi.

25 Kasım 2026'da Ubuntu'daki saklı oracle/stream logits'leri ve iki transfer izi
yeniden denetlendi. Dokuz koşulun sayısal özet SHA-256'sı yukarıdaki değerle
aynıydı; pozitif kontroldeki tek ek 1.024 B D2H kopyası yeniden bulundu.
Bu, mevcut kanıtın tekrar denetimidir; ikinci bağımsız zamanlama örneği değildir.

Regresyon: Linux ve Mac'te 241/241 Python testi, smoke ve iki golden geçti.
Ubuntu'da CUDA ve io_uring açık native paket 25/25 geçti, atlama yok. Mac'te
CPU-only native pakette 9 geçti; Linux/CUDA gerektiren 16 test açıkça atlandı.

**Sonraki deney:** aynı ağırlık bütçesinde hangi base/residual paketlerini tokenlar
arasında tutmanın doğrudan okuma baytlarını düşürdüğünü, aynı kalite koşuluyla
sınamak. Bu pilot otomatik bir prefix politikası, MoE veya yayıma hazır hız/kalite
kıyaslaması değildir.
