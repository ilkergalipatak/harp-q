# Mistral-7B: RAM'deki FFN bloğuna bir kez gidip dönmek

**Karar: daha az aktarım ve aynı token seçimleri, fakat hız eşiği geçilmedi.**
Önceki [talebe bağlı GPU yerleşimi](MISTRAL_K_STAGE_BUDGET.md) ile 80
FFN projeksiyonu RAM'de hesaplanıyordu. 26 blokta gate, up ve down'ın
üçü de RAM'de; bir başka blokta yalnız iki tanesi. Birleşik yol ancak
o tokenın gate isteği geldiğinde, üç doğrulanmış tam ağırlık zaten RAM'deyse
çalışır. Normalleştirilmiş GPU aktivasyonu CPU'ya bir kere kopyalanır;
gate/up, geçici SiLU/çarpım ve down RAM'de kalır; son vektör GPU'ya döner.
Ana gizli durum ve aktif KV GPU'da. Eksik önek ve kısmi yerleşim için
eski yürütme yolu korunur. İki düzeltmeli Q8 çarpımı atlanmaz.

Üç kol:

- **Kontrol:** seçilmiş `--stage-budget keep`; her RAM çarpımı için iki yönlü aktarım.
- **Birleşik, split:** yukarıdaki FFN yolu, aynı kademeli RAM paketleri.
- **Birleşik, native satır (birincil):** aynı FFN yolu; tam olarak RAM'e
  alınmış FFN ağırlıkları ilk okuma sırasında aynı büyüklükteki b6000
  satırlarına dönüştürülür. Model yeniden kuantize edilmez.

WSL2 Ubuntu/ext4, Threadripper PRO 9955WX, fiziksel RTX 4090 GPU 0,
Windows 610.88, Torch 2.7.1+cu126, TF32 kapalı, GGML b6000, sekiz
native CPU işçisi. İstemci grubu 4 GiB host RAM, sıfır swap; guest
dosya sayfaları başta soğuk. Her kol aynı iki geliştirme metni (satır
1 kendi geçmişi, 3 ortak geçmiş), iki ters sıra tekrarı: 12 taze süreç.
Batch 1, 16 girdi, 8 seçim; ek ısınma yok. Kol başına 4 TTFT ve 28 sıcak
tüketici aralığı. Model: tam Mistral-7B-v0.1 **HQKA0001 sistemi**;
geliştirme amaçlı GGML K-kodu kontrolü, özgün HARP kuantizeri değil.

| Kol | Sıcak ort. / p50 / p95 (ms) | İlk token (s) | FFN gidiş dönüşü/token | Aktivasyon D2H / H2D (B/token) |
|---|---:|---:|---:|---:|
| Kontrol | 130,80 / 122,10 / 186,78 | 9,77 | 80 | 2.375.680 / 3.522.560 |
| Birleşik, split | 118,92 / 117,32 / 131,08 | 9,75 | 28 | 458.752 / 540.672 |
| Birleşik, native satır | 118,57 / 114,45 / 134,81 | 9,42 | 28 | 458.752 / 540.672 |

Ön koşul: karşılık gelen sekiz skor satırında tüm sözcükler için
`abs(delta) <= .002 + .002 * abs(reference)`, aynı seçimler; ilk
satır bit bit eşit. Her iki aday bunu geçti. En büyük mutlak logit farkı
0,0014691'den küçük. İki aday kendi aralarında her dosyada bit bit aynı,
ancak kontrole bit bit eşit değiller: geçici SiLU artık CPU'da. Ayrılan
CPU/GPU ağırlık payload'ı, kalıcı KV ve paket muhasebesi değişmedi.
12 normal bitiş, OOM yok; sıcak guest süreç okuması sıfır. Başlık ve
ağırlık DMA'sı yukarıdaki **aktivasyon** baytlarına dahil değil.

Hız ölçütü: dört çiftte de daha hızlı, ortalama en az %10 kazanım,
p95 ve TTFT oranı en çok 1,05. Split kol dört çifti kazandı ama
ortalama %9,09. Native satırlar ortalamada %9,35 kazandı, yalnız
3/4 çift kazandı (tek tek +%22,13 / +%8,74 / +%8,67 / −%4,79).
Satır dönüşümünün split'e göre ek kazancı ortalamada yalnız %0,29.
Bu nedenle yeni llama.cpp karşılaştırmasına terfi yok; varsayılan aynı.
Senkron native dot çağrı süreleri kontrol/split/satırlar için 64,68 /
64,56 / 62,27 ms/token. Aktarımı azaltmak, bu hesabı ortadan kaldırmadı.

## Tekrar denetleme

WSL: `$r/kisland.WCy6C6`, kaynak `src/`; Mac: `build/kisland-WCy6C6`.
Çalıştırıcı: `launch_k_host.py --expand-lib … --expand-sha … --island-study <mühürlü rows.so>`.
Sayıları ham GPU kayıtlarından, CPU hızını GPU'ya mal etmeden tekrar hesaplamak için:

```sh
PYTHONPATH=src:scripts python scripts/audit_k_island.py build/kisland-WCy6C6 \
  build/kringreuse-Nkmfqr build/ktransfer-RIqH5J build/kanchor-Zb7skB/packs/manifest.json
```

WSL ve Mac SHA-256: `3c0b08ee7adca3622cd5055d8a5b203837732f8f3b6bdfd7081c18fd91fdde88`.
Bu aşamada WSL 788/788 Python testi; Mac 768 geçti, 20 açık platform
atlaması; CPU CTest 13 geçti, 20 platform atlaması. İki geliştirme
metni bağımsız dil kalitesi testi değildir; eşit toplam GPU istemci
belleği doğrulanmadı. [Aile geçiş koşulları](CROSS_FAMILY_DECISION.md) aynı.

## Aynı RAM yükünde salt tarama ve gerçek native çarpım

GPU zamanlamasından sonra aynı WSL hostunda ayrı 4 GiB cgroup, sıfır
swap, CUDA görünmez. Kontrolün ilk sıcak adımındaki 80 gerçek RAM
matrisinin tamamı bağımlılık, CRC ve SHA denetimleriyle sırayla okundu
(2.824.781.824 hizalı dosya baytı); her matriste aynı doğrulanmış native
satırlar kullanıldı (2.824.077.312 B payload). Matris başına sabit,
sentetik FP32 girdi (PCG64 530117); bu bir token üretimi değildir.
Salt okuma, her 64 bitlik sözcüğü okur ve XOR indirger. Referans sağlama
değeri NumPy ile; her dot çıktısının SHA'sı dondurulmuş 8 işçili GGML
kitaplığıyla karşılaştırıldı. Yeni derlenen 8-işçi ikilisi eski ikiliyle
bit bit aynı. 16-işçi ikilisinde yalnız OpenMP ekip sayısı değişti.
Çekirdek sabitleme yok; guest 16 fiziksel / 32 mantıksal CPU görüyor.

Her yol bir tam tur ısındı; dört yolun sırası döndürüldü ve ters çevrildi.
Yol başına sekiz ölçülen tam tur; çıktı SHA doğrulama zamanı hariç.

| 80 matrislik tur | Ortalama / p50 / p95 (ms) | Yararlı payload / ortalama süre (GB/s) |
|---|---:|---:|
| Oku + XOR, 8 işçi | 57,69 / 57,54 / 58,49 | 48,96 |
| İki düzeltmeli dot, 8 işçi | 68,23 / 66,24 / 78,26 | 41,39 |
| Oku + XOR, 16 işçi | 52,97 / 52,93 / 54,37 | 53,31 |
| İki düzeltmeli dot, 16 işçi | 61,18 / 60,81 / 62,41 | 46,16 |

16 işçi dot süresini %10,33 düşürdü; sekiz eşleşmenin altısı daha hızlı.
Tam modele terfi ölçütü en az %20 ve sekizde sekizdi: **geçmedi**.
Guest sıcak okuma sıfır; host tepe 3.138.072.576 B, OOM yok. Tarama
süresi dot süresine yakın: çalışma kümesi ciddi bir maliyet. Bu farklı
iki çekirdeğin farkını saf aritmetik süresi, belleğin fiziksel bant
genişliği veya hızlanmanın teorik alt sınırı olarak yorumlamıyoruz.

Kaynak: `scripts/probe_k_ram.py`; kayıt `probe/result.json`, SHA-256
`7ceda432312f05c7008d66c62957496d7b3b2b6cd822088374d228ea130ae366`.
Derleme: [host komutu](MISTRAL_K_HOST.md), ek tanım
`-DHARPQ_HOST_WORKERS=8` veya `=16`; tarama için
`g++ -std=c++17 -O3 -march=native -fopenmp -shared -fPIC native/benchmarks/k_ram_scan.cpp -o scan.so`.
Komut (önceki WSL değişkenleriyle; `OMP_DYNAMIC=FALSE`, BLAS 1, OMP 2):

```sh
systemd-run --user --scope -p MemoryMax=4G -p MemorySwapMax=0 -- \
  "$py" scripts/probe_k_ram.py "$p2" "$x/wire-weights/packet" "$lib" \
  "$HARPQ_K_ROWS_LIB" "$p2/probe/dot8.so" "$p2/probe/dot16.so" "$p2/probe/scan.so"
```
