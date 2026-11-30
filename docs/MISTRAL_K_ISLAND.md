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
