# Mixtral blok 0: prefill'de yüksek V/O, decode'da W4

**26 Kasım 2026, RTX 4090: iki prefill politikası da ön kayıtlı pilot eşiğini
geçti.** Sürekli yüksek V/O'ya göre W4'e dönüş sekiz decode adımı boyunca
gerçekten paket ve süre tasarrufu sağladı; buna karşılık BF16 uzman kümesiyle
uyum biraz azaldı. [Önceki kısa panelden](MIXTRAL_VO_PREFIX.md) farklı olarak
düz W4'te de decode uyuşmazlıkları vardı. Yeni shard indirilmedi.

| V/O politikası | BF16 küme uyuşmazlığı: prefill / 36 | Decode / 48 | Prefill paketleri MiB | Decode paketleri MiB | Üç turda medyan blok decode (ms) |
|---|---:|---:|---:|---:|---|
| Düz W4 | 8 | 6 | 3.416,25 | 9.810 | 282,98 / 284,50 / 282,53 |
| Sürekli W6 | 4 | 3 | 3.540,3125 | 10.072,5 | 290,60 / 290,73 / 291,51 |
| Prefill W6 → decode W4 | 4 | 4 | 3.540,3125 | 9.810 | 282,50 / 283,27 / 282,93 |
| Sürekli W8 | 3 | 3 | 3.573,125 | 10.335 | 302,32 / 299,40 / 299,57 |
| Prefill W8 → decode W4 | 3 | 5 | 3.573,125 | 9.810 | 286,69 / 283,28 / 283,77 |

[84 konumda token ID'leri, BF16 ve beş JIT yolunun sıralı uzman çiftleri](MIXTRAL_PHASE_VO_POSITIONS.tsv).
İlk iki sayısal sütun sıralama değil **küme** değişimidir. Örneğin W6→W4
decode'unda 41 çift BF16 ile aynı sırada, 3'ü yalnız ters sırada, 4'ü farklı
kümedeydi. Sürekli W6'ya göre bir eski uyuşmazlık düzelirken iki yeni
uyuşmazlık doğdu (net +1); W8→W4'te sırasıyla 0 ve 2 (net +2).

- W6→W4: 48 decode adımında **262,5 MiB (%2,61)** daha az paket ve üç turda
  **%2,79 / %2,56 / %2,94** daha düşük medyan blok süresi.
- W8→W4: **525 MiB (%5,08)** ve **%5,17 / %5,39 / %5,27**. Rota ölçütünü
  tam sınırında geçti. Ek okumayı kesmek W8 kalitesini eksiksiz korumadı.
- Tasarrufun tamamı attention V/O residual paketleriydi. Tek tokenlık decode'da
  iki W4 uzmanın kimliği değişebilse de şekil ve byte maliyetleri eşit. Uzman
  paketleri beş kolda da 48 adımda **8.760 MiB**. Her iki karışık kolun decode
  trafiği **düz W4 ile aynı**; raporlanan hız kazanımı sürekli yüksek kola göredir.
- Prefill'de yüksek kolun hidden/router/top-2 çıktısı karışık kolda bit düzeyinde
  korundu. Yedi dizinin her birinde (ısınma dahil) final V'nin ilk altı konumu
  yüksek kolla, son sekizi düz W4 ile bit-eşit çıktı; K'lar aynıydı. Her
  decode çağrısında önceki KV'nin GPU'da değişmeden kalması ayrıca kontrol edildi.
  Beş JIT kolunun her biri kendi yoğun oracle rotalarıyla **84/84** eşleşti;
  hidden/router/K/V genel azami mutlak hata ≤1,15 × 10⁻⁵. İzli ve üç izsiz
  tekrarın ham çıktı hash'leri ve paket sayaçları her kolda aynı.

**Bu bir kalite eşdeğerliği sonucu değil.** Decode blok çıkışının BF16'ya göre
ortalama bağlam-başı göreli L2 hatası düz W4'te 0,2445; sürekli W6 / prefill
W6'da 0,2004 / 0,2476; sürekli W8 / prefill W8'de 0,1910 / 0,2388.
Rota uyumu tek başına temsil kalitesini özetlemiyor. Tek blok, altı istek,
sekiz teacher-forced decode adımı; uçtan uca üretilen token hızı, PPL veya
llama.cpp karşılaştırması yok. Kaynak kopyasının küçük bir eşitlemesi üçüncü
tur sırasında aynı ana makinede gerçekleşti; sistem tamamen izole bir gecikme
laboratuvarı değildir. İlk iki turda da iki aday gecikme eşiğini geçti.

**Karar:** W6→W4'ü sonraki deney için ana aday tut, varsayılanı değiştirme.
Ayrı, daha uzun devam dizilerinde özellikle blok çıkışı hatasını ölç;
yalnız uzman çiftine bakarak tam modeli indirmek veya dil kalitesi iddia
etmek için henüz gerekçe yok.

## Ön kayıt (ölçüm öncesi)

Ön kayıt. Yeni shard yok. Önceki Mixtral pilotundaki altı WikiText test isteminden
ayrı koordinatlara sahip, daha önce Mistral için mühürlenmiş 64 × 65 ID'lik test
korpusundan satırlar 5,15,25,35,45,55 ve her satırda [16:30]. Satır 0 yalnız
ısınma. Her istek için altı prefill tokenı ve aynı GPU KV üstünde **sekiz**
ardışık tek-token decode: 36 prefill + 48 decode konumu. Doğal metnin kayıtlı
tokenları beslenir; serbest üretim veya tam-model perplexity ölçülmez.

Kararlar görülmeden sabitlenen beş kol: düz W4, sürekli V/O-W6 ve W8, yalnız
prefill'de V/O-W6 ve W8. Q/K ve tüm uzmanlar her zaman W4; gate ortaktır.
Her kolda özgün BF16 6+8 referansı yanında bağımsız **tek nedensel 14 konum**
yoğun oracle (V/O ağırlığı konuma göre seçilir), gerçek JIT ve O_DIRECT dosya
izleri kullanılır. Sıralı top-2 kesin, hidden/router/K/V tüm elemanları
atol=rtol=0,002. Her adımda önceki K/V CUDA üzerinde değişmeden kalmalı.
Ek kontrol: karışık kolda son V'nin ilk altı satırı sürekli yüksek kolun,
son sekiz satırı düz W4 kolunun aynı konumlarıyla bit-eşit; K her kolda aynı.

İzli kanıt ile izsiz süre örnekleri ayrı süreçlerde. İki uzman oturumu, sıfır
isteğe bağlı ağırlık cache'i; her işçide bir dışlanan ısınma. Üç tur sırası
(prefill/decode aşama sayısı): 22,33,32,44,42; tersi; 32,42,22,44,33.
Her karışık kol kendi sürekli yükseğine karşı bağımsız değerlendirilir:
prefill çıktıları bit-eşit, decode'da BF16'ya göre **en fazla 2 ek** küme
uyuşmazlığı / 48, **en az %2** daha az decode paket baytı ve **üç turun
her birinde en az %1** daha düşük medyan blok decode gecikmesi. Düz W4 ayrıca
raporlanır. Tüm koşullar gerekli. Sonradan eşik veya örnek değiştirilmez.

## Ubuntu'da tekrarlama

RTX 4090/SM89, sürücü 580.178.04, CUDA toolkit 12.0.140, Torch 2.7.1+cu126,
Transformers 4.51.3, Samsung 980 PRO/ext4. Batch=1, deterministik eager
attention, TF32 kapalı. Süreler GPU senkronizasyonlu blok duvar saati;
rotary ve seçili uzman çağrıları dahil, süreç açılışı, politika sözlüğünü
seçme, sonuç kopyası ve KV denetimi hariç. Her tur/kol ayrı süreç; aynı
turdaki **48 decode adımının medyanı** karşılaştırılır. SSD sayacı başarılı
hizalı ağırlık paketi isteklerini sayar; NAND veya tüm süreç byte sayacı değildir.
K/V doğrulaması kopyalarını GPU'da yapar; deney bittikten sonra kanıt
dosyasında son tensörün kaydedilmesi, aktif KV'nin SSD'ye sayfalanması değildir.

```bash
R=/home/ilkergalipatak/harpq-phase-vo.3vDKBS
OLD=/home/ilkergalipatak/harpq-mixtral-first.aV9Pq2
P=$OLD/demand-check/package
PANEL=/home/ilkergalipatak/harpq-mlp-confirm.X9PiWh/inputs
B=/home/ilkergalipatak/harpq-expert-packet-auth.a5Vzzl/bridge/build
PY=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
export PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
cd "$R/proof-src"
NEW=$(mktemp -d /home/ilkergalipatak/harpq-phase-repeat.XXXXXX)
"$PY" scripts/run_mixtral_phase.py --root "$NEW" --package "$P" --panel "$PANEL" \
  --shard "$OLD/model-00001-of-00019.safetensors" \
  --trace "$B/trace/native/cuda/libharpq_torch_projection.so" \
  --fast "$B/fast/native/cuda/libharpq_torch_projection.so"
"$PY" scripts/audit_mixtral_phase.py --root "$NEW" --package "$P" --panel "$PANEL" --out "$NEW/audit.json"
```

Yalnız mevcut kanıtı yeniden denetlemek için son komutta `--root "$R"`
ve daha önce kullanılmamış bir çıktı yolu kullanılır. Başka bir zamanlama
koşusunun aynı milisaniyeleri vermesi beklenmez.

Ön kayıt `fef7c1c`, GPU çalıştırıcı `099c40a`, denetleyici `1ae0b36`.
İki bağımsız çevrimdışı yeniden denetimde aynı rapor SHA-256'sı:
`35be00fbad5efcc29af4d1c183e22ed6d4f59a4f8d0d2ff13ea89466fc781105`.
Girdi makbuzu `f4f5be0e191ed2aacc9970cd890e1353290b0b1bd89d06457afd269be9a34678`.
582 Python testi Ubuntu ve Mac'te geçti; Mac CPU derlemesi, smoke ve golden
kontrolleri geçti, platforma özgü native testler Mac'te açıkça atlandı.
