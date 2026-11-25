# Yeni Mistral ailesi: eşit bellek tavanında uçtan uca karşılaştırma

Ölçüm öncesi sözleşme. Yeni dört aşamalı aile ve tüm girdiler sabit.
Eski ailenin zamanlamaları bu sonuç yerine kullanılmaz. Model veya veri
indirilmez. [Üst hassasiyet deneyi](UPPER_HOLDOUT.md) ayrı kalır.

- Aynı [önceki bellek düzeninde](CONSTRAINED_W6.md) tek RTX 4090: Linux
  `memory.max` 2 veya 4 GiB, swap 0; özel MPS istemcisi 2.560 MiB ve
  gerçek tahsis testi. Her koşuda yeni servis, bağımsız tek bağlantılı
  deney dosyaları. Yalnız bu dosyaların sayfalarını soğut ve mincore
  ile doğrula. Diğer GPU hesap süreçleri bitmeden zamanlama başlatma.
- Batch 1, [ayrık üst-test](UPPER_HOLDOUT.md) örnekleminin ilk satırının
  ilk 16 ID'si; iki sekizli grup, sonra üç tekli adım (en çok dört yeni
  greedy token). Erken EOS varsa dört-token zamanlama noktası geçerli
  sayılmaz. Warm-up yok. Motorlar aynı promptu alır; farklı çıktılar
  üretebilir, her native çıktının kendi yoğun kuantize karşılığı gerekir.
- HARP-Q: her ileri geçişte 4 GiB doğrudan ağırlık okuma limiti, yalnız
  W4/W6, 256 MiB GPU ve 256/1.280 MiB kompakt RAM cache, sınırlı READV.
  Beklenti: dar zarfta hep W4, geniş zarfta ilk sekiz konum W4, sonra W6.
  llama.cpp: mevcut Q4_K_M (14 GPU katmanı) ve Q6_K (10), CPU mmap.
  Her zarfta sıra HARP, Q4, Q6 ve sonra Q6, Q4, HARP; önce 2, sonra
  4 GiB. Toplam 12 yeni süreç. Hata, OOM, zaman aşımı veya kayıp tekrar
  saklanır. Başarılı koşuların süresi seçilerek sunulmaz.
- Açılıştan ilk token, hazır modelden ilk token ve üç decode adımının
  medyanı; her iki tekrar ayrı raporlanır. Cgroup tepe belleği, sürece
  atfedilen blok okuması ve HARP-Q paket SSD/H2D sayaçları ayrı.
  Dört token veya iki tekrar p95 ya da servis genellemesi için yetmez.
- Kaliteyi aynı 4.096 sabit hedefte ölç: statik W4, konvansiyonel Q4_K_M
  ve Q6_K [üst-test çalışmasından](UPPER_HOLDOUT.md). Geniş zarf için
  ayrıca ilk 8 pozisyon W4, sonraki 56 W6 olan tam nedensel paket
  matematiği gerekir; saf W6 PPL'si bunun yerine kullanılamaz. Bu
  tarihte eklendiği için karışık-history karşılaştırması ikincildir.
  Üst-test veya gecikme sonucu görülerek yeni bir seçim yapılmaz.
- Aynı gerçek bellek tavanında daha yavaş veya daha kötü bir noktayı
  “Pareto iyileşmesi” diye sunma. İki tekrar arasında tersine dönen hız
  sıralamasını belirsiz olarak kaydet. Gerçek MoE veya ikinci GPU bu
  deney kapsamında doğrulanmış sayılmaz.

**İkincil yerleşim kontrolü (zamanlamalara paralel çalıştırılmaz):**
Üst-testteki konvansiyonel kalite skorları 33 katmanın tamamı GPU'dayken
alındı; hız deneyinde ise Q4 için 14, Q6 için 10 katman GPU'da. Aynı
4.096 hedefi gerçek 14/10 katman yerleşiminde ayrıca puanla. Her iki
yerleşimin kaybını ham skorlardan yeniden hesapla. Zaman tablosuna eşlik
eden konvansiyonel PPL için bu ikinci değeri kullan. Bu ayrı kalite
sürecinde RAM/VRAM tavanı uygulanmadığı açıkça belirtilir; zamanlama
ve bellek kanıtı yalnız sınırlandırılmış gerçek üretim süreçlerinden gelir.

## RTX 4090 sonucu: uyarlama çalıştı, rakibe Pareto kazanımı çıkmadı

Ubuntu 24.04.4, kernel 6.11.0-28-generic, Ryzen 9 7950X, RTX 4090,
sürücü 580.178.04, CUDA toolkit 12.0.140, Torch 2.7.1+cu126,
Samsung 980 PRO 2 TB, ext4. GPU tahsis sınırı her süreçte 2.560 MiB.
Her hücrede A/B ayrı koşudur. İlk token saniye; decode her bir koşuda
ilk tokendan sonraki **üç** gerçek adımın medyanı (s/token). PPL ayrı
4.096 hedefte, aynı model/yerleşim ve nedensel hassasiyet geçmişindedir;
zamanlanan dört çıktının PPL'si değildir.

| RAM | Motor | PPL ↓ | Açılıştan ilk token A/B | Hazırdan ilk token A/B | Decode A/B |
|---|---|---:|---:|---:|---:|
| 2 GiB | HARP-Q, W4 | 25,153 | 39,698 / 39,776 | 7,239 / 7,213 | 2,944 / 2,943 |
| 2 GiB | llama.cpp Q4_K_M | 17,919 | 3,501 / 3,479 | 1,112 / 1,102 | 0,625 / 0,628 |
| 2 GiB | llama.cpp Q6_K | 17,669 | 4,675 / 4,828 | 1,679 / 1,827 | 0,993 / 1,008 |
| 4 GiB | HARP-Q, W4→W6 | 21,851 | 41,092 / 41,213 | 9,026 / 9,037 | 4,106 / 4,119 |
| 4 GiB | llama.cpp Q4_K_M | 17,919 | 3,053 / 3,036 | 1,040 / 1,022 | 0,043 / 0,043 |
| 4 GiB | llama.cpp Q6_K | 17,669 | 4,391 / 4,354 | 1,686 / 1,642 | 0,314 / 0,302 |

12/12 süreç tamamlandı, OOM/OOM kill yok. Her süreç kendi cgroup RAM
tavanına ulaştı (2.048/4.096 MiB tepe, sayfa cache'i dahil). Üç motor
da bu kısa promptta aynı ID'leri seçti: `[4264,3693,28725,298]`.
Her iki HARP-Q tekrarında 19×32.000 skor bağımsız, KV paylaşmayan tam
nedensel referansla karşılaştırıldı: dar/geniş bütçede en büyük mutlak
fark 0,00002480 / 0,00003147 ve tüm argmax'lar aynı.
Serbest üretimde aynı dört token, eşit dil kalitesi değildir. Q4/Q6
kontrollerinin hibrit ve tümü-GPU kalite skorlarında 4.096/4.096 argmax
aynı ve ortalama NLL farkı sıfır; bu, diğer bağlamlar için genel garanti
veya aynı kernel yerleşimi iddiası değildir.

**Oku ve taşı.** Dar bütçede HARP-Q beş geçişte W4 seçti; her sıcak
decode'da 3.254.968.320 B hizalı paket ve 3.440.828.416 B ağırlık H2D.
Geniş bütçede geçişler W4/W6/W6/W6/W6: ilk 8 konum W4, kalan konumlar
W6. Sıcak decode 4.048.015.360 B paket, 5.294.946.304 B H2D.
Yani bu politika ek RAM'i daha yüksek kalite için kullandı ve **daha
yavaşladı**. 4 GiB'de Q4'ün son iki decode'unda süreç blok okuması
iki tekrarda da sıfırdı; HARP-Q ise her seferinde yeniden okudu.
Sayaçlar NAND trafiği veya toplam süreç RAM'i değildir.

**Karar.** İki tekrarda ve iki eşit bellek tavanında da konvansiyonel
kontroller daha hızlı ve daha iyi PPL verdi. Bu sonuç HARP-Q için dergi
düzeyinde üstünlük kanıtı değil; tam tersine hangi maliyetin azaltılması
gerektiğini gösteriyor. Süreç ilk ileri geçişe hazır olduğunda 8,667 GB
okumuştu. [Açılıştaki tam pack SHA taramasını ve bir sonraki doğrulama
kapısını](LAZY_OPEN_GATE.md) sıcak decode I/O'sundan ayrı ele al.

Temiz kaynak `2e94848`; Mac ve Ubuntu'da 366'şar Python testi, smoke ve
iki golden geçti. Mac'te CUDA kapalı native CTest: 12 geçti, 19 platform
kontrolü açıkça atlandı. Tüm ham gözlem ve karşılaştırmalardan üretilen
`envelope.json` SHA-256:
`dd4fd5aca5120e9576c1c07c13423e0ccae1c01d2a613e0777eeb05175c1cf9e`.

## Çevrimdışı tekrar

Ubuntu çalışma kökü `U=/home/ilkergalipatak/harpq-upper-test.IIZMMv`,
özel bellek deneyi `E=/home/ilkergalipatak/harpq-budget.RfLvEi`. Bunlar
mevcut kanıt dizinleridir. Aşağıdaki tam tekrar bunların üstüne yazmaz.
`P,C,B,PY,L,X` [üst hassasiyet tarifindeki](UPPER_HOLDOUT.md) yollardır.
Mevcut `$U/audit.json` ham test logitlerinden üretilen bağımsız rapordur.

```bash
set -e
cd "$U/verified"
export PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
# Eldeki ham dosyalarla denetim; yeni bir JSON adı verilir.
"$PY" scripts/audit_repaired_envelope.py --root "$E" --quality "$U" --oracle "$U/greedy" \
  --library "$L" --out "$U/envelope-replay-new.json"
# Yeni koşu: yukarıdaki üst-test tarifinden üretilmiş YENİ kalite dizini kullan.
# Q=$OUT  (inputs/, old/, repaired/, native/, konvansiyonel kollar ve audit.json)
NEW=$(mktemp -d /home/ilkergalipatak/harpq-budget.XXXXXX)
"$PY" scripts/prepare_repaired_envelope.py --root "$NEW" --prior "$C" --pilot "$P" --baseline "$B"
args=(--root "$NEW" --ids "$Q/inputs/ids.npy" --library "$L")
"$PY" scripts/replay_repaired_envelope.py quality "${args[@]}" --out "$Q/history"
PYTHON="$PY" bash scripts/repaired_envelope_times.sh "$NEW" "$Q/inputs/ids.npy" "$L"
"$PY" scripts/replay_repaired_envelope.py greedy "${args[@]}" --out "$Q/greedy"
for j in 0 1; do
  "$PY" scripts/score_envelope_control.py q4_k_m --inputs "$Q/inputs" --half "$j" \
    --gguf "$NEW/fixtures/q4.gguf" --exe "$X" --out "$Q/hybrid-q4_k_m$j"
  "$PY" scripts/score_envelope_control.py q6_k --inputs "$Q/inputs" --half "$j" \
    --gguf "$NEW/mistral-q6_k.gguf" --exe "$X" --out "$Q/hybrid-q6_k$j"
done
"$PY" scripts/audit_repaired_envelope.py --root "$NEW" --quality "$Q" --oracle "$Q/greedy" \
  --library "$L" --out "$Q/envelope.json"
```
