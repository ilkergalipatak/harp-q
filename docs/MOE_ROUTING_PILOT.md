# MoE: Sırası gelmeyen uzmanın ağırlığı okunuyor mu?

**Yönlendirmeden sonraki ileri geçişte hayır; mevcut global paketin ilk açılışında
ise bütünlük taraması var.** Ubuntu/RTX 4090'da, gerçek Transformers
`MixtralSparseMoeBlock` içinde tek token iki uzman seçtiğinde HARP-Q yalnızca
onların altı matrisini SSD → RAM → GPU yolundan yürüttü. Seçilmeyen altı
uzman için bir native projeksiyon veya fazladan ağırlık paketi isteği olmadı.

Bu **önceden eğitilmiş Mixtral-8×7B sonucu değil**. Resmî konfigürasyon,
top-2 softmax, uzman satırlarının ayrılması ve ağırlıklı birleştirme gerçek
Mixtral kodu. Geçişi tekrarlanabilir kılmak için gate kontrollü; uzmanların
yerine mevcut Mistral-7B-v0.1 paketindeki 0–7. katmanların eğitilmiş FFN'leri
bağlandı. Her uzmanda iki 14.336 × 4.096 ve bir 4.096 × 14.336 matris var.
Yeni checkpoint indirilmedi. Bu test metin üretimi, kalite, süre veya gerçek
router dağılımı ölçmez. GPU'ya yerleşik tek model parametresi küçük gate;
uzman aktivasyonları GPU'da, iki ağırlık önbelleği de sıfır. Tam model veya
attention/KV testi değil.

## Ne denetlendi?

Hazır native Release kaynak `5e409a5`, adaptör ve deney `d51a3b0`.
Ubuntu 24.04.4, RTX 4090, driver 580.178.04, PyTorch 2.7.1+cu126,
Transformers 4.51.3; [aynı SSD/ext4 ve toolkit](STAGE_SOURCE_REUSE.md).
Batch=1, FP32, TF32 kapalı, sabit tohumlar, yük ve süre kıyaslaması yok.
Her model çağrısında beklenen uzman, matris, satır sayısı, aşama,
okuma isteği, SSD/H2D baytları ve kaynak açma sayısı ayrı denetlendi.
Boş satır grubu sıfır istek; dokuz satır gelen uzman 8+1 gruba ayrılır.
Aktivasyonlar native sınırda CPU'ya kopyalanmaz. Çıktılar yalnız denetim
için ileri geçiş bittikten sonra CPU'ya alınır.

| Girdi | Prefix | Farklı uzman | Matris çağrısı | Doğrudan SSD (B) | Ağırlık H2D (B) |
|---|---|---:|---:|---:|---:|
| 1 token, aynı iki uzman | W2 | 2 | 6 | 95.682.560 | 93.596.928 |
| Aynı | W4 | 2 | 6 | 191.365.120 | 187.193.856 |
| Aynı | W6 | 2 | 6 | 287.047.680 | 280.790.784 |
| Aynı | W8 | 2 | 6 | 382.730.240 | 374.387.712 |
| 4 token, kısmen çakışan seçim | W6 | 6 | 18 | 861.143.040 | 842.372.352 |
| 8 token, birlikte tüm uzmanlar | W6 | 8 | 24 | 1.148.190.720 | 1.123.163.136 |
| 9 token, bir uzmanda 8+1 sınırı | W6 | 3 | 12 | 574.095.360 | 561.581.568 |

Farklı süreçteki bağımsız referans, v2 paketlerini CPU'da birleştirip
dequantize eder; GPU'da yoğun lineer işlemler, SiLU ve bilinen rotalardan
doğrudan ağırlıklı toplam kullanır. Native lineer veya Transformers yönlendiricisini
çağırmaz. Yedi vakada **102.400** çıktı bileşeninin hepsi finite ve
`atol=rtol=0.002` içinde; en büyük mutlak fark **5,961×10⁻⁸**.
Tam eşit kayan nokta sonucu iddiası yok.

**Başlangıç sınırı.** V2 okuyucusu oturum başında bütün pack'leri SHA-256
ile tarar; bu, bütün modeli GPU'ya yüklemek değildir ama seçilmeyen
uzmanların diskteki alanlarına hiç dokunulmadığını da söyleyemeyiz.
İlk keşif koşusunda açılış sırasında Linux süreç blok sayacı 6.181.535.744 B
arttı. İlk W2 forward'da paketler 95.682.560 B, süreç 103.440.384 B:
7.757.824 B fazlanın kaynağı o kayıttan ayırt edilemedi; bu koşu
bayt eşitliği eşiğini geçmedi ve saklandı. Tekrarda önce ilk forward
ayrı kaydedildi, ardından aynı girdi ve sıfır ağırlık cache'iyle yeniden
başlandı. Yedi ölçümün **her projeksiyonunda ve ileri geçiş toplamında**
`/proc/self/io:read_bytes` tam beklenen ağırlık I/O'suna eşitti.
İlk kullanımdaki fazlalık bu tekrarda yeniden görülmedi. OS sayacını
SSD'nin donanım erişim izi veya tümüyle soğuk model kanıtı olarak kullanmıyoruz.

## Çevrimdışı tekrar

```sh
E=/home/ilkergalipatak/harpq-routed.hJqL1W
PY=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
LIB=/home/ilkergalipatak/harpq-stageio.TTTuRI/src/build/cuda/native/cuda/libharpq_torch_projection.so
FULL=/home/ilkergalipatak/harpq-mistral.1EkKjY/full
META=/home/ilkergalipatak/harpq-signal.UUfSZJ/mixtral-metadata
cd "$E/verified"
R=$(mktemp -d "$E/rerun.XXXXXX")
for mode in stream oracle audit; do
  PYTHONPATH=src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 "$PY" scripts/check_routed_experts.py "$mode" \
    --full "$FULL" --metadata "$META" --library "$LIB" --output "$R/$mode" || break
done
```

İlk kabul edilmiş kaydı tekrar puanlamak için yalnız `audit` çalıştırıp
`--output "$E/repeat/yeni-denetim"` ver; var olan çıktı adları tekrar
kullanılmaz. Temiz kopyadan yeniden denetlenen rapor SHA-256:
`95c8756ad781b02f98ea46d105d16ba823f76db8a5d103316b108fe4bcdbcb78`.
Ayrıca temiz kaynakta `clean-runs/` altında akış ve yoğun referans yeni
süreçlerde baştan çalıştırıldı. Yedi senaryonun her birinde akış ve
referans dizilerinin ayrı ayrı SHA'ları, rotalar, baytlar ve farklar ilk
kabul edilmiş koşuyla eşleşti (`jq -S .steps` SHA-256
`af0b7069d481c3f7b153c1300b325d2df9ff60de13059e7c266fc62a94cca49f`).
Sonraki [uzman bazlı paket deneyi](LAZY_EXPERT_PACKS.md), seçilmeyen
uzmanların **oturum açılışında da** okunmamasını ayrıca doğruladı.
Gerçek Mixtral'in ilk bloğu
için [ayrı tek-shard planı](LARGE_MODEL_PILOT.md) geçerli.
