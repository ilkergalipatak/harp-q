# Seçilen iki uzmanın oturumunu tek token boyunca koruma

Önceki [Sage yönlendirme izi](MOE_ROUTE_REPLAY.md) kullanılacak verinin
henüz kullanılmadan atılabileceğini gösterdi. Bu kez aynı kuralı gerçek
Mixtral sparse bloğuna bağladık. `run_mixtral_block.py stream --protect-current`
isteğe bağlıdır. Sekiz uzmanın hiçbiri önceden açılmaz; aynı anda en çok
iki native oturum tutulur. Tek token'da mevcut router'ın top-2 kararı gelince
bu iki kimlik dışındakiler çıkarılabilir. Örneğin bellekte eskiden yeniye
`[2,6]` varsa ve sıradaki hesaplar `[0,2]` ise, 0 için 2 yerine 6 çıkar.
2'nin oturumu ve içinde hâlâ tutulan ağırlık paketleri kullanılabilir.

Özgün Transformers uzman seçimi, projeksiyon sırası ve toplaması değişmez.
Şimdiki adaptör gate çıkışından aynı softmax/top-2 işlemini ayrıca yapar;
tek token başına iki int64 kontrol kimliğini GPU'dan hosta alır (16 B ve
bir senkronizasyon noktası). Aktivasyon geçişi değildir ama ücretsiz de
değildir. Çok token'lı ön dolumda yönlendirme birleşimi iki koltuğu
aşabilir; o yolda koruma ve ek kontrol aktarımı yoktur. Modelin etkin
KV belleği SSD'ye yazılmaz.

## Neler karşılaştırıldı?

- Küçük tam decoder: mevcut sentetik checkpoint ile W2/W4/W6/W8, üç
  pozisyon ön dolum + bir pozisyon GPU KV ile çözme. Her prefix için
  hidden, router, top-2, K ve V dizileri iki native kolda bayt düzeyinde
  aynı; ayrı yoğun referansa göre aynı doğrulama geçti. Bu dört girdide
  koruma hiçbir oturumu kurtarmadı. İki denetim sonucu da eski kaydın
  SHA-256'sını verdi: `1c988c9a56bd0c9cd3171fade98a84a1ddc00cb7456ed33f78900c81633816ff`.
- Tam boy hesap: sekiz [eğitilmiş Mistral-7B FFN'si](LAZY_EXPERT_PACKS.md),
  boyut 4.096/14.336, Mixtral top-2/8, W6. Gate kontrollü; beş tek-token
  geçişi iki erken çıkarma, bir aynı çift ve bir ayrık çift içerir.
  Ağırlık tutmama, uzman oturumu başına GPU'da 256 MiB veya RAM'de
  256 MiB; her yerleşimde koruma kapalı/açık. İki oturum için önbellek
  rezervi sırasıyla 0, 512 MiB GPU veya 512 MiB RAM; tüm süreç limiti değil.
  Seçimler `(6,2),(2,0),(0,2),(7,4),(4,2)`; hesap router puanına göre
  değil Transformers'ın artan uzman kimliği sırasıyla yapılır.

Ubuntu 24.04.4, RTX 4090 24.564 MiB, sürücü 580.178.04, ext4/NVMe,
Torch 2.7.1+cu126, Transformers 4.51.3, batch=1, FP32/TF32 kapalı.
Her tam boy kol yeni süreç ve doğrulanmış soğuk dosya cache'iyle başlar;
ayrı bir süreçte sıkıştırılmış ağırlıklardan GPU'da yoğun referans
hesaplanır. Ağırlıklar önceden mevcut; yeni checkpoint indirilmedi.
Bu çalışma hız veya PPL ölçümü değil. Tam boy kolda attention ve dil
modeli başlığı yok; gerçek Mixtral uzman kimliği dağılımı ölçülmedi.

## Tam boy native sonuçları

Her sayı beş girişin toplamı. Sıra **korumasız → korumalı**. Altı koşunun
her birinde aynı sekiz uzman paketi mevcut; başlangıçta 374.873 dosya sayfası
OS cache'i dışında. Yalnız yönlendirilmiş uzmanlar açıldı.

| Ağırlığın tutulduğu yer | Oturum açılışı | Doğrudan ağırlık okuması (MiB) | GPU'ya ağırlık kopyası (MiB) | Süreç blok okuması (MiB) |
|---|---:|---:|---:|---:|
| Tutulmuyor | 8 → 6 | 1.368,75 → 1.368,75 | 1.338,91 → 1.338,91 | 2.283,96 → 2.283,96 |
| GPU | 8 → 6 | 1.095,00 → 821,25 | 1.071,13 → 803,35 | 2.010,21 → 1.736,46 |
| RAM | 8 → 6 | 1.095,00 → 821,25 | 1.338,91 → 1.338,91 | 2.010,21 → 1.736,46 |

GPU'da tutma kolu, iki gereksiz yeniden açılışı engelleyerek **287.047.680 B
daha az doğrudan okuma ve 280.790.784 B daha az H2D** gerektirdi; bu
kontrollü dizide ikisi de %25. RAM kolunda doğrudan okumadaki fark aynı
ama H2D farkı sıfır; RAM isabeti GPU'da hesaplamak için hâlâ kopyalanır.
Doğrudan paketler native `io_uring/O_DIRECT` yolundan, H2D boyutları
native kopya sayacından, süreç blok baytları Linux `/proc/self/io`'dan
gelir. Oturum açma kapsamındaki blok okuması **her kolda 959.610.880 B**;
tekrar açılışın azalması bu ölçüde düşüş yaratmadı. Önbellek isabetinde de
`requests` artar: arama sayısı fiziksel okuma sayısı değildir.

Beş ayrı 4.096 boyutlu uzman-karışımı çıktısı altı native kolda bayt
düzeyinde aynı. Bu **30 çıktı**, aynı W6 paketlerini yoğun açan ayrı
hesapla karşılaştırıldı; en büyük mutlak fark **2,61e-8**. Koruma açık
her koşuda kontrol kimlikleri ayrıca toplam 80 B D2H. Cache'i korumak
hesap doğruluğunu değiştirmedi; ana kullanımda zaman kazandırıp
kazandırmadığı ölçülmedi. Bu yüzdeler Sage izindekilerle birleştirilmez.

### Bu desen gerçek metinde ne sıklıkta işe yarayabilir?

İki açık oturum, ardışık iki tek token, top-2/8 ve uzmanların artan kimlik
sırasıyla çalışması halinde bir erken çıkarma için **gerekli ve yeterli**
koşul: `max(şimdiki çift) == min(önceki çift)`. Örneğin önce `{2,6}`,
şimdi `{0,2}`. İki politika her token sonunda aynı iki koltuğu aynı
sırada bırakır. Kesişen uzman 6 olsaydı erken çıkarma olmayacaktı;
salt ortak uzman sayısı bu fırsatı ölçmez.

28×28 olası çift geçişinin **56'sında** koruma bir yeniden açılışı önler.
Tam enumerasyonda 1.232 seri ve 1.176 korumalı açılış. Ancak tüm geçişlerin
eşit olasılıklı sayılması bir kontrol varsayımıdır, gerçek router istatistiği
değil. Beş konumlu deney dört geçişin ikisini özellikle bu desenden seçti.
Yeni doğal izde önce istek ve katman sınırlarını koruyarak bu koşulun
sıklığını say; sonrasında gecikme ve gerçek bayt ölç. Varsayılan kapalı.

## Tekrar ve kaynaklar

Ubuntu: `/home/ilkergalipatak/harpq-protect-experts.erFL2L`. Adaptör
`a402f55`, altı worker ve referans `2fc9bf4`, gerçek native lookup
sayacını tanıyan bağımsız denetim `687fc05`. İlk denetim yanlış biçimde
isabette sıfır istek beklediği için durdu. Altı ham rapor veya çıktıları
değiştirilmedi, hiçbir GPU koşusu bu yüzden tekrar edilmedi. Son denetim:
`0a2c87062bc01672d89e0fc2c3550256042e0730b98428e1109635266116b769`.
784 geçişin tümünü kapsayan `43b7255` ile Mac ve Ubuntu'da 556 Python
testi geçti. GPU koşuları Ubuntu'da yapıldı; Mac süreleri kullanılmadı.

```sh
export PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
# Yeni, boş bir WORK altında birinci satır ayrı süreçte yoğun karşılaştırmayı üretir.
"$PY" scripts/expert_guard_pilot.py oracle "$PACKAGES" "$META" "$LIB" "$WORK/oracle"
for lane in zero0 zero1 gpu1 gpu0 ram0 ram1; do
  tier=${lane%?}; flag=
  case "$lane" in *1) flag=--guard ;; esac
  "$PY" scripts/expert_guard_pilot.py worker "$PACKAGES" "$META" "$LIB" "$WORK/$lane" --tier "$tier" $flag || exit 1
done
"$PY" scripts/expert_guard_pilot.py audit "$PACKAGES" "$META" "$LIB" "$WORK"
```

`PACKAGES` aynı hostta `harpq-lazy.6CbcVf/packages`; `META`, `LIB`
ve küçük tam blok komutları [checkpoint deneyinde](MIXTRAL_CHECKPOINT_BLOCK.md).
Mevcut ham kayıtları denetlemek için yalnız son satırı yeni bir denetim
hedefi olan çalışma kopyasında çalıştır; orijinal raporun üstüne yazılmaz.
