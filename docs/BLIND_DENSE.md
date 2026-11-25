# Mistral-7B: daha önce denenmemiş istemlerde eş bütçeli karşılaştırma

Bu protokol yeni üretim skorları veya süreleri görülmeden sabitlendi.
Önceki [sekizli panel](CONFIRM_EIGHT.md) taslak fırsatları görüldükten
sonra ölçülmüştü. Burada tekrar oranına veya model çıktısına bakarak
istem seçilmez. Yeni model/veri indirilmez.

**Örneklem:** Yerel WikiText-2 test token akışını altı eşit aralığa böl.
Her birinde merkeze en yakın 48 tokenı al (eşitlikte önceki konum).
Önceki Mistral test kayıtlarının 320 aralığına ve diğer seçilmiş aralıklara
en az 64 token mesafe bırak. İlk 16 ID test akışında tekil olmalı ve
eğitim/doğrulama akışının hiçbir yerinde aynen bulunmamalı. Bu yalnızca
projedeki sabitlenmiş deneylerle ayrıklıktır, modelin ön eğitimine ilişkin
bir iddia değildir. İlk 16 ID prompt; sonraki 32 ID **ayrı dosyada** kalır
ve serbest üretime asla verilmez. Süreç model çalıştırmadan iki dosyanın
ve çalışma sırasının özetini mühürler.

**Tasarım:** Aynı altı istem × iki sistem belleği tavanı (2/4 GiB, sıfır
swap) × üç yol (seri HARP-Q, geçmiş taslağını doğrulayan HARP-Q, llama.cpp
Q4_K_M hibrit, 14/33 GPU katmanı): 36 bağımsız soğuk çalışma. GPU istemci
tavanı 2.560 MiB, tek RTX 4090. Altı olası kol sırası her bütçede birer
kez; bütçelerin ilk çalışma sırası dönüşümlü. HARP-Q'da 256 MiB GPU,
256/1.280 MiB RAM ağırlık cache'i, adım başına 4 GiB hizalı okuma sınırı.
Dar bütçede W4, genişte ilk sekiz girdi W4 sonra W6 beklenir; gerçek
prefix ve okuma ayrıca denetlenir. Geniş zarfın doğrulaması burada
deneyseldir; kullanıcı CLI'ında varsayılan davranış değişmez. Etkin KV
GPU'da, ısınma yok, ilk EOS veya 32 token. Başarısız/erken biten/hız
kazandırmayan örnekler kalır; olumlu tekrar seçme veya değiştirme yoktur.

**Ölçütler:** Her bütçede ayrı toplam tamamlanma; HARP-Q için önceden
kullanılan ≥%8 süre azalması, hiçbir istemde >%5 gerileme olmaması ve
seri/doğrulamalı greedy/skor eşliği (atol=rtol=0,002). HARP-Q ve
llama.cpp farklı cevap verebileceğinden ortak çıktı sayısına erişme
süresi ile gerçek EOS/32 tamamlanma süreleri ayrı; ilk token, yayımlanan
ID sayısı, süreç blok okumaları ve HARP-Q hizalı ağırlık/H2D baytları
ayrı raporlanır. Eksik kol için hız kazanımı hesaplanmaz. Bağımsız kalite
ölçüsü aynı 6 × 32 gerçek korpus hedefinde token başına negatif log
olasılığıdır; HARP-Q'nun asıl hassasiyet geçmişi ve Q4'ün hibrit yerleşimi
korunmalıdır. Rakibe karşı kalite–gecikme kazanımı için aynı bütçede hem
ortalama kayıp hem de ortak uzunlukta toplam süre daha düşük olmalı.
Altı istem ve tek GPU yayın düzeyinde genelleme veya p95 kanıtı değildir.

## Ubuntu kaydı

Ubuntu'daki deney kökü `/home/ilkergalipatak/harpq-blind.C4RI7z`.
Sabitlenen test başlangıçları (token): 27864, 83640, 139417, 195194,
250970, 306747. Dosyaların SHA-256 değerleri:

| Dosya | SHA-256 |
|---|---|
| `inputs/protocol.json` | `ea887e753c5171d3854d898109d706f1ad0e4e8667208f7e6c404e5b3cd5dbde` |
| `inputs/prompts.npy` | `5a3be365aa7d3f8eb82ec51b2633c3231b1587a3538416dc4dfe477e8171bd4a` |
| `inputs/targets.npy` | `8c15464552e22f435110e579abe4054ce27f1362f84ba498d8184d46a053d304` |

GPU işi ve ondan sonra başlayacak bağımsız denetim SSH oturumuna bağlı
değildir. Mevcut seriyi **yeniden çalıştırmadan** durumu görmek için
Ubuntu'da:

```sh
cd /home/ilkergalipatak/harpq-blind.C4RI7z
systemctl --user show harpq-blind-c4ri7z.service harpq-blind-c4ri7z-proof.service -p Id -p ActiveState -p Result -p ExecMainStatus
tail -n 8 driver.log
tail -n 8 proof.log
```

`ledger/*.end` yalnızca o sürecin bittiğini gösterir; başarısız kayıtlar
da burada kalır. Ham makbuzlar HARP-Q için `harpq-budget.Q3WGPJ`,
llama.cpp için `harpq-budget.RfLvEi` altında `blind6-r*-h*-*`
dizinlerindedir. Denetim ayrıca paket planını, seçilen hassasiyeti,
GPU KV ilerlemesini, bellek tavanlarını, zaman sırasını ve eşleşen
üretim geçmişindeki skorları kontrol eder. Kalite kontrolü kendi ürettiği
metni ödüllendirmez: FP32, HARP-Q ve Q4_K_M aynı 192 gerçek devam
tokenını puanlar. `proof/timing.json` gecikme ve trafik;
`proof/quality.json` bağımsız tekrar, kayıp ve karşılaştırma kararıdır.

## RTX 4090: 36 soğuk üretimin tamamlanmış zamanlaması

36/36 süreç temiz çıktı; OOM yok. Altı istemin tümünde üç yol da her iki
bütçede 32 token üretti. Böylece tabloda **aynı çıktı sayısına** kadar
geçen toplam süre ile gerçek tamamlanma süresi aynı. Her hücre, altı ayrı
soğuk süreçte başlatmadan son tokenın yayımına kadar geçen sürelerin
toplamı; tek isteğin gecikmesi, GPU kernel süresi veya p95 değil.

| Sistem RAM tavanı | Seri HARP-Q | Doğrulamalı HARP-Q | llama.cpp Q4_K_M | HARP-Q decode geçişi: seri → doğrulamalı |
|---|---:|---:|---:|---:|
| 2 GiB (W4) | 716,058 s | 584,469 s | 240,588 s | 186 → 147 |
| 4 GiB (W4 → W6) | 986,100 s | 792,271 s | 28,905 s | 186 → 146 |

Doğrulamalı yol kendi seri kontrolüne göre toplam süreyi **%18,38 /
%19,66** azalttı. Girilen iki kapı da geçti: toplamda en az %8 iyileşme ve
tek bir istemde bile %5'ten fazla gerileme olmaması. Ayrıca tüm 12
seri–doğrulamalı çiftte greedy ID'ler ve aynı geçmişteki skorlar önceden
belirlenen eşliğe uydu. 64/65 aday tokendan 39/40'ı kabul edildi (sırayla
2/4 GiB). Kazanç tek tip değildi: üçüncü istemde iki bütçede de 31 → 31,
dördüncüde 31 → 13 geçiş. Her bütçede altı seri ve altı doğrulamalı
isteğin 12'şer prompt geçişi bu **decode** sayılarına dahil değil.

| RAM | Hizalı paket okumaları: seri → doğrulamalı | GPU'ya ağırlık baytı: seri → doğrulamalı |
|---|---:|---:|
| 2 GiB | 647,729 → 520,785 GB | 682,888 → 548,696 GB |
| 4 GiB | 799,994 → 638,073 GB | 1.038,879 → 827,081 GB |

Baytlar altı isteğin prompt ve decode toplamıdır, ondalık GB. Bunlar
paket ve ağırlık-H2D sayaçlarıdır; tüm süreç disk/NAND baytı değildir.
HARP-Q ağırlığın aynı taramasından birden fazla doğru token çıkarabiliyor.
Ancak doğrulamalı yol dahi Q4_K_M süresinin 2 GiB'de **2,43**, 4 GiB'de
**27,41** katını aldı. Q4 karşısında gecikme kazanımı yok; sonuç farklı
donanım, dil kalitesi veya bütün MoE ailesi hakkında bir hüküm değil.

Kaynak: Ubuntu deney kökünde `proof/timing.json`, SHA-256
`bf8a14a035659a8763381763097cb3d90fc1f295a2dc538c851c5463e05ee8f8`.
Üç motorun gerçek korpus devamına verdiği olasılıklar ayrı kalite
makbuzundan değerlendirilir; aynı çıktı uzunluğu aynı kalite demek değildir.

### Aynı 192 gerçek devam tokenında kalite

Altı istem × 32 sabit korpus hedefi. Her motor hedefi görmeden, önceki
gerçek tokenlardan bir sonrakine olasılık verdi. Bu skorlar ayrı bir
doğruluk sürecinde alındı; bu sürecin bellek kullanımı veya duvar saati
sınırlandırılmış üretim koşularına mal edilmedi.

| Yol | Ortalama NLL ↓ | PPL ↓ | İlk tercih doğru |
|---|---:|---:|---:|
| Özgün ağırlıklarla FP32 referans | 2,3106 | 10,081 | 96/192 |
| llama.cpp Q4_K_M, 14/33 GPU katmanı | 2,3189 | 10,165 | 95/192 |
| HARP-Q, 2 GiB zarfının W4 geçmişi | 2,5986 | 13,445 | 90/192 |
| HARP-Q, 4 GiB zarfının W4 → W6 geçmişi | 2,4204 | 11,250 | 92/192 |

Her motorun kendi ürettiği geçmişin bağımsız tekrarı da **36/36** geçti.
Seri ve doğrulamalı HARP-Q aynı tokenları ürettiği için onlar için ayrı
kalite kazanımı yazılmaz. İki bütçede de Q4_K_M karşısında önceden
tanımlanan **kalite–gecikme Pareto koşulu geçmedi**. Süre ve kayıp aynı
yönde rakibi destekliyor. Bu altı örnek genel dil kalitesi veya yayın
düzeyinde istatistiksel üstünlük iddiası taşımaz.

`proof/quality.json` SHA-256:
`ec093815a3732ce901cf7a9b2bcce21aa619b2cdc9e5ed72029b80fdf1301614`.
