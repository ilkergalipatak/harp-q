# G31 — Mistral: çift katmanlarda %1,42 artışın paket hesabı

**3 Aralık 2026.** [G30'da](MISTRAL_PROTECTED_FRESH.md) elenen seçici, 1.024 konum boyunca sabit kontrolde bulunan **1.589 ek paketi katman 20'den** çıkarmış. Bunların 1.161'i yerine katman 18'de, 294'ü yerine katman 16'da paket alınmış. Bu iki katman yeni alımların %91,57'si. Eşit fiyatlı her erken alım gelecekte bir paketi bırakmayı gerektiriyordu; fiilî farkı yaratan, **bırakılan paketlerin alınanlardan daha fazla yerel hatayı önlüyor olması**. Ortalamada bırakılan bir paket 0,3723; alınan bir paket 0,2887 SSE değerindeydi.

## Hangi seçimler değişti?

Sayı birimi **konum × paket**; 1.589 benzersiz ağırlık dosyası değil. Çift katmanlarda sabit maske 0–18'de hiçbir ek paket, 20/22/24/26/28/30'da ise katman başına 14 paketin tümünü alıyordu. Dinamik seçim 84 ek paket/konum ve 987.136 B/paket koşulunu korudu. Çift katmanlardaki 86.016 satın alma hakkının %1,85'i yer değiştirdi; 22–30'daki seçimler değişmedi. Alınmayan bir ek paket, taban ağırlığın atlanması demek değil.

| Sabite göre değişen ek paket | Değişim sayısı | Çift katman SSE farkına katkı (aday − sabit) |
|---|---:|---:|
| Katman 20'de bırakılan | 1.589 | +591,5261 |
| Katman 18'de yeni alınan | 1.161 | −381,2466 |
| Katman 16'da yeni alınan | 294 | −60,9612 |
| Diğer erken çift katmanlarda yeni alınan | 134 | −16,4660 |
| **Net; 1.589 hak yer değiştirdi** | **0 ek hak** | **+132,8522** |

Sıfır tabanlı fiziksel katman ve grup numaralarıyla, en yüksek kaybı veren **20/8** (342 kez, +130,8744), **20/11** (342, +122,1262) ve **20/6** (250, +109,2410) birlikte bırakılan faydanın %61,24'ünü oluşturdu. Alınanlar arasında en büyük katkılar **18/9** (115, −39,4910), **18/11** (108, −35,9669) ve **18/1** (112, −34,1881). [224 paketin tamamının dökümü](evidence/mistral-protected-even-swaps.csv) değişmeyenleri de içeriyor. Bir konumda birden çok değişim olabileceğinden örneğin “18/9, tam olarak 20/8'in yerine geçti” denemez; bu tür birebir çiftler uydurulmadı.

Tek bir belge toplamı sürüklemiyor: çift katmanlar **16/16 belgede** daha kötü; ilk ve son sekiz belgede artış sırasıyla %1,2373 ve %1,6154 (her yarıda sabit hata payda). Token bazında 632 kötüleşti, 190 iyileşti, 202 değişmedi. Bunlar aynı belgelerden gelen ilişkili konumlardır; 1.024 bağımsız örnek veya yeni doğrulama değildir.

## Sorun erken harcama mı, paket sırası mı?

Her konum ve katman için seçicinin gerçekten aldığı paket adedini sabitledik. O katmanda k paket alındıysa en iyi ihtimalle en büyük k hata giderilir; geriye en küçük 14−k hatanın toplamı kalır. Bu, yalnız ölçüm sonrasında hesaplanabilen bir sınır; alternatif seçim maskesi kurulmadı, veriyle fit yapılmadı.

| Çift katmanlar, tüm panel | Yerel SSE |
|---|---:|
| Sabit maske (kendi katman adetlerinde zaten en düşük) | 9.337,7016 |
| Gerçekleşen dinamik **adetlerde**, kusursuz katman içi sıralamanın alt sınırı | 9.331,0858 |
| Gerçekleşen adetler **ve** gerçek paket seçimleri | 9.470,5539 |

Hesap kapanıyor: **−6,6158** (adet değişiminin iki alt sınır arasındaki farkı) **+ 139,4680** (gerçek sıralamanın kendi alt sınırına uzaklığı) **= +132,8522 SSE**. Sıralama açığının 76,9631'i katman 20'de hangi paketlerin bırakıldığından, 50,2226'sı katman 18'de ve 11,4495'i katman 16'da hangilerinin alındığından geliyor. Yalnız alıcıya bakmak, kaybın büyük bir kısmını kaçırır.

Dolayısıyla “bu adetlerle çift katmanlar kaçınılmaz olarak kaybeder” doğru değil: kusursuz sıralama sabiti toplamda %0,0709 geçebilirdi. Ancak bu **çok dar** bir pay; paketi sadece daha iyi sıralamakla kayda değer kazanç da garanti değil. Düşük ürün enerjisinin yetersizliği, sonraki katmanların yalnız fit ortalamalarıyla temsil edilmesi ve erken kararın geri alınamaması mevcut kuralın özellikleri. Bu muhasebe üçünün ayrı nedensel etkisini ölçmez.

## Eşit bütçede bir sonraki seçici için çıkarım

Tek bir hipotez: her erken alımı aynı aile ve fiyattaki belirli bir **gelecek sabit paketten vazgeçme** kararıyla birlikte değerlendir. Şu anki düşük aşamalı üründen tahmin edilen fayda, gelecekte bırakılacak hakkın yalnız eski kalibrasyondan tahmin edilen maliyetini güvenilir biçimde aşmıyorsa hakkı sakla. Aynı hak iki kez harcanmasın; artırımlar yine 84/133 ve toplam 229.462.016 B/konum olsun. Gelecekteki gerçek aktivasyon/hata, GPU'da henüz okunmamış paket veya G30 grup kimlikleri karar girdisi olamaz.

Bu çalışma yeni seçiciyi **çalıştırmadı**. Sonraki tasarımda kural, belirsizlik hesabı ve kıyaslar yalnız eski fit materyaliyle dondurulmalı; sabit maske ile “çiftler sabit, tekler dinamik” kontrolü önceden tanımlanmalı. Bu 16 belge yalnız teşhis olarak işaretlenir: katman 20'yi veya 20/8'i elle koruma, eşik tarama, bu panelde yeni skor ya da G30 kararını değiştirme yok. Ayrı ve daha önce kullanılmamış belgeler doğrulanamazsa yeni kalite iddiası yapılmaz. NLL/PPL, SSD trafiği ve gecikme bu teşhiste ölçülmedi.

## Tekrar ve kapsam

[Salt okunur hesap](../scripts/explain_protected_swaps.py), G30'un mühürlü maskesini, hata tensörünü ve eski sabit maske/fiyatı SHA zinciriyle doğrular. WSL deney kökünün `protected-rate.ssFVOD` dizininden, mevcut NumPy ortamında:

```sh
python /path/to/repo/scripts/explain_protected_swaps.py \
  wiki-validation-input/g11.gixePo/screen draw.t2rlNB/normalized-input/fit
```

Çıktıda `cells` sütunları: fiziksel katman, grup, bırakılan adet, yeni alınan adet, kaybedilen SSE, kazanılan SSE. CSV son iki alanı 9 ondalığa yuvarlar. G30 audit SHA-256: `08f1407813fc7e6c5c534000b22cce39f1b56d214160850d62ce50b80bdf5ffb`. Ayrı bir skaler CPU hesabı paketlerin yönünü, adetleri, belge farklarını ve sıralama alt sınırını doğruladı. Yeni veri indirmesi, metin/token açılması, ağırlık yükleme veya GPU işi yok; kaynak GPU ölçümü [G30](MISTRAL_PROTECTED_FRESH.md)'dur.
