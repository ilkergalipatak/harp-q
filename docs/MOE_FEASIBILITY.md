# HARP-Q ve MoE: uygulanabilirlik, fırsat ve sınırlar

Tarih: 2026-11-03. Bu belge bir **araştırma yönü değerlendirmesidir**; MoE üzerinde elde edilmiş
HARP-Q sonucu değildir. Aktif çalışma, onaylanan `SPEC_W4_BASELINE_PILOT.md` dense karşılaştırmasıdır.
Yeni MoE modeli indirilmedi; bu belge uygulama veya deney kapsamını genişletmez.

## Kısa yanıt

Evet, uzmanların lineer ağırlık matrislerine aynı `128×128`, `2+2+2+2` residual temsil uygulanabilir.
MoE, ihtiyaç oldukça SSD/RAM/GPU arasında ağırlık taşıma fikrimiz için dense modele göre daha doğal
bir aday olabilir. Ancak **daha uygun bir erişim örüntüsü, daha kolay kuantizasyon demek değildir**.
Bu avantaj henüz HARP-Q için ölçülmüş değil.

Mixtral katman başına sekiz FFN uzmanından token başına ikisini seçer. Seçim zamanla değişir;
dolayısıyla tüm modelin depolanması gereken ağırlıkları, o tokenın aktif ağırlıklarından büyüktür.
Prompt veya batch boyunca kullanılan uzmanların birleşimi çok daha geniş olabilir. Sekizde iki
uzman çalışması tek başına dört kat hız veya dört kat toplam bellek tasarrufu garantilemez.
[Mixtral of Experts](https://arxiv.org/abs/2401.04088)

## Yeniden kullanılabilecek ve eksik parçalar

Mevcut tile/residual codec, hizalama, bağımlılık denetimi ve checksum mekanizması uzman matrislerine
de uygulanabilecek yapı taşlarıdır. Bunlar henüz tamamlanmış bir MoE model adaptörü sayılmaz.
Her matrisin katman, uzman ve projection kimliği; seçilen uzmanların ağırlıklı birleştirilmesi;
GPU üzerindeki aktivasyon akışı ve gerçek cache politikası ayrıca doğrulanmalıdır.

İlk önerilen deneyde router, paylaşılan dikkat katmanları ve diğer hassas paylaşılan parçalar
FP16 tutulur; önce uzman FFN matrisleri kuantize edilir. Router ağırlığını FP16 bırakmak bile
yönlendirme eşitliğini garanti etmez: önceki katmanlardaki kuantizasyon hatası router girdisini
değiştirebilir. Bu nedenle token/katman bazında top-k uzman uyumu ayrıca ölçülmelidir.

## Neden kalibrasyon zorlaşır?

Her uzman aynı sayıda token görmez. Az seçilen bir uzman için dense modelde yeterli görünen toplam
kalibrasyon bütçesi yetersiz olabilir. MoEQuant, uzmanlar arası örnek dengesizliği ile uzman içi
örnek-ağırlık ilişkisini doğrudan kuantizasyon problemi olarak inceler.
[MoEQuant](https://arxiv.org/abs/2505.03804)

HARP-Q için öneri: gerçek router ile geçen aktivasyonlardan **uzman başına** momentler, örnek
sayıları ve dağılımlar toplamak; az gözlenen uzmanları açıkça raporlamak. Eksik istatistiği sıfır
kabul edip başarılı kalibrasyon gibi sunmamak. Gerekirse önceden belirlenmiş örnek yeterliliği
kuralı veya daha yüksek hassasiyetli fallback ayrı deney sözleşmesinde tanımlanır; bu politika
bugün uygulanmış değildir. Router ağırlıklarını/gating katsayılarını korumak zorunludur.

## Depolama ve zamanlama araştırma sorusu

Uzman seçimi mevcut aktivasyondan çıkar; kesin seçim bilinmeden yapılan prefetch tahmindir.
Yanlış tahmin SSD trafiğini artırabilir, cache alanını tüketebilir veya gerekli paketin son
teslim zamanını kaçırmasına yol açabilir. Önerilen çalışma birimi uzman × tile × residual stage'dir;
residual yalnız önceki stage'lerle birlikte kullanılabilir. Cache miss durumunda seçilmiş bir
uzmanı sessizce düşürmek aynı modeli çalıştırmak değildir.

Önemli mevcut sınır: C1 dense pilotunda tek 2-bit stage'in kalitesi kullanışsızdı. Dolayısıyla
“yetişmeyen uzmanda 2-bit yeter” politikası kalite bakımından güvenli kabul edilemez. Çalışabilir
bir base stage ile kabul edilebilir model kalitesi farklı koşullardır. MoE'de kabul edilebilir
asgari prefix ayrıca ölçülmeden otomatik düşük-bit fallback açılmamalıdır.

## Yenilik iddiası nasıl sınanır?

“MoE + düşük bit + uzman offloading/prefetch/cache” tek başına yeni değildir. HOBBIT bu bileşimi
dinamik hassasiyet seçimiyle ele alır; HARP-Q için yakın sistem baseline'ıdır.
[HOBBIT](https://arxiv.org/abs/2411.01433)

Sınanabilecek daha dar hipotez: **aynı uzman temsilini yeniden yüklemeden, eldeki prefix üzerine
residual paket eklemek**, ölçülmüş kalite yararı ve paket yetişme süresiyle birlikte seçildiğinde,
eşit gerçek bellek bütçesinde sabit-bit ve çoklu-hassasiyetli uzman cache'inden daha iyi sonuç verir
mi? Bu bir hipotezdir; yeni, üstün veya yayınlanabilir olduğu şimdiden söylenemez. Rakiplerin
gerçek temsil/çalıştırma ayrıntıları incelenmeden “onlar ayrı kopyalar tutuyor” genellemesi yapılmaz.

## Önerilen sıra ve ölçümler — henüz başlatılmadı

1. Dense B1 ile quantizer kalitesi/grid etkisi ve GPTQ farkını ayrıştırmak.
2. FP16 öğretmeni erişilebilir bir küçük MoE seçip model/lisans/revizyon/veri bütçesini dondurmak.
3. Router ve expert FFN doğruluğu; tüm prefix'ler; uzman başına kalibrasyon yeterliliği.
4. Önce aynı routed tokenlarla yerel projection hatası, sonra serbest yönlendirmeyle tüm-model
   kalite ve top-k yönlendirme uyumu. İlk ölçüm ikincisinin yerine geçmez.
5. Native uzman yürütme yolu doğrulandıktan sonra iki gerçek VRAM/RAM bütçesi: PPL ve görev
   kalitesi, TTFT, median/p95 ITL, uzman cache hit'i, SSD bytes/token, boşa prefetch ve deadline miss.
   Cold/warm cache, prefill/decode ve batch boyutları ayrı raporlanır. Aktif KV SSD'ye taşınmaz.
6. GPTQ/RTN kalite kontrolleri yanında uygun expert-offload sistemiyle ve scheduler ablation'larıyla
   karşılaştırma; ardından ikinci donanım. Dense pilotun FP16 reconstruction süreleri bu kanıtın
   yerine kullanılamaz.

Bu sıra, mevcut dense çalışmasını bırakmak anlamına gelmez: önce temsilin kalite sorununu
ayırır, ardından MoE'nin sunduğu erişim seyrekliğini sistem düzeyinde sınar.
