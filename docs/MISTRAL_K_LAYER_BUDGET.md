# Mistral 4 GiB: GPU'ya atanan decoder ağırlığı gecikme farkını açıklıyor mu?

**Ölçüm öncesi karar:** Ana rakip aynen 14/33 llama.cpp Q4_K_M.
Araştırma sorusu için aynı sabit ikilinin ikinci, tanısal katman ayarını ekle.
Filtreler yalnız önceden mühürlenmiş manifest ve HARP yerleşimini kullanır;
zaman veya kalite sonuçlarına göre katman sayısı aranmaz. Tam decoder
projeksiyonlarının GPU'da **saklanan** yararlı kod ve ölçek baytları:
HARP 1.354.235.904, llama son 14 katman 1.847.328.768. En yakın ardışık
son katman sayısı 10 (1.324.154.880 B; 30.081.024 B daha az). Seçimde
embedding, başlık, norm, KV ve çalışma alanı yok: bu **eşit toplam VRAM**
değildir. HARP'ta hesap yeri ile saklama yeri de aynı olmak zorunda değil.

4 GiB ortak host cgroup, swap 0, soğuk guest dosyaları. Aynı WikiText ve
Shakespeare istekleri, 16 giriş/8 seçim, iki ters sıra. HARP daha önce
seçilen kanıtlı tam önek; deneysel doğrudan-kopya kolu değil. Üç kolda
dörder yeni süreç. Katman atamaları 0–32 gerçek stderr'den doğrulanacak;
HARP iç skoru kendi önceki doğrulanmış dosyasına eşit olmalı. Her dış
kolun çıktısı ve geçmişi korunur; değişirse raporlanır. Her birinin
TTFT, sıcak ortalama/p50/p95, gerçek guest okuma sayacı ve host zirvesi
ayrıca raporlanacak. OOM veya erken bitişi gecikme kazanımına çevirme.

Tanısal oran = (10-katman ortalaması − 14-katman ortalaması) /
(HARP ortalaması − 14-katman ortalaması). Yalnız tam ufuk ve pozitif
paydada yorumla. ≥0,5 ise ölçülen sıcak farkın en az yarısı bu tek ayar
değişikliğiyle daralıyor. Bu oran nedensel bir zaman dökümü değil:
katman ayarı KV yerini, CPU belleğini ve sayfa davranışını da değiştirebilir.
10-katman kontrolüne karşı kazanılsa bile eski 14-katman sonucu veya
iki bütçeli aile geçiş eşiği değiştirilmez.

## 12 taze isteğin sonucu

**Katman başına GPU yerleşimini yaklaştırmak farkın çoğunu kapatmadı.**
4 GiB host, WSL2/ext4, Threadripper PRO 9955WX, Windows sürücü 610.88,
fiziksel RTX 4090 GPU 0, Torch 2.7.1+cu126, llama.cpp b6000. Batch 1,
işlem başına 16 girdi, 8 seçim (7 sıcak aralık); ek ısınma yok.
Her seferinde ayrı cgroup, swap sıfır, model dosyaları guest cache'inde
soğuk. HARP için HQAT dosyasının 39 sayfası da soğuk. 12/12 süreç tam
ufukta bitti. İki dış yerleşimin ürettiği tüm seçimler dört çiftte de
aynı. HARP kendi dondurulmuş tam skorlarına bit bit eşleşti.

| 4 GiB | İlk token (s) | Sıcak ort. / p50 / p95 (ms/token) | Sıcak guest okuması (B/token, ort.) | Host zirvesi (B) |
|---|---:|---:|---:|---:|
| HARP, sabit kanıtlı yerleşim | 7,227 | 125,81 / 118,96 / 184,35 | 0 | 4.211.585.024 |
| llama.cpp, 14 GPU katmanı (ana) | 4,699 | 56,98 / 54,95 / 61,80 | 59.392 | 4.294.967.296 |
| llama.cpp, 10 GPU katmanı (tanı) | 5,014 | 64,78 / 63,89 / 70,16 | 58.807 | 4.294.967.296 |

Ortalama fark 68,83 → 61,03 ms/token. Ön kayıt oranı **%11,33**,
%50 ölçütünün altında. HARP dört eşleşmede de iki dış koldan yavaş.
Bu bir hızlanma değil; tek başına GPU decoder payload farkının yeterli
açıklama olmadığını gösteren geliştirme kontrolü.

**Neyi eşledik?** Kontrol günlüğünde 14 için blok 18–31, 10 için
blok 22–31 CUDA0'da; çıkış katmanı ikisinde CPU'da. Gerçek CUDA model
tamponu 1.762,19/1.263,12 MiB; CPU mapped 2.403,18/2.902,24 MiB.
Kontrollerde ayrılan KV tamponu sırasıyla 14/10 MiB GPU ve 18/22 MiB
CPU. HARP'ın aktif KV'si GPU'dan ayrılmadı. Eşit toplam GPU belleği,
aynı sayıda PCIe geçişi veya aynı CPU aritmetiği söz konusu değil.

HARP'ta decoder için GPU'da saklanan 1.354.235.904 B ile GPU'da
**hesaplanan** 1.361.313.792 B/token farklı: kalan 7.077.888 B RAM'den
geliyor. Diğer 2.824.077.312 B/token 80 RAM FFN çağrısında işleniyor;
10-katman kontrolünde CPU'ya atanan decoder değeri 2.861.236.224 B.
Bu model/payload muhasebesi; fiziksel DRAM veya NAND sayaçları değil.
HARP ham çağrı kayıtlarında aynı sıcak adımlarda giriş kopyası / CPU
çarpımı / çıkış dönüşü 6,05 / 71,32 / 6,71 ms/token. CPU çarpımı
tek başına 10-katman kontrolünün tüm ortalamasından uzun. Bunun tamamı
ikinci Q8 düzeltmesine, Python'a veya bir başka operatöre atfedilemez.

**Sonraki deney:** farklı motorların toplam sürelerinden neden çıkarmak
yerine aynı gerçek FFN ağırlık ve aktivasyonlarıyla native işlem grafiği
kontrolü kur. Aynı grafiği (a) zaten doğrulanmış resident satırlarla,
(b) yalnız ilgili operatör istediğinde kabul edilen HQKA paketleriyle
besle. Ağın gördüğü çıktıyı ve düzeltme hassasiyetini sabit tut; sıfır
SSD okuması olan durumda kabul/temsil dönüşümü ile sıcak hesap bedelini
ayır. Önce bir blokta sonuç eşliğini ve hedefe anlamlı zaman payını
göster; aksi halde tam modeli taşıma. Tek blok dış kıyasın yerine
geçmez. Daha önce başarısız olan tek-terimli Q8 veya yalnız FFN gidiş
dönüşünü birleştirme deneyi tekrarlanmayacak. 2 GiB, iki-panel dil
kalitesi ve sert toplam VRAM hedefleri bu turda açık kaldı.

## Yeniden denetleme

Kaynak `ad6cc3a`; önceki iki karar [prefill ve doğrudan kopya
raporunda](MISTRAL_K_PROMPT_CLOCK.md). WSL `$r/koffload.retZgy`; aynı
doğrulanmış HQKA, özel GGUF ve önceden hazır iki Mistral shard'ı
kullanıldı; yeni indirme yok.

```sh
PYTHONPATH=src:scripts python scripts/audit_k_prompt.py build/koffload-retZgy \
  build/kattest-OWOR0j build/ktransfer-RIqH5J build/kanchor-Zb7skB/packs/manifest.json --layer-budget
```

Mac/WSL denetim SHA-256: `cd10c46e5f9417612a9efab5317d09e64ee129a4474ce22fbdbc3368ad6d0bea`.
WSL 844/844 Python testi. Mac 821 geçti ve 23 açık platform atlaması;
native CTest 13 geçti, 20 platform atlaması. İki eski deneyin denetimi
eski hash'lerle yeniden eşleşti. Yerel Ubuntu SSH bu turda “No route
to host”; GPU 0 deneyden sonra boş. Yeni varsayılan veya aile geçişi yok.
