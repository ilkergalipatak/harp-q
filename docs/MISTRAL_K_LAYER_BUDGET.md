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
