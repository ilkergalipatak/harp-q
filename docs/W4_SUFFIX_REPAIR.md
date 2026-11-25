# Yeni W4 tabanı için W6/W8 residual'larının yeniden hazırlanması

Tek tarif; gizli test skorları bu tarife girmez. Orijinal Mistral BF16
ağırlıkları FP32'ye yükseltilir. Sabit iki aşamalı adayın **gerçekte
decode edilen W4** değeri çıkarılır. Bu artık hataya mevcut NumPy
kuantizerinin değiştirilmemiş group128, FP16 ölçekli iki aşaması uygulanır.
Yeni W6 ve W8, bu iki aşamayı sırayla W4'e ekler. İlk iki pack dosyasının
SHA-256'sı aynı kalmalı. Yeni tam paketin her aşamasının hizalı bayt
sayısı eski dört-aşamalı Mistral'daki aynı aşamaya eşit olmalı.

Paketleme deneyi dili puanlamaz. Tüm 224 projeksiyonda paket
doğrulaması ve CPU'da ilk/son gerçek tile için bağımsız artık-hata
kod/ölçek kontrolü gerekir. Sonraki **ayrı** kalite kapısı: önceden
sabitlenen 32×64 train penceresinde eski W6 ve W8'e karşı yeni W6 ve W8.
İki eşleşmenin her birinde ortalama NLL bozulmasının 10.000 pencere
bootstrap %95 üst sınırı ≤0,05 nat/hedef olmalı; ortalama yeni W6 kaybı
yeni W4'ten, yeni W8 kaybı yeni W6'dan yüksek olmamalı. Tüm native
prefix'ler yoğun referansla doğrulanmadan varsayılan değişmez. W4 için
ayrılmış test paneli üst katman ayarı için kullanılmaz.
