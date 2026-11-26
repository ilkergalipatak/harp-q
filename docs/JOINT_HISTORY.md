# Mistral-7B: bir ağırlık geçişinde birkaç token doğrulama

Önceden belirlenen test: [ikinci aşama RAM](SECOND_STAGE_RAM.md) ve
gate4/up6/down8 seçimi iki kolda da aynı. Değişen tek seçenek
`--history-verify`. Ek model kullanılmaz. En fazla üç aday önceki
metinden gelir; hedef Mistral bir ile dört konumu birlikte değerlendirir.
Uymayan adaylar kullanıcıya gönderilmez ve KV'den kesilir. KV GPU'da kalır.
İzin ancak son tamamlanmış projeksiyon teklifleri hâlâ geçerliyse ve
sıfır ila 81.920 B embedding rezervasyonunun **tamamında** aynı hassasiyet
sığıyorsa verilir. 81.920 B, dört ayrı 16 KiB satırın 4 KiB hizalı en
kötü durumudur; 250 MiB başlık ayrıca ve yalnız bir kez sayılır. Gerçek
çalıştırma üst sınırı değil, gerçek satır aralıklarını öder. Sınırda
tek-token yoluna dönülür.

**Kapı:** Aynı RTX 4090, 2/4 GiB swap'sız host, 2.560 MiB MPS, tek istek,
ek ısınma yok, her koşuda yeni süreç ve soğuk dosyalar. Eski işlevsel
pozitif kontrol `one two three, one two three, one two` (8 yeni token)
ve doğal negatif kontrol `The sky is` (4 yeni token); ikisi de daha önce
kullanılmıştır, kör kalite testi değildir. Her istem/bütçe için bir seri
ve bir doğrulamalı istek; sıra dengelenir. Gerçek yayımlanan ID'ler aynı
olmalı; her adımda istenen prefix, üç kaynağın gerçek hizalı okumaları,
GPU'ya taşınan ağırlık ve çıktı sayısı denetlenir. Geçiş/eliminasyon
yoksa kazanç sayma. Süreler açıklayıcıdır; aynı hücrede tek tekrar
genel hız veya rakip üstünlüğü göstermez.

## Doğal istemler için ayrı karar kapısı

Ön kontrolleri gördükten sonra, fakat aşağıdaki iki metni veya çıktısını
incelemeden önce: mühürlü 64×65 WikiText panelinin sıfır tabanlı 15. ve
47. satırlarının ilk 16 korpus ID'si, sırasıyla. Başka satır arama.
Metne çevir ve gerçek CLI'nin BOS dahil yeniden tokenladığı ID'leri mühürle.
Bu iki pencere önceki öğretmen-zorlamalı kalite ölçümünde kullanılmıştır;
yeni olan, üretilen serbest devamların bu iki yolda sınanmasıdır.
Yalnız 2 GiB no-swap host, aynı 2.560 MiB MPS ve aynı paket; her isteme
en fazla 16 yeni greedy token (EOS'ta dur). Satır 15 seri/doğrulamalı,
47 doğrulamalı/seri; her koşu yeni ve soğuk. ID, hassasiyet ve gerçek
trafik kapıları aynıdır. İki isteğin decode hizalı baytları toplamında
en az %10 azalma yoksa bu panel daha büyük bir **dar-bütçeli hız
deneyine** gerekçe değildir; eşiği sonradan ayarlama. Tek tekrarın saatleri
betimleyicidir. Geniş bütçe bu karara dahil değildir.
