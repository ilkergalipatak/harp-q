# 2 GiB'de Mistral paketlerini yeniden doğrulamanın maliyeti

Ölçüm öncesi karar: [doğrudan K-blok çekirdeği](MISTRAL_K_FUSED.md),
aynı tam K kodları ve ek RAM yerleşimi. Fiziksel GPU 0'da, mevcut iki
geliştirme girdisi; 16-token prefill + üç sıcak ortak-geçmiş adımı.
Paket kapıları ve aktif GPU KV değişmez; yeni ağırlık veya dış kıyas yok.

1. Ayrı, senkronize profilde (2 ve 4 GiB, satır 0) duvar zamanını
   doğrudan oku, CRC, iç SHA/başlık, dış SHA, gövde kopyası/denetim,
   PyTorch host hazırlığı, bloklayan H2D çağrısı, fused projeksiyon ve
   kalan olarak ayır. Çift sayım, hatalı baytlar veya farklı puan = geçersiz.
2. 2 GiB'de iki SHA yolunun toplamı sıcak duvar süresinin ≥%25'i ise
   tekrar doğrulamada bir alternatif dene: ilk erişimde **tüm** özgün
   kontroller ve sonrasında bir kez 1 MiB'lik tüm çerçeve parçalarının
   konuma bağlı SHA-256 tanıkları. Sonraki okumada aynı önek/manifest
   için bütün parçaların digest'i paralel olarak yeniden hesaplanmadan
   veri kullanma. Tampon büyüklüğünü, dosya ve H2D trafiğini değiştirme.
3. Ana saatler profilsiz. 2 / 4 GiB cgroup, sıfır swap; seri ve aday,
   iki girdi, iki ters sıra, her kol yeni süreç: 16 koşu, 8 çift.
   2 GiB'de dört çiftin her birinde sıcak ortalama iyileşmeli ve toplu
   ortalama en az %10 düşmeli. 4 GiB (sıcak dosya yok) toplu ortalama
   artışı en çok %5. İki bütçede de ilk forward toplu ortalaması en
   fazla %10 artabilir. Ek durum boyunu ve zirveleri açıkla. Başlangıç
   maliyeti eşiği aşarsa genel aday kabul edilmez; ayrı hata görmezden
   gelinmez. Önceki kaynak/satır/bütçe ile tüm skorlar, okunan önekler
   ve seçilen cihazlar aynı olmalı. Hücre başına bir p95 betimseldir.

**Bağımsız ikinci soru, örtüşme sonuçları görülmeden:** İlk deneyde
lazım olan bütünlük, trafik ve bütçe kontrolleri geçerse kabul edilen
doğrulayıcıyla devam et (hız eşiği geçmezse eski seri doğrulayıcı).
Sadece 2 GiB, aynı iki girdi ve iki ters sıra. Bir önceki/sonraki
token veya başka blok için okuma yok. Yalnız yürütülmesine girilmiş
dense Mistral bloğunun yedi zorunlu projeksiyonu içinde bir sonraki
disk eksiği, en çok bir arka plan işi; prefill eskisi gibi seri. Her
okuma doğrulanmadan kullanılamaz, gelecek iş başka bir GPU'ya taşınmaz.
Tüm skorlar ve baytlar eşit, dört eşleştirmenin her birinde sıcak
ortalama daha düşük, toplu kazanç ≥%5, ortalama ilk forward artışı ≤%5.
4 GiB'de sıfır okuma ve sıfır başlatılan iş bir negatif kontrolde aranır;
orada hız iddiası yapılmaz. RAM zirvesi veya doğrulama ölçütü aşılırsa
hız tek başına kabul sayılmaz. Örtüşme, işçinin başlamasıyla tüketicinin
onu beklemeye başlaması arasındaki gerçek iş süresidir; saf GPU aktif
zamanı veya SSD servis süresi değildir.

Son kontrol: kabul edilen yol(lar)dan sonra her bütçede taze bir süreç,
satır 0, 16+31 ortak-geçmiş adımı. İki iyileştirme de reddedilirse bu
kontrolü başlatma. 32 × 32.000 skorun eski K çekirdeğinin dosyasıyla
birebir eşliği, 31 sıcak adımın her birinde okuma/H2D, doğrulanan
çerçeveler ve sınırlı önden okuma tanıkları aranır. Tek uzun girdi;
haricî motor veya bilinmeyen metin kıyası değil.

## Senkronize tanı: nerede bekledik?

Model Mistral-7B-v0.1, tam K kodları, ext4 üzerinde WSL2 Linux
6.6.87.2, fiziksel RTX 4090 GPU 0, sürücü 610.88, PyTorch 2.7.1+cu126,
sm_89 CUDA 12.9.86 çekirdeği, batch 1, TF32 kapalı. İlk erişim
uygulama için soğuk; Linux dosya önbelleğinin durumuna dayalı bir
fiziksel SSD gecikmesi iddiası yok. Normlar, KV, paket yerleşimleri,
sözlük ve çıkış katmanı [önceki deneyle](MISTRAL_K_FUSED.md) aynı.

| Birbirine eklenebilen, çakışmayan süreler (ms/sıcak token) | 2 GiB | 4 GiB |
|---|---:|---:|
| Doğrudan dosya aç/fstat/oku/kapat | 336 | 0 |
| CRC32C | 138 | 0 |
| Gövde SHA-256 + başlık üretimi (CRC hariç) | 742 | 0 |
| Başlık ve dolgu dahil dosya SHA-256 | 732 | 0 |
| Kalan gövde kopyası ve doğrulama | 126 | 0 |
| PyTorch için host tensörü hazırlığı | 145 | 108 |
| Bloklayan H2D çağrısı ve senkronizasyon | 550 | 253 |
| Fused projeksiyon çağrısı ve senkronizasyon | 110 | 46 |
| Kalan model/çalıştırıcı | 193 | 127 |
| **Toplam** | **3.073** | **535** |

2 GiB'de iki SHA yolu **%48,0**; yalnız dosya çağrısı %10,9.
4 GiB'de bütün sıcak paketler RAM/GPU'daydı; bu yüzden 0 ms beklenen
negatif kontrol. H2D saati saf PCIe bant genişliği değil; senkronize
profildeki bu süreler profilsiz çalıştırmanın saatleriyle toplanmaz.

## Eşlenmiş deney 1: yeniden okunan çerçeveler

İlk erişimde dosyanın kimliği, yük boyu, sırası ve öncülü, CRC32C,
gövde/dosya SHA-256'sı ve dolgu baytları kontrol edildi. Yalnız RAM
veya GPU'da kalmayacak aşamalarda, bu **başarılı** kontrolden sonra
aynı tam çerçevenin sıralı 1 MiB parçalarının özetleri saklandı.
Sonraki okumada yeni gelen bütün baytların bu özetlerle eşleşmesi
gerekiyor; dosyanın tarihine veya sadece başlığına güvenilmiyor. Bu,
önceden doğrulanmış değişmez çerçeveyle bayt eşliği kontrolüdür;
ikinci okumada iç CRC ve iç SHA'yı ayrıca tekrar hesaplamaz.

| Sert host sınırı | Sıcak ortalama, seri → parçalı (s/token) | p50 | p95 | İlk forward ortalaması (s) |
|---|---:|---:|---:|---:|
| 2 GiB | 3,062 → 1,553 | 3,032 → 1,629 | 3,222 → 1,667 | 8,671 → 9,062 |
| 4 GiB | 0,465 → 0,456 | 0,386 → 0,388 | 0,674 → 0,636 | 9,481 → 9,521 |

2 GiB'de dört çiftte ortalama düşüş aralığı %47,5–52,4; toplu
**%49,3**. İlk forward **%4,5 daha yavaş**. 4 GiB'de sıcak dosya
okuması zaten yok; çiftler aynı yönde değil ve %2,0 ortalama farkı
SHA hızlanması olarak yorumlamıyoruz. Eşikler geçti. Her sıcak adımda
2 GiB için 116 aşamanın 1.916.223.488 dosya baytı tekrar doğrulandı;
süreçte kalıcı ek **parça özeti** 61.248 B (Python nesneleri/işçi
yığınları dahil değil). 4 GiB'de özet oluşturulmadı. En büyük cgroup
zirveleri 2.022.813.696 ve 3.874.000.896 B; swap/OOM/limit olayı yok.
Her kol ve bütçedeki skor dosyası o girdinin eski fused çıktısıyla
birebir. İlk forward, yükleme/kurulum dahil sunucu TTFT'si değil.

## Eşlenmiş deney 2: girilen blokta en çok bir dosya işi

Kabul edilen parçalı doğrulayıcı her iki kolda açık. Aktif blokta en
fazla yedi zorunlu dense projeksiyonun **yalnız RAM/GPU'da eksik**
olanları programa girer. Bir CPU işçisi bir paketi okur ve doğrular;
tüketici onu alınca sıradaki tek iş açılabilir. Gelecek blok veya
token yok. Bir projeksiyon için doğrulanan bütün aşamalar “bir paket
demeti” sayılıyor; tek disk çağrısı anlamına gelmiyor. MoE router'ı
için bu zorunlu sıra varsayılmamalı.

| 2 GiB, aynı dört eşleştirme | Ardışık | Bir demet önde |
|---|---:|---:|
| Sıcak ortalama (s/token) | 1,549 | 1,166 |
| p50 / p95 (s/token) | 1,633 / 1,661 | 1,178 / 1,285 |
| İlk forward ortalaması (s) | 9,062 | 8,984 |

Toplu düşüş **%24,7**, dört çiftte %17,1–31,2. Her sıcak adımda aynı
58 demet, 116 aşama, aynı dosya/H2D baytı. 12 sıcak ölçümün
ortalamasında işçi 740 ms çalıştı; bunun 385 ms'si tüketici o işe
gelmeden geçti, tüketici beklemesi 358 ms oldu. Bu üç süre birbirine
eklenmez. Tek demetin en büyük sıkıştırılmış gövdesi 33.030.144 B
(31,5 MiB), 2 GiB cgroup zirvesi 2.031.300.608 B. 4 GiB negatif
kontrolünde sıcak okuma, önden okuma işi ve bekleme sıfır. İki
iyileştirmenin yüzdeleri farklı kontrol serilerindendir, toplanamaz.

## İkisi birlikte: 32 konum

2 GiB'de 31 sıcak adımın her birinde tam 58 demet okundu; baştan
sona 3.596 aşama ve 59.402.928.128 dosya baytı yeniden doğrulandı.
4 GiB'de ilk forward'dan sonra tek bir dosya işi açılmadı. Her iki
koşuda her konumun **32.000 skoru** önceki doğrulanmış K modelindekiyle
bit düzeyinde aynı. Model CPU'da çalıştırılmadı; Mac yalnız kayıt denetledi.

| Sert host sınırı | Sıcak ortalama | p50 / p95 | Dosya / H2D B/sıcak token | Cgroup zirvesi B |
|---|---:|---:|---:|---:|
| 2 GiB | 1,064 s | 1,063 / 1,186 s | 1.916.223.488 / 2.839.019.520 | 2.029.002.752 |
| 4 GiB | 0,394 s | 0,379 / 0,436 s | 0 / 2.831.155.200 | 3.874.570.240 |

KV GPU'da. İki bütçede de soğuk ilk forward, sırasıyla 9,444 / 9,514 s.
Bu tablo bir geliştirme girdisi ve bütçe başına bir uzun süreçtir; dış
motora karşı süre, toplam istemci VRAM'i veya genellenebilir dil
kalitesi göstermez. Q4_K/Q6_K burada aynı ağırlıklar altında mekanizma
kontrolüdür; bağımsız HARP kuantizerine otomatik sonuç aktarılmaz.

## Yeniden üretme

WSL: `$r/kverify.bt7zva`; küçük Mac kayıtları: `build/kverify-bt7zva`.
İki geliştirme girdisi, bağlam ve skor oracle'ları önceki deneyden.
`scripts/launch_k_verify.py --help` parametreleri gösterir; yalnız
gerekli paketleri/sözlükleri görebilen, swap'sız ayrı istemcilerle
`profile`, `pairs`, `overlap`, `long` sırasıyla çalışır. Girdi olarak
önceki aşamanın rapor SHA-256'sı gerekir. Karar ölçütünü geçmeyen yol
sonraki deneyde seçilmez. CPU üzerinde ham kayıt denetimi:

```sh
export PYTHONPATH=src:scripts
study=build/kverify-bt7zva
cache=build/kcache-lMHFcC
old=build/kgemv-r0GxGD
manifest=build/kanchor-Zb7skB/packs/manifest.json
pairs=4b49776e7bcd95d59f9c8f3e46d2733aaa25740485a501dd3103264d447c1bf1
overlap=b63495c6fb2a7e1d315ac187b640c359071cc529b5c077dc16cc278b6f2d5fe3
python scripts/audit_k_verify.py profile "$study" "$cache" "$old" "$manifest"
python scripts/audit_k_verify.py pairs "$study" "$cache" "$old" "$manifest"
python scripts/audit_k_verify.py overlap "$study" "$cache" "$old" "$manifest" --pairs-sha "$pairs"
python scripts/audit_k_verify_long.py "$study" "$old" "$manifest" "$pairs" "$overlap"
```

Dört raporun tamamı WSL ve Mac'te bayt bayt aynı çıktı. Profil SHA-256:
`c3a4a426b8b9e8d791d7fc8cc0c28d4c9193fccf0893cf70d65621ca2eb5905a`;
uzun kontrol: `109227d9dd0f85e32d64f0f5d509277f69f2063575559cc0e5f073bd0e14584a`.
İki eşlenmiş raporun özetleri yukarıdaki komutlarda. WSL'de 725/725
Python testi geçti. Mac'te 716 geçti, 9 cihaz/platform testi açık
gerekçeyle atlandı; native CTest'te 13 geçti, 20 platform testi atlandı.
Yerel Linux SSH bu turda erişilemedi. [Dış kalite ve hız
kriterleri](CROSS_FAMILY_DECISION.md) değişmedi; bu sonuçlarla yeni
model ailesine geçiş veya llama.cpp karşısında üstünlük ilan edilmedi.
