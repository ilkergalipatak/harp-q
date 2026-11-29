# Mistral HQRA0001: tek blok müdahaleleriyle W6 bütçesi

**Ölçüm öncesi kayıt.** Önceki [iki panel](ANCHOR_ALLOCATION.md) kapalıdır.
Bu sefer sinyal yerel matris hatası değil, gerçek son token kaybıdır. Bu bir
eğitim/eleme deneyi; herhangi bir hız, kör test veya Q4'e üstünlük iddiası yok.

1. Sabit WikiText-2 train ve tokenizer. 32 fit ve 64 bağımsız doğrulama
   penceresi × 64 hedef. PCG64 620304/620305, önceki HQRA girişleriyle ve
   iki yeni küme arasında ortak 12-token dizisi yok. Önceki düzenli train
   pencereleri için 1/512 ızgaradaki merkezleri, önceki HQRA kalibrasyonunu
   ve 64 token kenar payını dışla. Pencereler ve betikler puanlamadan önce mühürlenir.
2. Aynı 32 katman, 224 projeksiyon. Sabit W6 ve 32 tek blok W6→W4, 32 tek
   blok W6→W8. Bir blok müdahalesi o bloktaki **yedi** matrisi kapsar; diğer
   31 blok W6. Aynı 32×64 sonraki-token NLL, KV yok, TF32 kapalı, GPU 0.
   Hesabı hızlandırmak için bağımsız koşullar batch'te gruplanabilir: ağırlıklar
   yine diskten, bir seferde bir projeksiyon. Sabit W6, W4-blok 0, W8-blok 31
   olağan tek-politika yoluyla tekrar koşulacak; her pencere NLL farkı ≤0,0001 nat.
3. **Tek aday:** iki farklı bloğu (bir W4 verici, bir W8 alıcı) seç; 992 sıralı
   çift içinden iki tek-müdahale NLL farkının toplamını en küçük yap. Eşitlikte
   küçük verici sonra küçük alıcı. Tahmin pozitifse bile en iyi zorunlu çifti
   raporla; bu durumda otomatik terfi yok. Tüm blokların aşama artışları için
   gerçek hizalı dosya ve H2D maliyetlerinin eşitliğini doğrula. Eski yerel
   hata verisi yalnız betimleyici sıra karşılaştırmasıdır, seçime giremez.
4. Adayı ve kaynak kayıt özetlerini **doğrulama kayıpları okunmadan** sabitle.
   Gerçek birleşik müdahaleyi fit'te ölç (toplamsal tahminin hatası);
   bağımsız 64 pencerede sabit W6, aday ve her iki bloğu +13 döndürülmüş
   eşit-bayt kontrolü tek-politika yolunda ölç. Her üçü tam aynı dosya/H2D
   bütçesinde. Geçiş: fit tahmini <0, doğrulamada aday−W6 ortalama ≤−0,005
   nat/hedef ve tek yönlü %95 üst sınır <0; aday−döndürülmüş üst sınır <0.
   Komşu ikili pencere kümeleri, PCG64 620300, 10.000 tekrar. Geçerse ancak
   *gelecekteki* yeni kör panellere aday olur; geçmezse bu kuralı genişletme.

**Ayrı doğrulama çalıştırılmadan önce kaydedilen SHA-256:** girdi mührü
`620ce6ca811c5e10b82d919f9fa9d2f40f765868f89e58fe69b6f070230e0fc1`;
65 fit koşulu ve dokuz kaynak dosyasına bağlı tek seçim
`7c9866e56c88f5b6e7fe8ccfe227d2797cd7ec16e6925be471f1feff250e464b`.
