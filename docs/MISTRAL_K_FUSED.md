# Mistral-7B: K paketinden doğrudan tek-token çarpımı

Geliştirme deneyi; [önceki ölçümdeki](MISTRAL_K_CACHE.md) yoğun FP32
projeksiyon açılımını kaldır. Kaynak HQKA0001; bu, özgün 2+2+2+2
kuantizerin yerini alan yeni bir varsayılan değil. Q4_K iki, Q6_K üç
sıralı önek destekliyor. Eksik kuyrukta son mevcut önekle çalış; bir
paketi değiştirerek veya bütünlük denetimini atlayarak hız kazanma.

Ölçüm öncesi kabul: CUDA kernelinde tüm beş önek, birden fazla 256'lık
sütun bloğu, işaretli ölçekler ve varsayılan dışı stream. Tam modelde
her iki RAM bütçesinde 16 token prefill eski yoldan, sonraki üç ortak
geçmiş adımında 224/224 projeksiyon doğrudan paketlerden. Embedding,
head, KV, kuantize kodlar, dosya/H2D baytları ve GPU/RAM yuvaları aynı.
İki geliştirme girdisi, iki sıra tekrarı, büyük GPU önbelleği ve ek RAM
yok; iki yöntem her eşleştirmede taze istemci. Aynı argmax, her
32.000 skor için atol=rtol=0,002. Eski sonuç yalnız arşiv doğrulaması,
süre kontrolü için eşzamanlı deney serisinde yeniden ölçüm. Sekiz
eşleştirmede de sıcak ortalamanın düşmesi ve iki bütçede ayrı ayrı
en az %10 düşüş geliştirme hız eşiği. Başarısızlık da raporlanır.
Karşılaştırma farklı motorlarla veya eşit toplam VRAM ile değil.

**Ayrı uzunluk kontrolü (ilk kısa koşular başladıktan sonra, uzun sonuç
görülmeden):** Kısa doğrulama ve iki bütçedeki önceden belirlenmiş hız
eşiği geçerse, büyük GPU yerleşimine daha önce sınanmış ≤512 MiB son RAM
yuvalarını ekle. Aynı kalibrasyon satırı 0'da, 16 giriş + 31 tek-token
adımı. Üç taze süreç: 4 GiB yoğun referans, 2 GiB fused, 4 GiB fused.
32 × 32.000 skoru yoğun kuantize referansla toleransta ve tüm
argmax'ları aynı bekle. Her sıcak adımda eşit H2D ve önceki yerleşim
deneyindeki gerçek dosya baytları (4 GiB: sıfır) aranır. Ayrı olarak
aynı geçmişte gerçek llama.cpp Q4_K_M'nin hangi seçimlerinin uyuştuğunu
raporla; farklı hesap hassasiyetleri yüzünden birebir skor beklenmez.
Bu tek geliştirme metninde uzunluk tanısıdır, yeni dil kalitesi paneli
veya dış motora karşı hız sıralaması değildir.
