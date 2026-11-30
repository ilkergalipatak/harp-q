# Mistral: bir token W6 up paketini hangi şeritte istiyor?

**Karar:** W4 gate çıktısı faydalı bir sinyal; ancak mevcut 128 satırlık
ardışık gruplamada W6 düzeltmesi tek tük şeritlerde yoğunlaşmıyor. Bu
yerleşimi tam modele taşımıyor ve hız/SSD üstünlüğü bildirmiyoruz.

Bu deney [tam model zaman çalışmasından](MISTRAL_WARM_SPAN.md) farklıdır:
llama.cpp kodlarının HQKA temsili yerine projenin **HQRA0001** kademeli
paketleri kullanıldı. Blok 2'ye giren normalize vektörler [önceki iki tam
HQKA istemcisinden](MISTRAL_K_FFN_GRAPH.md): iki ayrı geçmiş, yedişer gerçek
decode konumu. Bu, uçtan uca HQRA üretimi değil, aynı gerçek girdide kontrollü
projeksiyon karşılaştırmasıdır.

GPU 0 RTX 4090, WSL2/ext4, sürücü 610.88, Torch 2.7.1+cu126, TF32 kapalı.
Yoğun tanık hesabında 14 vektör birlikte yürüdü; hız saati alınmadı.
4 GiB host cgroup, sıfır swap. Süreç yalnız blok 2'nin gereken sekiz
aşama dosyasını, manifesti ve girdi kayıtlarını görebildi. Shard indirilmedi.

1. Gate W4 ile hesaplandı. Her token için SiLU(gate)² toplamı en yüksek
   **28/112** çıkış şeridi seçildi (eşitlikte küçük şerit). Seçimler up ve
   down dosyaları açılmadan kayda yazıldı.
2. Her yerde W4 up ile her yerde W6 up arasındaki gated-FFN hata enerjisi
   şerit şerit hesaplandı. Aday yalnız seçtiklerinde W6 kullanır. Down W6
   her kolda aynı. Karşılaştırmalar: her dördüncü şerit, öteki geçmişte
   hatası en yüksek aynı 28 sabit şerit ve mevcut tokenın hatasını bilen oracle.
3. Ölçüt her geçmişte ayrı: gizli hata enerjisinin ≥%50'sini geri al,
   eşit baytlı statikten ≥10 yüzde puan daha iyi ol; down çıkış hatasını ≥%30
   azalt ve orada da statiği geç. Referans tek blokta tam W6 up'tır,
   BF16 veya dil kalite hedefi değil.

| %25 refinement bütçesinde kazanılan | Kendi geçmişi | Ortak geçmiş |
|---|---:|---:|
| Gizli hata: sabit / gate seçimi / oracle | %25,44 / **%32,84** / %37,52 | %25,55 / **%34,57** / %38,95 |
| Down çıkışı: sabit / gate seçimi | %25,16 / **%32,25** | %26,72 / **%35,28** |

Oracle, **gizli** hata için mevcut gruplamayla mümkün en iyi seçimi verir,
down için genel optimum değildir. İki durumda da %50'nin altında. Bu,
aynı şeritlerde seçici eşiği ayarlayarak geçilebilecek bir fark değil.
28 hizalı stage-2 paketi mantıksal olarak 3.784.704 B, 112 paket 15.138.816 B.
Tanık tüm gate/up/down girdileri için gerçekten **122.880.000 B** çerçeve
okudu; kısmi fiziksel SSD trafiği, H2D kazancı veya token gecikmesi **ölçülmedi**.

**Sonraki deney:** Bağımsız kalibrasyon metninde, birlikte etkinleşen ara
kanalları aynı 128 satırlık pakete koyan tek bir sıra öğren. Yeni iki metin
kümesini ve eşit-baytlı statik kontrolü önceden sabitle. Gate/up satırlarını
birlikte sırala; down öncesi aktivasyonun eski sırasını geri getir. Böylece
down'ın 128 sütunluk kuantizasyon ölçeklerini değiştirip kalite kazancı icat
etme. Tam önek eşliğini kontrol et; sıra haritasının baytını ve geri sıralama
maliyetini say. Önce blok kalitesi, geçerse gerçek seçili paket okuması ve
tam model NLL/gecikmesi. Mevcut 14 konumu yeni holdout diye kullanma.

WSL `$r/qgate.7HeBrm`; paket manifesti ve girdi özetleri çalıştırıcıda sabit.
Çıktı dizini yeni olmalıdır. Bağımsız tekrar:

```sh
PYTHONPATH=src:scripts python scripts/q_gate_stripes.py measure "$a/packs" "$ff" "$lib" "$study/tmp/gate" \
  > "$study/result.json"
PYTHONPATH=src:scripts python scripts/q_gate_stripes.py audit build/qgate-7HeBrm \
  a335363049cd3045dbc25127b9da1cf080dfa60a973761628296b1c224fc66a5
```

Mac ve WSL denetim SHA-256:
`f68e854c4d8625c357d90a92b50fede88324fe5c67fd9a045fdafaf7fa12aaf2`.
Bu çalışma turunun sonunda WSL'de 859/859 Python testi geçti; Mac'te 835
geçti, 24 platform atlaması. Mac native CTest: 13 geçti, 20 platform atlaması.
