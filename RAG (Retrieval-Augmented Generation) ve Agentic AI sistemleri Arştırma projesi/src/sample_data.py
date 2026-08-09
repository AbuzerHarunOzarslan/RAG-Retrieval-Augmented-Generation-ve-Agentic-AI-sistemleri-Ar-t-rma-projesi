"""
sample_data.py — Deneyler için kullanılan örnek bilgi tabanları.
Lewis et al. (2020) makalesindeki benchmark testlerini simüle etmek için
gerçek dünya bilgilerinden oluşan küçük veri setleri.
İçerik:
  - Türkiye ve dünya bilgisi (tarih, coğrafya, bilim)
  - Eski vs yeni bilgi kaynakları (Index Hot-Swap deneyi için)
  - Soru-cevap çiftleri (doğruluk ölçümü için)
"""
# ============================================================
# 1) ANA BİLGİ TABANI — Farklı konulardan paragraflar
#    (Wikipedia benzeri, Open-Domain QA için)
# ============================================================
KNOWLEDGE_BASE = [
    # --- TARİH ---
    {
        "id": "tarih_001",
        "title": "İstanbul'un Fethi",
        "content": (
            "İstanbul'un fethi, 29 Mayıs 1453'te Osmanlı Sultanı II. Mehmed (Fatih Sultan Mehmed) "
            "tarafından gerçekleştirilmiştir. Bu olay, Doğu Roma İmparatorluğu'nun (Bizans) "
            "sona ermesine ve Orta Çağ'ın kapanmasına yol açmıştır. Fetih sırasında devasa "
            "toplar kullanılmış ve gemiler karadan yürütülerek Haliç'e indirilmiştir. "
            "İstanbul'un fethi, dünya tarihinin en önemli dönüm noktalarından biri kabul edilir."
        ),
        "category": "tarih"
    },
    {
        "id": "tarih_002",
        "title": "Cumhuriyetin İlanı",
        "content": (
            "Türkiye Cumhuriyeti, 29 Ekim 1923'te Mustafa Kemal Atatürk önderliğinde ilan edilmiştir. "
            "Bu tarih, Osmanlı İmparatorluğu'ndan modern, laik bir ulus-devlete geçişi simgeler. "
            "Atatürk, cumhuriyetin ilk cumhurbaşkanı olmuş ve kapsamlı reformlar gerçekleştirmiştir. "
            "Harf devrimi, takvim değişikliği, kadın hakları gibi devrimler bu dönemde yapılmıştır."
        ),
        "category": "tarih"
    },
    # --- BİLİM ---
    {
        "id": "bilim_001",
        "title": "DNA'nın Yapısı",
        "content": (
            "DNA (Deoksiribonükleik Asit), tüm canlıların genetik bilgisini taşıyan moleküldür. "
            "1953 yılında James Watson ve Francis Crick tarafından çift sarmal yapısı keşfedilmiştir. "
            "DNA, dört farklı nükleotid bazından oluşur: Adenin (A), Timin (T), Guanin (G) ve Sitozin (C). "
            "A her zaman T ile, G her zaman C ile eşleşir. Bu yapı, genetik bilginin kopyalanmasını sağlar."
        ),
        "category": "bilim"
    },
    {
        "id": "bilim_002",
        "title": "Yapay Sinir Ağları",
        "content": (
            "Yapay sinir ağları (YSA), insan beyninin çalışma prensibinden esinlenilmiş hesaplama modelleridir. "
            "İlk yapay sinir ağı modeli 'Perceptron', 1958 yılında Frank Rosenblatt tarafından geliştirilmiştir. "
            "Modern derin öğrenme ağları milyarlarca parametre içerebilir. Transformer mimarisi, 2017 yılında "
            "'Attention Is All You Need' makalesi ile tanıtılmış ve GPT, BERT gibi modellerin temelini oluşturmuştur."
        ),
        "category": "bilim"
    },
    {
        "id": "bilim_003",
        "title": "Kara Delikler",
        "content": (
            "Kara delikler, kütle çekimi o kadar güçlü olan göksel cisimlerdir ki ışık bile onlardan kaçamaz. "
            "Albert Einstein'ın Genel Görelilik Teorisi (1915) kara deliklerin varlığını öngörmüştür. "
            "İlk kara delik fotoğrafı, Event Horizon Telescope projesi tarafından 2019 yılında çekilmiştir. "
            "Bu fotoğraf, M87 galaksisinin merkezindeki süper kütleli kara deliği göstermektedir."
        ),
        "category": "bilim"
    },
    # --- COĞRAFYA ---
    {
        "id": "cografya_001",
        "title": "Kapadokya",
        "content": (
            "Kapadokya, Türkiye'nin Orta Anadolu Bölgesi'nde bulunan benzersiz jeolojik yapılara sahip "
            "bir bölgedir. Peri bacaları, milyonlarca yıl önce volkanik tüfün erozyon ile şekillenmesiyle "
            "oluşmuştur. Bölge, UNESCO Dünya Mirası Listesi'ndedir. Yeraltı şehirleri (Derinkuyu, Kaymaklı) "
            "ve kaya kiliseleri (Göreme Açık Hava Müzesi) ile ünlüdür. Sıcak hava balonu turları popülerdir."
        ),
        "category": "cografya"
    },
    {
        "id": "cografya_002",
        "title": "Amazon Yağmur Ormanları",
        "content": (
            "Amazon yağmur ormanları, dünyanın en büyük tropikal ormanıdır ve Güney Amerika'nın "
            "9 ülkesine yayılır. Yaklaşık 5.5 milyon km² alan kaplar. Dünyanın oksijen üretiminin "
            "önemli bir kısmını sağlar ve 'Dünyanın Akciğeri' olarak anılır. 10 milyonun üzerinde "
            "tür barındırdığı tahmin edilen Amazon, biyoçeşitlilik açısından en zengin ekosistemdir."
        ),
        "category": "cografya"
    },
    # --- TEKNOLOJİ ---
    {
        "id": "teknoloji_001",
        "title": "RAG Sistemleri",
        "content": (
            "Retrieval-Augmented Generation (RAG), 2020 yılında Facebook AI Research ekibinden "
            "Patrick Lewis ve arkadaşları tarafından önerilmiştir. RAG, büyük dil modellerinin "
            "parametrik hafızasını, dış kaynaklardan (vektör veritabanları) çağrılan bilgilerle "
            "birleştiren hibrit bir yaklaşımdır. Bu sayede modelin bilgisi güncellenebilir, "
            "halüsinasyon azalır ve cevapların kaynağı gösterilebilir."
        ),
        "category": "teknoloji"
    },
    {
        "id": "teknoloji_002",
        "title": "Blockchain Teknolojisi",
        "content": (
            "Blockchain, dağıtık ve değiştirilemez bir dijital defter teknolojisidir. "
            "İlk olarak 2008 yılında Satoshi Nakamoto takma adıyla yayınlanan bir makale ile tanıtılmıştır. "
            "Bitcoin, blockchain teknolojisinin ilk uygulamasıdır. Her blok, önceki bloğun kriptografik "
            "özetini (hash) içerir, bu da zincirin değiştirilmesini pratik olarak imkânsız kılar."
        ),
        "category": "teknoloji"
    },
    {
        "id": "teknoloji_003",
        "title": "Kuantum Bilgisayarlar",
        "content": (
            "Kuantum bilgisayarlar, klasik bilgisayarlardan farklı olarak kuantum mekaniği prensiplerini "
            "kullanır. Klasik bilgisayarlar 'bit' (0 veya 1) kullanırken, kuantum bilgisayarlar 'kübit' "
            "kullanır; kübitler süperpozisyon sayesinde aynı anda hem 0 hem 1 olabilir. Google'ın Sycamore "
            "işlemcisi, 2019 yılında 'kuantum üstünlüğü' iddiasıyla 53 kübit ile klasik süper bilgisayarların "
            "10.000 yılda çözeceği bir problemi 200 saniyede çözmüştür."
        ),
        "category": "teknoloji"
    },
]
# ============================================================
# 2) INDEX HOT-SWAP — Eski vs Yeni Bilgi Kaynakları
#    (Lewis et al. 2020 - Tablo 5 benzeri)
# ============================================================
KNOWLEDGE_OLD = [
    {
        "id": "lider_tr_old",
        "title": "Türkiye Cumhurbaşkanı (2014)",
        "content": "Türkiye'nin 11. Cumhurbaşkanı Abdullah Gül'dür. 2007-2014 yılları arasında görev yapmıştır."
    },
    {
        "id": "lider_us_old",
        "title": "ABD Başkanı (2016)",
        "content": "Amerika Birleşik Devletleri'nin 44. Başkanı Barack Obama'dır. 2009-2017 yılları arasında görev yapmıştır."
    },
    {
        "id": "lider_uk_old",
        "title": "İngiltere Başbakanı (2016)",
        "content": "Birleşik Krallık'ın Başbakanı David Cameron'dır. 2010-2016 yılları arasında görev yapmıştır."
    },
    {
        "id": "sampiyonlar_old",
        "title": "Şampiyonlar Ligi Galibi (2020)",
        "content": "2019-2020 UEFA Şampiyonlar Ligi'ni Bayern München kazanmıştır. Final, Lizbon'da oynandı."
    },
    {
        "id": "nobel_old",
        "title": "Nobel Fizik Ödülü (2019)",
        "content": "2019 Nobel Fizik Ödülü, James Peebles (kozmoloji katkıları) ile Michel Mayor ve Didier Queloz'a (güneş benzeri yıldız etrafında ötegezegen keşfi) verildi."
    },
]
KNOWLEDGE_NEW = [
    {
        "id": "lider_tr_new",
        "title": "Türkiye Cumhurbaşkanı (2024)",
        "content": "Türkiye'nin Cumhurbaşkanı Recep Tayyip Erdoğan'dır. 2014'ten bu yana görev yapmaktadır. 2023 seçimlerini kazanarak görevine devam etmiştir."
    },
    {
        "id": "lider_us_new",
        "title": "ABD Başkanı (2024)",
        "content": "Amerika Birleşik Devletleri'nin 47. Başkanı Donald Trump'tır. 2025 yılında ikinci kez göreve başlamıştır."
    },
    {
        "id": "lider_uk_new",
        "title": "İngiltere Başbakanı (2024)",
        "content": "Birleşik Krallık'ın Başbakanı Keir Starmer'dır. Temmuz 2024'te İşçi Partisi'nin seçim zaferinin ardından göreve gelmiştir."
    },
    {
        "id": "sampiyonlar_new",
        "title": "Şampiyonlar Ligi Galibi (2024)",
        "content": "2023-2024 UEFA Şampiyonlar Ligi'ni Real Madrid kazanmıştır. Final, Londra Wembley Stadyumu'nda oynandı."
    },
    {
        "id": "nobel_new",
        "title": "Nobel Fizik Ödülü (2024)",
        "content": "2024 Nobel Fizik Ödülü, yapay sinir ağlarının temellerini atan John Hopfield ve Geoffrey Hinton'a verildi. Bu ödül, yapay zekâ ve makine öğrenmesinin fizik bilimine katkılarını tanımıştır."
    },
]
# ============================================================
# 3) SORU-CEVAP ÇİFTLERİ — Doğruluk ölçümü için
#    (Natural Questions / TriviaQA benzeri)
# ============================================================
QA_PAIRS = [
    {
        "question": "İstanbul'u kim fethetti?",
        "correct_answer": "Fatih Sultan Mehmed (II. Mehmed)",
        "relevant_doc_id": "tarih_001",
        "category": "tarih"
    },
    {
        "question": "Türkiye Cumhuriyeti ne zaman ilan edildi?",
        "correct_answer": "29 Ekim 1923",
        "relevant_doc_id": "tarih_002",
        "category": "tarih"
    },
    {
        "question": "DNA'nın çift sarmal yapısını kim keşfetti?",
        "correct_answer": "James Watson ve Francis Crick",
        "relevant_doc_id": "bilim_001",
        "category": "bilim"
    },
    {
        "question": "Transformer mimarisi hangi yıl tanıtıldı?",
        "correct_answer": "2017",
        "relevant_doc_id": "bilim_002",
        "category": "bilim"
    },
    {
        "question": "İlk kara delik fotoğrafı hangi yıl çekildi?",
        "correct_answer": "2019",
        "relevant_doc_id": "bilim_003",
        "category": "bilim"
    },
    {
        "question": "Kapadokya'daki peri bacaları nasıl oluşmuştur?",
        "correct_answer": "Volkanik tüfün erozyon ile şekillenmesiyle",
        "relevant_doc_id": "cografya_001",
        "category": "cografya"
    },
    {
        "question": "Amazon yağmur ormanları kaç km² alan kaplar?",
        "correct_answer": "Yaklaşık 5.5 milyon km²",
        "relevant_doc_id": "cografya_002",
        "category": "cografya"
    },
    {
        "question": "RAG yaklaşımını kim önerdi?",
        "correct_answer": "Patrick Lewis ve arkadaşları (Facebook AI Research)",
        "relevant_doc_id": "teknoloji_001",
        "category": "teknoloji"
    },
    {
        "question": "Bitcoin'in temelindeki teknoloji nedir?",
        "correct_answer": "Blockchain",
        "relevant_doc_id": "teknoloji_002",
        "category": "teknoloji"
    },
    {
        "question": "Google'ın kuantum üstünlüğü iddiası kaç kübit ile yapıldı?",
        "correct_answer": "53 kübit",
        "relevant_doc_id": "teknoloji_003",
        "category": "teknoloji"
    },
]
# ============================================================
# 4) INDEX HOT-SWAP SORU-CEVAP ÇİFTLERİ
# ============================================================
HOTSWAP_QA = [
    {
        "question": "Türkiye'nin Cumhurbaşkanı kimdir?",
        "old_answer": "Abdullah Gül",
        "new_answer": "Recep Tayyip Erdoğan",
    },
    {
        "question": "ABD Başkanı kimdir?",
        "old_answer": "Barack Obama",
        "new_answer": "Donald Trump",
    },
    {
        "question": "İngiltere Başbakanı kimdir?",
        "old_answer": "David Cameron",
        "new_answer": "Keir Starmer",
    },
    {
        "question": "Son Şampiyonlar Ligi'ni kim kazandı?",
        "old_answer": "Bayern München",
        "new_answer": "Real Madrid",
    },
    {
        "question": "Son Nobel Fizik Ödülü kime verildi?",
        "old_answer": "James Peebles, Michel Mayor, Didier Queloz",
        "new_answer": "John Hopfield ve Geoffrey Hinton",
    },
]
