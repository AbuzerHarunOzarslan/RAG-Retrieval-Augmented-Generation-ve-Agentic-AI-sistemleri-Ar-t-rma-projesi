"""
   DENEY 2: Chunking (Parçalama) Stratejileri Karşılaştırması        
   Referans: Gao et al. (2023) — RAG Survey, Bölüm 3.1              
   Bu deney, farklı metin parçalama stratejilerinin retrieval          
   kalitesini nasıl etkilediğini gösterir.                            
   Karşılaştırılan Stratejiler:                                        
   1. Fixed-Size Chunking: Sabit karakter sayısıyla bölme             
   2. Recursive Character Splitting: Hiyerarşik bölme                
   3. Semantic Chunking: Anlam tabanlı bölme                          
   4. Sentence-based Chunking: Cümle tabanlı bölme                   
Çalıştırmak için:
    python src/02_chunking_strategies.py
"""
import sys
import re
import time
import numpy as np
from pathlib import Path
from collections import defaultdict
sys.path.insert(0, str(Path(__file__).parent))
from config import get_embeddings, print_banner, print_section
# ============================================================
# UZUN METİN — Chunking testleri için
# (Farklı stratejilerin etkisini görmek için yeterince uzun bir metin)
# ============================================================
LONG_DOCUMENT = """
Yapay Zeka ve Makine Öğrenmesinin Tarihçesi
Yapay zeka (YZ) kavramı, ilk olarak 1956 yılında Dartmouth Konferansı'nda resmi olarak ortaya atılmıştır. John McCarthy, Marvin Minsky, Nathaniel Rochester ve Claude Shannon tarafından düzenlenen bu konferans, yapay zeka araştırmalarının başlangıç noktası kabul edilir. Konferansta, makinelerin insan gibi düşünebileceği hipotezi tartışılmıştır.
1950'lerde Alan Turing, "Computing Machinery and Intelligence" başlıklı makalesinde meşhur "Turing Testi"ni önermiştir. Bu test, bir makinenin insan zekasına sahip olup olmadığını değerlendirmek için tasarlanmıştır. Eğer bir makine, bir insanı kendisinin de insan olduğuna ikna edebiliyorsa, o makine "zeki" kabul edilebilir.
İlk yapay sinir ağı modeli olan Perceptron, 1958 yılında Frank Rosenblatt tarafından geliştirilmiştir. Perceptron, basit sınıflandırma görevlerini yerine getirebiliyordu. Ancak 1969 yılında Marvin Minsky ve Seymour Papert, Perceptron'un XOR problemi gibi doğrusal olmayan problemleri çözemediğini göstermiş ve bu durum yapay zeka araştırmalarında ilk "kış" dönemini başlatmıştır.
1980'lerde uzman sistemler (expert systems) popülerleşmiştir. Bu sistemler, belirli alanlardaki insan uzmanlığını kural tabanlı bir şekilde kodlayan programlardı. MYCIN (tıbbi teşhis), DENDRAL (kimyasal analiz) gibi sistemler başarılı sonuçlar vermiştir. Ancak bu sistemlerin bakımı zor ve pahalıydı, bu da ikinci yapay zeka kışına yol açmıştır.
Geri yayılım (backpropagation) algoritmasının 1986 yılında Rumelhart, Hinton ve Williams tarafından popülerleştirilmesi, çok katmanlı sinir ağlarının eğitilmesini mümkün kılmıştır. Bu buluş, derin öğrenme devriminin temellerini atmıştır.
2012 yılında, AlexNet adlı derin öğrenme modeli, ImageNet yarışmasında dramatik bir farkla birinci olmuş ve derin öğrenme çağını başlatmıştır. Alex Krizhevsky, Ilya Sutskever ve Geoffrey Hinton tarafından geliştirilen bu model, GPU'ların eğitim için kullanılmasını da yaygınlaştırmıştır.
2017 yılında, Google'ın araştırmacıları "Attention Is All You Need" başlıklı makaleyi yayınlamıştır. Bu makalede tanıtılan Transformer mimarisi, doğal dil işleme alanında devrim yaratmıştır. Transformer, önceki RNN ve LSTM modellerinin aksine, tüm girdiyi paralel olarak işleyebilir ve "öz-dikkat" (self-attention) mekanizması sayesinde uzun mesafeli bağımlılıkları yakalayabilir.
2018 yılında OpenAI, GPT-1 (Generative Pre-trained Transformer) modelini yayınlamıştır. Bu model, büyük miktarda etiketlenmemiş metin üzerinde ön-eğitim yapıp, daha sonra belirli görevler için ince ayar yapma yaklaşımını benimsemiştir. Aynı yıl Google, BERT (Bidirectional Encoder Representations from Transformers) modelini tanıtmıştır. BERT, çift yönlü bağlam anlama yeteneğiyle NLP benchmark'larında çığır açmıştır.
2020 yılında GPT-3, 175 milyar parametre ile yayınlanmış ve "few-shot learning" (az örnekle öğrenme) yetenekleriyle dikkat çekmiştir. Aynı yıl, Facebook AI Research ekibinden Patrick Lewis ve arkadaşları, RAG (Retrieval-Augmented Generation) yaklaşımını önermiştir. RAG, modelin parametrik hafızasını dış bilgi kaynaklarıyla birleştirerek halüsinasyonu azaltmayı ve bilgi güncellemeyi kolaylaştırmayı amaçlamıştır.
2022 yılında ChatGPT'nin piyasaya sürülmesi, yapay zekanın geniş kitleler tarafından benimsenmesinde bir dönüm noktası olmuştur. ChatGPT, GPT-3.5 modelini RLHF (Reinforcement Learning from Human Feedback) ile ince ayar yaparak insan talimatlarını daha iyi takip etmeyi öğrenmiştir.
2023 ve sonrasında, GPT-4, Gemini, Claude ve Llama gibi modeller, çok modlu (multimodal) yetenekler, uzun bağlam pencereleri ve geliştirilmiş akıl yürütme kapasitesiyle yapay zeka alanını ileri taşımaya devam etmektedir. Agentic AI (ajantik yapay zeka) kavramı, bu modellerin araç kullanma, planlama ve otonom karar verme yetenekleriyle yeni bir paradigma oluşturmuştur.
"""
# Chunking sonuçlarını test etmek için sorular
CHUNKING_TEST_QUERIES = [
    {
        "query": "Turing Testi nedir ve kim önermiştir?",
        "expected_content": "Alan Turing",
    },
    {
        "query": "Transformer mimarisi ne zaman tanıtıldı?",
        "expected_content": "2017",
    },
    {
        "query": "RAG yaklaşımını kim önerdi?",
        "expected_content": "Patrick Lewis",
    },
    {
        "query": "Perceptron'un sınırlamaları nelerdi?",
        "expected_content": "XOR problemi",
    },
    {
        "query": "Backpropagation algoritmasını kim popülerleştirdi?",
        "expected_content": "Rumelhart, Hinton ve Williams",
    },
]
# ============================================================
# CHUNKING STRATEJİLERİ
# ============================================================
def fixed_size_chunking(text, chunk_size=200, overlap=50):
    """
    Strateji 1: Sabit Boyutlu Parçalama
    En basit yöntem. Metni sabit karakter sayısıyla böleler.
    Kelime sınırlarına dikkat etmez, cümle ortasından kesebilir.
    Args:
        text: Bölünecek metin
        chunk_size: Her parça kaç karakter olacak
        overlap: Parçalar arası örtüşme (bağlamı korumak için)
    """
    chunks = []
    start = 0
    text = text.strip()
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        if chunk.strip():
            chunks.append({
                "text": chunk.strip(),
                "strategy": "fixed_size",
                "chunk_id": len(chunks),
                "char_start": start,
                "char_end": min(end, len(text)),
            })
        start += chunk_size - overlap
    return chunks
def recursive_character_splitting(text, chunk_size=300, separators=None):
    """
    Strateji 2: Özyinelemeli Karakter Bölme (LangChain RecursiveCharacterTextSplitter benzeri)
    Hiyerarşik bölücüler kullanır:
    1. Önce paragraf sınırlarından (\\n\\n) böl
    2. Eğer parça hâlâ büyükse, satır sonu (\\n) ile böl
    3. Hâlâ büyükse, cümle sonu (. ) ile böl
    4. Son çare: boşluk ile böl
    Bu yöntem, anlamlı bölme noktalarını korumaya çalışır.
    """
    if separators is None:
        separators = ["\n\n", "\n", ". ", " "]
    chunks = []
    def _split(text, sep_idx=0):
        if len(text) <= chunk_size:
            if text.strip():
                chunks.append({
                    "text": text.strip(),
                    "strategy": "recursive",
                    "chunk_id": len(chunks),
                })
            return
        if sep_idx >= len(separators):
            # Son çare: kaba kesim
            chunks.append({
                "text": text[:chunk_size].strip(),
                "strategy": "recursive",
                "chunk_id": len(chunks),
            })
            if text[chunk_size:].strip():
                _split(text[chunk_size:], 0)
            return
        sep = separators[sep_idx]
        parts = text.split(sep)
        if len(parts) <= 1:
            _split(text, sep_idx + 1)
            return
        current = ""
        for part in parts:
            candidate = current + sep + part if current else part
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current.strip():
                    chunks.append({
                        "text": current.strip(),
                        "strategy": "recursive",
                        "chunk_id": len(chunks),
                    })
                if len(part) > chunk_size:
                    _split(part, sep_idx + 1)
                    current = ""
                else:
                    current = part
        if current.strip():
            chunks.append({
                "text": current.strip(),
                "strategy": "recursive",
                "chunk_id": len(chunks),
            })
    _split(text)
    return chunks
def sentence_based_chunking(text, sentences_per_chunk=3, overlap_sentences=1):
    """
    Strateji 3: Cümle Tabanlı Parçalama
    Metni cümlelere ayırıp, belirli sayıda cümleyi bir parça yapar.
    Bağlamı korumak için cümleler arası örtüşme kullanır.
    """
    # Cümlelere ayır (Türkçe uyumlu)
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = [s.strip() for s in sentences if s.strip()]
    chunks = []
    i = 0
    while i < len(sentences):
        end = min(i + sentences_per_chunk, len(sentences))
        chunk_text = " ".join(sentences[i:end])
        if chunk_text.strip():
            chunks.append({
                "text": chunk_text.strip(),
                "strategy": "sentence",
                "chunk_id": len(chunks),
                "sentence_range": f"{i}-{end-1}",
            })
        i += sentences_per_chunk - overlap_sentences
    return chunks
def semantic_chunking(text, embed_model, similarity_threshold=0.5):
    """
    Strateji 4: Semantik (Anlam Tabanlı) Parçalama
    Cümleleri embedding'e çevirip, ardışık cümlelerin benzerliğini ölçer.
    Benzerlik belirli bir eşiğin altına düştüğünde yeni bir parça başlatır.
    Bu, konu değişikliklerinde doğal bölme noktaları oluşturur.
    Gao et al. (2023) survey makalesinde "Semantic Chunking" olarak geçer.
    """
    # Cümlelere ayır
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = [s.strip() for s in sentences if s.strip() and len(s.strip()) > 10]
    if len(sentences) < 2:
        return [{"text": text.strip(), "strategy": "semantic", "chunk_id": 0}]
    # Her cümlenin embedding'ini hesapla
    embeddings = embed_model.encode(sentences, show_progress_bar=False)
    # Ardışık cümlelerin benzerliğini hesapla
    chunks = []
    current_chunk_sentences = [sentences[0]]
    for i in range(1, len(sentences)):
        sim = float(np.dot(embeddings[i-1], embeddings[i]) / 
                    (np.linalg.norm(embeddings[i-1]) * np.linalg.norm(embeddings[i])))
        if sim < similarity_threshold:
            # Konu değişti → yeni parça başlat
            chunks.append({
                "text": " ".join(current_chunk_sentences),
                "strategy": "semantic",
                "chunk_id": len(chunks),
                "break_similarity": sim,
            })
            current_chunk_sentences = [sentences[i]]
        else:
            current_chunk_sentences.append(sentences[i])
    # Son parçayı ekle
    if current_chunk_sentences:
        chunks.append({
            "text": " ".join(current_chunk_sentences),
            "strategy": "semantic",
            "chunk_id": len(chunks),
        })
    return chunks
def cosine_similarity(a, b):
    """İki vektör arasındaki kosinüs benzerliği."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
def evaluate_chunking_strategy(chunks, queries, embed_model, strategy_name):
    """
    Bir chunking stratejisinin retrieval kalitesini ölçer.
    Her sorgu için en alakalı parçayı getirir ve beklenen içeriğin
    o parçada olup olmadığını kontrol eder.
    """
    # Chunk embedding'lerini hesapla
    chunk_texts = [c["text"] for c in chunks]
    chunk_embeddings = embed_model.encode(chunk_texts, show_progress_bar=False)
    results = []
    hits = 0
    for q in queries:
        query_emb = embed_model.encode([q["query"]])[0]
        # En benzer parçayı bul
        best_sim = -1
        best_idx = 0
        for i, c_emb in enumerate(chunk_embeddings):
            sim = cosine_similarity(query_emb, c_emb)
            if sim > best_sim:
                best_sim = sim
                best_idx = i
        best_chunk = chunks[best_idx]
        contains_answer = q["expected_content"].lower() in best_chunk["text"].lower()
        if contains_answer:
            hits += 1
        results.append({
            "query": q["query"],
            "best_similarity": best_sim,
            "contains_answer": contains_answer,
            "chunk_preview": best_chunk["text"][:80] + "...",
        })
    accuracy = hits / len(queries) if queries else 0
    return {
        "strategy": strategy_name,
        "num_chunks": len(chunks),
        "avg_chunk_size": sum(len(c["text"]) for c in chunks) / len(chunks) if chunks else 0,
        "accuracy": accuracy,
        "hits": hits,
        "total": len(queries),
        "details": results,
    }
def run_experiment():
    """Ana deney fonksiyonu."""
    print_banner("DENEY 2: Chunking Stratejileri Karşılaştırması")
    print("📖 Referans: Gao et al. (2023) — 'RAG for LLMs: A Survey'")
    print("   Bölüm 3.1: Indexing Optimization — Chunking Strategy\n")
    # ─── Embedding modeli yükle ───
    print_section("Adım 1: Embedding Modeli Yükleniyor")
    embed_model = get_embeddings()
    if embed_model is None:
        print("❌ Embedding modeli yüklenemedi.")
        return
    # ─── Her stratejiyi uygula ───
    print_section("Adım 2: Chunking Stratejileri Uygulanıyor")
    strategies = {}
    # 1) Fixed-Size
    print("  🔧 Strateji 1: Fixed-Size Chunking (200 karakter, 50 örtüşme)")
    strategies["Fixed-Size (200)"] = fixed_size_chunking(LONG_DOCUMENT, chunk_size=200, overlap=50)
    print(f"     → {len(strategies['Fixed-Size (200)'])} parça oluşturuldu\n")
    # 2) Recursive
    print("  🔧 Strateji 2: Recursive Character Splitting (300 karakter)")
    strategies["Recursive (300)"] = recursive_character_splitting(LONG_DOCUMENT, chunk_size=300)
    print(f"     → {len(strategies['Recursive (300)'])} parça oluşturuldu\n")
    # 3) Sentence-based
    print("  🔧 Strateji 3: Sentence-Based Chunking (3 cümle, 1 örtüşme)")
    strategies["Sentence (3)"] = sentence_based_chunking(LONG_DOCUMENT, sentences_per_chunk=3, overlap_sentences=1)
    print(f"     → {len(strategies['Sentence (3)'])} parça oluşturuldu\n")
    # 4) Semantic
    print("  🔧 Strateji 4: Semantic Chunking (benzerlik eşiği: 0.5)")
    strategies["Semantic (0.5)"] = semantic_chunking(LONG_DOCUMENT, embed_model, similarity_threshold=0.5)
    print(f"     → {len(strategies['Semantic (0.5)'])} parça oluşturuldu\n")
    # ─── Her stratejinin parçalarını göster ───
    print_section("Adım 3: Parça Örnekleri")
    for name, chunks in strategies.items():
        print(f"\n  📋 {name}:")
        print(f"     Toplam parça: {len(chunks)}")
        avg_size = sum(len(c["text"]) for c in chunks) / len(chunks) if chunks else 0
        print(f"     Ortalama parça boyutu: {avg_size:.0f} karakter")
        if chunks:
            print(f"     İlk parça önizleme: \"{chunks[0]['text'][:100]}...\"")
    # ─── Retrieval kalitesini ölç ───
    print_section("Adım 4: Retrieval Kalitesi Karşılaştırması")
    all_results = []
    for name, chunks in strategies.items():
        result = evaluate_chunking_strategy(chunks, CHUNKING_TEST_QUERIES, embed_model, name)
        all_results.append(result)
    # Sonuç tablosu
    print("  ┌─────────────────────┬────────┬─────────────┬──────────────┬───────────┐")
    print("  │ Strateji            │ Parça  │ Ort. Boyut  │ Doğruluk     │ Hit/Total │")
    print("  ├─────────────────────┼────────┼─────────────┼──────────────┼───────────┤")
    for r in all_results:
        print(f"  │ {r['strategy']:<19} │ {r['num_chunks']:>6} │ {r['avg_chunk_size']:>8.0f} kr │ {r['accuracy']:>10.1%}  │ {r['hits']}/{r['total']}       │")
    print("  └─────────────────────┴────────┴─────────────┴──────────────┴───────────┘")
    # En iyi strateji
    best = max(all_results, key=lambda x: (x["accuracy"], -x["num_chunks"]))
    print(f"\n  🏆 En İyi Strateji: {best['strategy']} (Doğruluk: {best['accuracy']:.1%})")
    # ─── Detaylı sorgu sonuçları ───
    print_section("Adım 5: Detaylı Sorgu Sonuçları (En İyi Strateji)")
    for detail in best["details"]:
        status = "✅" if detail["contains_answer"] else "❌"
        print(f"  {status} Soru: {detail['query']}")
        print(f"     Benzerlik: {detail['best_similarity']:.4f}")
        print(f"     Getirilen: \"{detail['chunk_preview']}\"")
        print()
    # ─── Öğrenilen dersler ───
    print_section("Adım 6: Sonuç ve Öğrenilen Dersler")
    print("  📌 Chunking stratejisi seçimi, RAG performansını doğrudan etkiler.")
    print()
    print("  • Fixed-Size: Basit ama cümle/paragraf sınırlarını görmezden gelir.")
    print("    → Hızlı prototipleme için uygundur ama üretim için önerilmez.")
    print()
    print("  • Recursive: Doğal bölme noktalarını korur (paragraf → cümle → kelime).")
    print("    → LangChain'in varsayılan stratejisidir, çoğu durumda iyi çalışır.")
    print()
    print("  • Sentence-Based: Cümle bütünlüğünü korur, örtüşme ile bağlam sağlar.")
    print("    → Soru-cevap sistemleri için önerilir.")
    print()
    print("  • Semantic: Konu değişikliklerinde doğal bölme yapar.")
    print("    → En sofistike yöntem ama hesaplama maliyeti yüksektir.")
    print(f"\n{'=' * 70}")
    print("  ✅ Deney 2 tamamlandı!")
    print(f"{'=' * 70}\n")
if __name__ == "__main__":
    run_experiment()
