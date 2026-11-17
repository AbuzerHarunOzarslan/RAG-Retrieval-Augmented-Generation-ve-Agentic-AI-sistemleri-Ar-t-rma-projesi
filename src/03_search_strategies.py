"""
   DENEY 3: Dense vs Sparse vs Hybrid Search Karşılaştırması         
   Referans: Gao et al. (2023) — RAG Survey, Bölüm 3.2              
   Bu deney, farklı arama (retrieval) stratejilerinin performansını   
   karşılaştırır.                                                     
   Karşılaştırılan Stratejiler:                                        
   1. Sparse Search (BM25/TF-IDF): Klasik kelime eşleştirme          
   2. Dense Search (Embedding): Vektör benzerliği                     
   3. Hybrid Search: İkisinin birleşimi                               
Çalıştırmak için:
    python src/03_search_strategies.py
"""
import sys
import time
import numpy as np
from pathlib import Path
from collections import Counter
import math
import re
sys.path.insert(0, str(Path(__file__).parent))
from config import get_embeddings, print_banner, print_section
from sample_data import KNOWLEDGE_BASE, QA_PAIRS
# ============================================================
# SPARSE SEARCH: BM25 Implementasyonu
# ============================================================
class BM25:
    """
    BM25 (Best Matching 25) — Sparse Retrieval algoritması.
    Lewis et al. (2020) makalesinde DPR'nin (Dense) klasik sparse yöntemlerden
    (TF-IDF, BM25) üstün olduğu gösterilmiştir. Bu sınıf, BM25'i sıfırdan
    implement ederek farkı gösterir.
    BM25 Formülü:
    score(q, d) = Σ IDF(qi) * (tf(qi, d) * (k1 + 1)) / (tf(qi, d) + k1 * (1 - b + b * |d|/avgdl))
    Parametreler:
        k1: Terim frekansı doygunluk parametresi (varsayılan: 1.5)
        b: Doküman uzunluğu normalizasyon parametresi (varsayılan: 0.75)
    """
    def __init__(self, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.documents = []
        self.doc_lengths = []
        self.avgdl = 0
        self.doc_freqs = Counter()
        self.idf = {}
        self.doc_term_freqs = []
    def _tokenize(self, text):
        """Basit Türkçe tokenizasyon."""
        text = text.lower()
        # Noktalama işaretlerini kaldır
        text = re.sub(r'[^\w\s]', ' ', text)
        tokens = text.split()
        # Çok kısa kelimeleri filtrele
        return [t for t in tokens if len(t) > 1]
    def fit(self, documents):
        """Doküman koleksiyonunu indexle."""
        self.documents = documents
        n_docs = len(documents)
        # Her dokümanı tokenize et
        tokenized_docs = []
        for doc in documents:
            tokens = self._tokenize(doc["content"])
            tokenized_docs.append(tokens)
            self.doc_lengths.append(len(tokens))
        self.avgdl = sum(self.doc_lengths) / n_docs if n_docs > 0 else 0
        # Terim frekanslarını hesapla
        for tokens in tokenized_docs:
            tf = Counter(tokens)
            self.doc_term_freqs.append(tf)
            # Doküman frekansı (kaç dokümanda geçiyor)
            for term in set(tokens):
                self.doc_freqs[term] += 1
        # IDF hesapla
        for term, df in self.doc_freqs.items():
            self.idf[term] = math.log((n_docs - df + 0.5) / (df + 0.5) + 1)
    def search(self, query, top_k=3):
        """BM25 skoru ile en alakalı dokümanları getir."""
        query_tokens = self._tokenize(query)
        scores = []
        for i, doc in enumerate(self.documents):
            score = 0
            doc_len = self.doc_lengths[i]
            tf_dict = self.doc_term_freqs[i]
            for term in query_tokens:
                if term not in self.idf:
                    continue
                tf = tf_dict.get(term, 0)
                idf = self.idf[term]
                # BM25 formülü
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + self.b * doc_len / self.avgdl)
                score += idf * numerator / denominator
            scores.append((score, i))
        scores.sort(reverse=True)
        results = []
        for score, idx in scores[:top_k]:
            results.append({
                "document": self.documents[idx],
                "score": score,
                "rank": len(results) + 1,
                "method": "BM25 (Sparse)"
            })
        return results
# ============================================================
# DENSE SEARCH: Embedding-based Retrieval
# ============================================================
class DenseRetriever:
    """
    Dense Retrieval — Vektör benzerliği ile arama.
    Lewis et al. (2020) makalesindeki DPR (Dense Passage Retriever) bileşeninin
    basitleştirilmiş halidir. Dokümanları ve sorguları aynı vektör uzayına gömer
    ve kosinüs benzerliği ile en alakalı dokümanları bulur.
    """
    def __init__(self, embed_model):
        self.embed_model = embed_model
        self.documents = []
        self.doc_embeddings = None
    def fit(self, documents):
        """Dokümanları vektör uzayına göm."""
        self.documents = documents
        texts = [doc["content"] for doc in documents]
        self.doc_embeddings = self.embed_model.encode(texts, show_progress_bar=False)
    def search(self, query, top_k=3):
        """Kosinüs benzerliği ile en alakalı dokümanları getir."""
        query_emb = self.embed_model.encode([query])[0]
        similarities = []
        for i, doc_emb in enumerate(self.doc_embeddings):
            sim = float(np.dot(query_emb, doc_emb) / 
                       (np.linalg.norm(query_emb) * np.linalg.norm(doc_emb)))
            similarities.append((sim, i))
        similarities.sort(reverse=True)
        results = []
        for sim, idx in similarities[:top_k]:
            results.append({
                "document": self.documents[idx],
                "score": sim,
                "rank": len(results) + 1,
                "method": "Dense (Embedding)"
            })
        return results
# ============================================================
# HYBRID SEARCH: BM25 + Dense birleşimi
# ============================================================
class HybridRetriever:
    """
    Hybrid Search — Sparse + Dense arama birleşimi.
    Gao et al. (2023) survey makalesinde önerilen yaklaşım.
    BM25'in kelime eşleştirme gücünü, dense retrieval'ın semantik
    anlama yeteneğiyle birleştirir.
    Birleştirme formülü:
    hybrid_score = α * normalized_dense_score + (1 - α) * normalized_sparse_score
    α = 0.5 → Eşit ağırlık (varsayılan)
    α > 0.5 → Dense'e daha fazla ağırlık
    α < 0.5 → Sparse'a daha fazla ağırlık
    """
    def __init__(self, sparse_retriever, dense_retriever, alpha=0.5):
        self.sparse = sparse_retriever
        self.dense = dense_retriever
        self.alpha = alpha
    def _normalize_scores(self, results):
        """Skorları [0, 1] aralığına normalize et (min-max)."""
        if not results:
            return results
        scores = [r["score"] for r in results]
        min_s, max_s = min(scores), max(scores)
        range_s = max_s - min_s if max_s != min_s else 1
        for r in results:
            r["normalized_score"] = (r["score"] - min_s) / range_s
        return results
    def search(self, query, top_k=3):
        """Hybrid skoru ile en alakalı dokümanları getir."""
        # Her iki yöntemle de tüm dokümanları skorla
        n_docs = len(self.sparse.documents)
        sparse_results = self.sparse.search(query, top_k=n_docs)
        dense_results = self.dense.search(query, top_k=n_docs)
        sparse_results = self._normalize_scores(sparse_results)
        dense_results = self._normalize_scores(dense_results)
        # Doküman ID'lerine göre hybrid skor hesapla
        hybrid_scores = {}
        for r in sparse_results:
            doc_id = r["document"]["id"]
            hybrid_scores[doc_id] = {
                "document": r["document"],
                "sparse_score": r.get("normalized_score", 0),
                "dense_score": 0,
            }
        for r in dense_results:
            doc_id = r["document"]["id"]
            if doc_id in hybrid_scores:
                hybrid_scores[doc_id]["dense_score"] = r.get("normalized_score", 0)
            else:
                hybrid_scores[doc_id] = {
                    "document": r["document"],
                    "sparse_score": 0,
                    "dense_score": r.get("normalized_score", 0),
                }
        # Hybrid skor hesapla
        final_results = []
        for doc_id, data in hybrid_scores.items():
            hybrid_score = (
                self.alpha * data["dense_score"] + 
                (1 - self.alpha) * data["sparse_score"]
            )
            final_results.append({
                "document": data["document"],
                "score": hybrid_score,
                "sparse_score": data["sparse_score"],
                "dense_score": data["dense_score"],
                "method": f"Hybrid (α={self.alpha})"
            })
        final_results.sort(key=lambda x: x["score"], reverse=True)
        for i, r in enumerate(final_results[:top_k]):
            r["rank"] = i + 1
        return final_results[:top_k]
def evaluate_retriever(retriever, qa_pairs, method_name):
    """
    Bir retriever'ın performansını ölçer.
    Metrikler:
    - Hit@1: İlk sonuç doğru mu?
    - Hit@3: Doğru doküman ilk 3'te var mı?
    - MRR: Mean Reciprocal Rank
    - Ortalama arama süresi
    """
    hit_at_1 = 0
    hit_at_3 = 0
    reciprocal_ranks = []
    total_time = 0
    details = []
    for qa in qa_pairs:
        start = time.time()
        results = retriever.search(qa["question"], top_k=5)
        elapsed = time.time() - start
        total_time += elapsed
        found_rank = None
        for r in results:
            if r["document"]["id"] == qa["relevant_doc_id"]:
                found_rank = r["rank"]
                break
        if found_rank == 1:
            hit_at_1 += 1
        if found_rank is not None and found_rank <= 3:
            hit_at_3 += 1
        if found_rank is not None:
            reciprocal_ranks.append(1.0 / found_rank)
        else:
            reciprocal_ranks.append(0.0)
        details.append({
            "question": qa["question"],
            "expected_doc": qa["relevant_doc_id"],
            "found_rank": found_rank,
            "top_result": results[0]["document"]["title"] if results else "N/A",
            "top_score": results[0]["score"] if results else 0,
        })
    n = len(qa_pairs)
    return {
        "method": method_name,
        "Hit@1": hit_at_1 / n,
        "Hit@3": hit_at_3 / n,
        "MRR": sum(reciprocal_ranks) / n,
        "avg_time_ms": (total_time / n) * 1000,
        "details": details,
    }
def run_experiment():
    """Ana deney fonksiyonu."""
    print_banner("DENEY 3: Dense vs Sparse vs Hybrid Search")
    print("📖 Referanslar:")
    print("   • Lewis et al. (2020) — DPR (Dense Passage Retrieval)")
    print("   • Gao et al. (2023) — RAG Survey, Bölüm 3.2: Retrieval\n")
    # ─── Embedding modeli yükle ───
    print_section("Adım 1: Modeller Hazırlanıyor")
    embed_model = get_embeddings()
    if embed_model is None:
        print("❌ Embedding modeli yüklenemedi.")
        return
    # ─── Retriever'ları oluştur ───
    print_section("Adım 2: Arama Motorları Oluşturuluyor")
    # 1) BM25 (Sparse)
    print("  🔍 BM25 (Sparse Retriever) oluşturuluyor...")
    bm25 = BM25()
    bm25.fit(KNOWLEDGE_BASE)
    print(f"     Vocabulary boyutu: {len(bm25.idf)} terim")
    print(f"     Ortalama doküman uzunluğu: {bm25.avgdl:.0f} token\n")
    # 2) Dense (Embedding)
    print("  🧠 Dense Retriever (Embedding) oluşturuluyor...")
    dense = DenseRetriever(embed_model)
    dense.fit(KNOWLEDGE_BASE)
    print(f"     Embedding boyutu: {dense.doc_embeddings.shape[1]} boyut")
    print(f"     Toplam doküman: {len(dense.documents)}\n")
    # 3) Hybrid
    print("  🔀 Hybrid Retriever oluşturuluyor (α=0.5)...")
    hybrid = HybridRetriever(bm25, dense, alpha=0.5)
    print("     BM25 + Dense skorları birleştirilecek\n")
    # ─── Örnek sorgu ile farkları göster ───
    print_section("Adım 3: Örnek Sorgular — Yöntemler Arası Fark")
    # Semantic sorgu (dense'in güçlü olduğu)
    semantic_query = "Makineler düşünebilir mi sorusu kim tarafından araştırıldı?"
    # Bu soruda "düşünebilir" kelimesi geçmiyor ama anlam olarak yapay zeka/Turing ile ilgili
    # Keyword sorgu (sparse'ın güçlü olduğu)
    keyword_query = "Blockchain Bitcoin Satoshi Nakamoto"
    for query_label, query in [("Semantik Sorgu", semantic_query), ("Anahtar Kelime Sorgusu", keyword_query)]:
        print(f"\n  ❓ {query_label}: \"{query}\"")
        print(f"  {'─' * 55}")
        for name, retriever in [("BM25", bm25), ("Dense", dense), ("Hybrid", hybrid)]:
            results = retriever.search(query, top_k=3)
            print(f"\n    🔎 {name} Sonuçları:")
            for r in results:
                print(f"       #{r['rank']} [{r['score']:.4f}] {r['document']['title']}")
    # ─── Tüm QA çiftleri üzerinde benchmark ───
    print_section("Adım 4: Tam Benchmark Sonuçları")
    bm25_metrics = evaluate_retriever(bm25, QA_PAIRS, "BM25 (Sparse)")
    dense_metrics = evaluate_retriever(dense, QA_PAIRS, "Dense (Embedding)")
    hybrid_metrics = evaluate_retriever(hybrid, QA_PAIRS, "Hybrid (α=0.5)")
    all_metrics = [bm25_metrics, dense_metrics, hybrid_metrics]
    print("  ┌──────────────────────┬─────────┬─────────┬─────────┬────────────┐")
    print("  │ Yöntem               │  Hit@1  │  Hit@3  │   MRR   │ Hız (ms)   │")
    print("  ├──────────────────────┼─────────┼─────────┼─────────┼────────────┤")
    for m in all_metrics:
        print(f"  │ {m['method']:<20} │ {m['Hit@1']:>6.1%} │ {m['Hit@3']:>6.1%} │ {m['MRR']:>6.4f} │ {m['avg_time_ms']:>8.2f}  │")
    print("  └──────────────────────┴─────────┴─────────┴─────────┴────────────┘")
    # En iyi yöntem
    best = max(all_metrics, key=lambda x: x["MRR"])
    print(f"\n  🏆 En İyi Yöntem: {best['method']} (MRR: {best['MRR']:.4f})")
    # ─── Alpha hassasiyet analizi (Hybrid Search için) ───
    print_section("Adım 5: Hybrid Search — Alpha Hassasiyet Analizi")
    print("  α değerinin performansa etkisi (0=Sadece Sparse, 1=Sadece Dense):\n")
    alpha_results = []
    for alpha in [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0]:
        h = HybridRetriever(bm25, dense, alpha=alpha)
        metrics = evaluate_retriever(h, QA_PAIRS, f"α={alpha}")
        alpha_results.append((alpha, metrics["MRR"], metrics["Hit@1"]))
    print("  ┌───────┬─────────┬─────────┐")
    print("  │   α   │   MRR   │  Hit@1  │")
    print("  ├───────┼─────────┼─────────┤")
    for alpha, mrr, hit1 in alpha_results:
        bar = "█" * int(mrr * 20)
        indicator = " ← optimum" if mrr == max(r[1] for r in alpha_results) else ""
        print(f"  │ {alpha:>4.1f}  │ {mrr:>6.4f} │ {hit1:>6.1%} │ {bar}{indicator}")
    print("  └───────┴─────────┴─────────┘")
    best_alpha = max(alpha_results, key=lambda x: x[1])
    print(f"\n  🎯 Optimum α: {best_alpha[0]} (MRR: {best_alpha[1]:.4f})")
    # ─── Detaylı hata analizi ───
    print_section("Adım 6: Hata Analizi — Hangi Sorgularda Hangi Yöntem Başarısız?")
    for i, qa in enumerate(QA_PAIRS):
        bm25_rank = bm25_metrics["details"][i]["found_rank"]
        dense_rank = dense_metrics["details"][i]["found_rank"]
        hybrid_rank = hybrid_metrics["details"][i]["found_rank"]
        bm25_ok = "✅" if bm25_rank == 1 else f"❌(#{bm25_rank})" if bm25_rank else "❌(yok)"
        dense_ok = "✅" if dense_rank == 1 else f"❌(#{dense_rank})" if dense_rank else "❌(yok)"
        hybrid_ok = "✅" if hybrid_rank == 1 else f"❌(#{hybrid_rank})" if hybrid_rank else "❌(yok)"
        print(f"  Q{i+1}: {qa['question'][:45]:<45} BM25:{bm25_ok:<10} Dense:{dense_ok:<10} Hybrid:{hybrid_ok}")
    # ─── Sonuç ───
    print_section("Adım 7: Sonuç ve Çıkarımlar")
    print("  📌 Lewis et al. (2020) Bulguları:")
    print("     DPR (Dense), BM25 (Sparse)'den Open-Domain QA'da üstün performans gösterdi.")
    print("     Özellikle semantik olarak ilişkili ama kelime örtüşmesi olmayan sorgularda.")
    print()
    print("  📌 Gao et al. (2023) Önerileri:")
    print("     Hybrid Search, çoğu durumda en iyi sonucu verir.")
    print("     BM25'in kesin kelime eşleştirmesi + Dense'in semantik anlaması birleşir.")
    print()
    print("  📌 Pratik Öneriler:")
    print("     • Teknik dokümanlar (kod, özel terimler) → BM25 ağırlıklı hybrid (α < 0.5)")
    print("     • Doğal dil soruları → Dense ağırlıklı hybrid (α > 0.5)")
    print("     • Genel amaçlı → Dengeli hybrid (α = 0.5)")
    print(f"\n{'=' * 70}")
    print("  ✅ Deney 3 tamamlandı!")
    print(f"{'=' * 70}\n")
if __name__ == "__main__":
    run_experiment()
