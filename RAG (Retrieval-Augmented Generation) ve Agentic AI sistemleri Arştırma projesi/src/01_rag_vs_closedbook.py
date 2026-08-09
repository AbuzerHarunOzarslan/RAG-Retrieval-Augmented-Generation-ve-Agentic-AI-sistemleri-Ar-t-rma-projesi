"""
   DENEY 1: RAG vs Closed-Book Karşılaştırması                       
   Referans: Lewis et al. (2020) — Tablo 1, 2, 3                     
   Bu deney, RAG makalesinin temel iddiasını test eder:                
   "Dış bilgi kaynağı kullanan model (RAG), sadece kendi              
    parametrelerine dayanan modelden (Closed-Book) daha doğru          
    ve güvenilir cevaplar üretir."                                     
   Karşılaştırılan Yaklaşımlar:                                        
   1. Closed-Book: LLM'e direkt soru sor (dış kaynak yok)             
   2. RAG-Sequence: Tek doküman getirip tüm cevabı ondan üret        
   3. RAG-Token: Birden fazla doküman getirip sentezle                
Çalıştırmak için:
    python src/01_rag_vs_closedbook.py
LLM API key'iniz yoksa, deney simülasyon modunda çalışır ve
retrieval (bilgi getirme) kalitesini ölçer.
"""
import sys
import os
import time
import numpy as np
from pathlib import Path
# Proje kökünü Python yoluna ekle
sys.path.insert(0, str(Path(__file__).parent))
from config import get_embeddings, get_llm, print_banner, print_section
from sample_data import KNOWLEDGE_BASE, QA_PAIRS
def cosine_similarity(a, b):
    """İki vektör arasındaki kosinüs benzerliğini hesapla."""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
def build_vector_index(documents, embed_model):
    """
    Dokümanları vektör uzayına gömüp bir index oluşturur.
    Bu, Lewis et al. (2020)'deki DPR (Dense Passage Retriever) bileşeninin
    basitleştirilmiş halidir.
    Args:
        documents: Bilgi tabanı dokümanları
        embed_model: SentenceTransformer modeli
    Returns:
        (embeddings, documents) tuple
    """
    texts = [doc["content"] for doc in documents]
    print(f"  📚 {len(texts)} doküman embedding'e dönüştürülüyor...")
    start = time.time()
    embeddings = embed_model.encode(texts, show_progress_bar=False)
    elapsed = time.time() - start
    print(f"  ✅ Tamamlandı ({elapsed:.2f} saniye)\n")
    return embeddings, documents
def retrieve_documents(query, doc_embeddings, documents, embed_model, top_k=3):
    """
    Verilen sorguya en alakalı K dokümanı getirir (Dense Retrieval).
    Lewis et al. (2020) makalesindeki Retriever (p_η) bileşenine karşılık gelir.
    Args:
        query: Kullanıcı sorusu
        doc_embeddings: Doküman vektörleri
        documents: Doküman listesi
        embed_model: Embedding modeli
        top_k: Getirilecek doküman sayısı
    Returns:
        En alakalı K doküman ve benzerlik skorları
    """
    query_embedding = embed_model.encode([query])[0]
    similarities = []
    for i, doc_emb in enumerate(doc_embeddings):
        sim = cosine_similarity(query_embedding, doc_emb)
        similarities.append((sim, i))
    # En yüksek benzerlikten en düşüğe sırala
    similarities.sort(reverse=True)
    results = []
    for sim, idx in similarities[:top_k]:
        results.append({
            "document": documents[idx],
            "similarity": sim,
            "rank": len(results) + 1
        })
    return results
def closed_book_answer(question, llm):
    """
    Closed-Book (Kapalı Kitap) yaklaşımı.
    LLM'e hiçbir dış kaynak vermeden direkt soru sorar.
    Lewis et al. (2020) makalesindeki T5 baselineına karşılık gelir.
    """
    if llm is None:
        return "[LLM yok — Closed-Book simülasyonu: Model sadece kendi hafızasına dayanır]"
    prompt = f"""Aşağıdaki soruyu sadece kendi bilgine dayanarak kısaca cevapla.
Hiçbir dış kaynak kullanma. Eğer bilmiyorsan "bilmiyorum" de.
Soru: {question}
Cevap:"""
    response = llm.invoke(prompt)
    return response.content if hasattr(response, 'content') else str(response)
def rag_sequence_answer(question, retrieved_docs, llm):
    """
    RAG-Sequence yaklaşımı.
    Tüm cevabı üretmek için getirilen EN İYİ TEK dokümanı referans alır.
    Lewis et al. (2020), Bölüm 3.1:
    "For RAG-Sequence, the model uses the same retrieved document to 
     generate the complete output sequence."
    """
    if not retrieved_docs:
        return "[Doküman bulunamadı]"
    # Sadece en iyi 1 dokümanı kullan
    best_doc = retrieved_docs[0]["document"]
    if llm is None:
        return (
            f"[RAG-Sequence simülasyonu]\n"
            f"  Kullanılan kaynak: '{best_doc['title']}'\n"
            f"  Kaynak içeriği: {best_doc['content'][:150]}..."
        )
    prompt = f"""Aşağıdaki bağlam bilgisini kullanarak soruyu kısaca ve doğru cevapla.
Sadece verilen bağlamdaki bilgilere dayan. Bağlamda yoksa "bu bilgi kaynağımda yok" de.
Bağlam: {best_doc['content']}
Soru: {question}
Cevap:"""
    response = llm.invoke(prompt)
    return response.content if hasattr(response, 'content') else str(response)
def rag_token_answer(question, retrieved_docs, llm):
    """
    RAG-Token yaklaşımı.
    Cevabın her parçası için farklı dokümanlardan yararlanabilir.
    Lewis et al. (2020), Bölüm 3.1:
    "For RAG-Token, a different latent document can be retrieved for each
     target token and then marginalized accordingly."
    Burada birden fazla dokümanı birleştirip LLM'e vererek simüle ediyoruz.
    """
    if not retrieved_docs:
        return "[Doküman bulunamadı]"
    # Tüm getirilen dokümanları birleştir (top-K)
    combined_context = "\n\n---\n\n".join([
        f"[Kaynak {i+1}: {doc['document']['title']}]\n{doc['document']['content']}"
        for i, doc in enumerate(retrieved_docs)
    ])
    if llm is None:
        sources = [doc['document']['title'] for doc in retrieved_docs]
        return (
            f"[RAG-Token simülasyonu]\n"
            f"  Kullanılan kaynaklar ({len(sources)} adet): {', '.join(sources)}\n"
            f"  Birden fazla kaynak sentezlenerek cevap üretilir."
        )
    prompt = f"""Aşağıdaki birden fazla bağlam kaynağını kullanarak soruyu kapsamlı ve doğru cevapla.
Gerektiğinde farklı kaynaklardan bilgileri sentezle. Her iddia için kaynak numarasını belirt.
Bağlam Kaynakları:
{combined_context}
Soru: {question}
Cevap:"""
    response = llm.invoke(prompt)
    return response.content if hasattr(response, 'content') else str(response)
def evaluate_retrieval(qa_pairs, doc_embeddings, documents, embed_model):
    """
    Retrieval kalitesini ölçer.
    Metrikler:
    - Hit@1: İlk getirilen doküman doğru mu?
    - Hit@3: Doğru doküman ilk 3'te var mı?
    - MRR (Mean Reciprocal Rank): Doğru dokümanın sıralama kalitesi
    Bu metrikler Lewis et al. (2020) Tablo 1'deki Exact Match (EM)
    metriğinin retrieval katmanı karşılığıdır.
    """
    hit_at_1 = 0
    hit_at_3 = 0
    reciprocal_ranks = []
    for qa in qa_pairs:
        results = retrieve_documents(
            qa["question"], doc_embeddings, documents, embed_model, top_k=5
        )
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
    n = len(qa_pairs)
    return {
        "Hit@1": hit_at_1 / n,
        "Hit@3": hit_at_3 / n,
        "MRR": sum(reciprocal_ranks) / n,
        "total_questions": n,
        "hit1_count": hit_at_1,
        "hit3_count": hit_at_3,
    }
def run_experiment():
    """Ana deney fonksiyonu."""
    print_banner("DENEY 1: RAG vs Closed-Book Karşılaştırması")
    print("📖 Referans: Lewis et al. (2020)")
    print("   'Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks'")
    print("   Tablo 1: Open-Domain QA sonuçları\n")
    # ─── Adım 1: Embedding modeli yükle ───
    print_section("Adım 1: Embedding Modeli Yükleniyor")
    embed_model = get_embeddings()
    if embed_model is None:
        print("❌ Embedding modeli yüklenemedi. Lütfen gerekli paketleri kurun.")
        print("   pip install sentence-transformers")
        return
    # ─── Adım 2: Vektör indexi oluştur ───
    print_section("Adım 2: Vektör İndeksi Oluşturuluyor (DPR Simülasyonu)")
    print("  Lewis et al. (2020) makalesinde DPR (Dense Passage Retriever) kullanılmıştır.")
    print("  Biz burada sentence-transformers ile dense retrieval yapıyoruz.\n")
    doc_embeddings, documents = build_vector_index(KNOWLEDGE_BASE, embed_model)
    # ─── Adım 3: Retrieval kalitesini ölç ───
    print_section("Adım 3: Retrieval Kalitesi Ölçümü")
    metrics = evaluate_retrieval(QA_PAIRS, doc_embeddings, documents, embed_model)
    print(f"  ┌─────────────────────────────────────────────┐")
    print(f"  │  Retrieval Performans Metrikleri             │")
    print(f"  ├─────────────────────────────────────────────┤")
    print(f"  │  Toplam Soru    : {metrics['total_questions']:>3}                       │")
    print(f"  │  Hit@1          : {metrics['Hit@1']:.1%} ({metrics['hit1_count']}/{metrics['total_questions']})              │")
    print(f"  │  Hit@3          : {metrics['Hit@3']:.1%} ({metrics['hit3_count']}/{metrics['total_questions']})              │")
    print(f"  │  MRR            : {metrics['MRR']:.4f}                      │")
    print(f"  └─────────────────────────────────────────────┘")
    # ─── Adım 4: Her soru için 3 yaklaşımı karşılaştır ───
    print_section("Adım 4: Closed-Book vs RAG-Sequence vs RAG-Token")
    llm = get_llm()
    if llm is None:
        print("  ℹ️  LLM yapılandırılmamış. Simülasyon modunda devam ediliyor.")
        print("     (Gerçek LLM çıktısı için .env dosyasında LLM_PROVIDER ayarlayın)\n")
    # İlk 3 soruyu detaylı göster
    demo_questions = QA_PAIRS[:3]
    for i, qa in enumerate(demo_questions, 1):
        print(f"\n  {'━' * 60}")
        print(f"  ❓ Soru {i}: {qa['question']}")
        print(f"  ✅ Doğru Cevap: {qa['correct_answer']}")
        print(f"  {'━' * 60}")
        # Retrieval sonuçlarını göster
        retrieved = retrieve_documents(
            qa["question"], doc_embeddings, documents, embed_model, top_k=3
        )
        print(f"\n  📥 Getirilen Dokümanlar (Top-3):")
        for r in retrieved:
            match = "✓ DOĞRU" if r["document"]["id"] == qa["relevant_doc_id"] else "  "
            print(f"     #{r['rank']} [{r['similarity']:.4f}] {r['document']['title']} {match}")
        # 1) Closed-Book
        print(f"\n  🔒 [CLOSED-BOOK] (Dış kaynak yok, sadece parametrik hafıza):")
        cb_answer = closed_book_answer(qa["question"], llm)
        for line in cb_answer.split('\n'):
            print(f"     {line}")
        # 2) RAG-Sequence
        print(f"\n  📄 [RAG-SEQUENCE] (Tek doküman referans):")
        rs_answer = rag_sequence_answer(qa["question"], retrieved[:1], llm)
        for line in rs_answer.split('\n'):
            print(f"     {line}")
        # 3) RAG-Token
        print(f"\n  📚 [RAG-TOKEN] (Birden fazla doküman sentez):")
        rt_answer = rag_token_answer(qa["question"], retrieved[:3], llm)
        for line in rt_answer.split('\n'):
            print(f"     {line}")
    # ─── Adım 5: Sonuç Özeti ───
    print_section("Adım 5: Karşılaştırma Özeti")
    print("  ┌──────────────────┬──────────────────────────────────────────────┐")
    print("  │ Yaklaşım         │ Özellikler                                   │")
    print("  ├──────────────────┼──────────────────────────────────────────────┤")
    print("  │ Closed-Book      │ ❌ Kaynak yok, halüsinasyona açık            │")
    print("  │                  │ ❌ Bilgi güncellenemez                        │")
    print("  │                  │ ✅ Hızlı (ek arama yok)                      │")
    print("  ├──────────────────┼──────────────────────────────────────────────┤")
    print("  │ RAG-Sequence     │ ✅ Tek kaynak, tutarlı cevap                 │")
    print("  │                  │ ✅ Kaynak gösterilebilir                      │")
    print("  │                  │ ⚠️  Bilgi tek kaynakla sınırlı               │")
    print("  ├──────────────────┼──────────────────────────────────────────────┤")
    print("  │ RAG-Token        │ ✅ Birden fazla kaynak sentezi                │")
    print("  │                  │ ✅ Daha kapsamlı cevaplar                     │")
    print("  │                  │ ⚠️  Kaynaklar arası tutarsızlık riski        │")
    print("  └──────────────────┴──────────────────────────────────────────────┘")
    print("\n  📊 Lewis et al. (2020) Makalesindeki Bulgular:")
    print("  ┌──────────────────────────────────────────────────────────┐")
    print("  │  Natural Questions  │ RAG: 44.5 EM │ T5-11B: 36.6 EM   │")
    print("  │  TriviaQA           │ RAG: 56.8 EM │ T5-11B: 51.0 EM   │")
    print("  │  WebQuestions       │ RAG: 45.5 EM │ T5-11B: 44.7 EM   │")
    print("  │  CuratedTREC        │ RAG: 52.8 EM │ T5-11B: —         │")
    print("  └──────────────────────────────────────────────────────────┘")
    print("  → RAG, 11 milyar parametreli T5'den bile üstün performans gösterdi!")
    print("    (çok daha küçük bir modelle)")
    print(f"\n{'=' * 70}")
    print("  ✅ Deney 1 tamamlandı!")
    print(f"{'=' * 70}\n")
if __name__ == "__main__":
    run_experiment()
