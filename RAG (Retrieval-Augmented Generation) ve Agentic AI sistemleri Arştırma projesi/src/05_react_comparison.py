"""
   DENEY 5: ReAct vs Chain-of-Thought vs Standard Prompting          
   Referans: Yao et al. (2022) — ReAct: Synergizing Reasoning        
             and Acting in Language Models                             
   Bu deney, farklı prompting stratejilerinin performansını            
   karşılaştırır. LLM yoksa simülasyon ile gösterir.                  
   Karşılaştırılan Stratejiler:                                        
   1. Standard Prompting: Direkt soru-cevap                           
   2. Chain-of-Thought (CoT): Adım adım düşünme                     
   3. ReAct: Düşünme + Aksiyon (araç kullanımı) döngüsü              
Çalıştırmak için:
    python src/05_react_comparison.py
"""
import sys
import time
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from config import get_embeddings, get_llm, print_banner, print_section
from sample_data import KNOWLEDGE_BASE
def cosine_similarity(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
# ============================================================
# ÇOK ADIMLI SORULAR — ReAct'in avantaj sağlayacağı türde
# (Birden fazla bilgi parçasının sentezini gerektiren sorular)
# ============================================================
MULTI_HOP_QUESTIONS = [
    {
        "question": "İstanbul'u fetheden padişah, bu başarıyı hangi taktiklerle gerçekleştirdi ve bu fethin tarihi önemi neydi?",
        "requires": ["tarih_001"],
        "complexity": "Tek kaynak, çok parçalı cevap",
        "correct_answer": (
            "Fatih Sultan Mehmed, devasa toplar kullanarak ve gemileri karadan yürüterek "
            "Haliç'e indirerek İstanbul'u fethetmiştir. Bu fetih, Bizans İmparatorluğu'nun "
            "sona ermesine ve Orta Çağ'ın kapanmasına yol açmıştır."
        ),
    },
    {
        "question": "DNA'nın yapısı ne zaman keşfedildi ve bu keşif genetik bilginin kopyalanmasını nasıl açıklıyor?",
        "requires": ["bilim_001"],
        "complexity": "Tek kaynak, neden-sonuç ilişkisi",
        "correct_answer": (
            "Watson ve Crick 1953'te çift sarmal yapıyı keşfetti. A-T ve G-C eşleşmesi "
            "sayesinde DNA kendini kopyalayabilir."
        ),
    },
    {
        "question": "RAG yaklaşımı hangi sorunları çözmek için geliştirildi ve klasik LLM'lerden farkı nedir?",
        "requires": ["teknoloji_001", "bilim_002"],
        "complexity": "Çok kaynak, kavramsal sentez",
        "correct_answer": (
            "RAG, halüsinasyon ve bilgi güncelleme sorunlarını çözmek için geliştirildi. "
            "Klasik LLM'ler sadece parametrik hafızaya dayanırken, RAG dış bilgi kaynaklarını "
            "kullanarak bilgisini güncelleyebilir ve cevaplarının kaynağını gösterebilir."
        ),
    },
    {
        "question": "Kuantum bilgisayarlar klasik bilgisayarlardan neden daha hızlı olabilir ve bunu hangi fiziksel prensiplerle başarır?",
        "requires": ["teknoloji_003"],
        "complexity": "Tek kaynak, teknik açıklama",
        "correct_answer": (
            "Kuantum bilgisayarlar süperpozisyon prensibini kullanır: kübitler aynı anda "
            "hem 0 hem 1 olabilir. Bu sayede paralel hesaplama yapabilirler."
        ),
    },
    {
        "question": "Kapadokya'nın coğrafi oluşumu ile kültürel önemi arasında nasıl bir ilişki vardır?",
        "requires": ["cografya_001"],
        "complexity": "Tek kaynak, ilişkilendirme",
        "correct_answer": (
            "Volkanik tüfün erozyonu peri bacalarını oluşturmuş, bu yumuşak kayalar da "
            "yeraltı şehirleri ve kaya kiliseleri yapılmasına olanak sağlamıştır. "
            "Böylece doğal oluşum, benzersiz bir kültürel miras yaratmıştır."
        ),
    },
]
class SimpleToolbox:
    """
    ReAct ajanının kullanabileceği araçlar.
    Yao et al. (2022) makalesinde ajan şu araçları kullanır:
    - Search[entity]: Wikipedia'da arama yapar
    - Lookup[keyword]: Mevcut sayfada kelime arar
    - Finish[answer]: Cevabı döndürür
    Biz burada benzer bir yapı kullanıyoruz:
    - search(query): Bilgi tabanında semantik arama
    - lookup(keyword): Bulunan dokümanda kelime arama
    - calculate(expression): Basit hesaplama
    """
    def __init__(self, embed_model, knowledge_base):
        self.embed_model = embed_model
        self.knowledge_base = knowledge_base
        self.doc_embeddings = embed_model.encode(
            [doc["content"] for doc in knowledge_base],
            show_progress_bar=False
        )
        self.action_log = []
    def search(self, query):
        """Bilgi tabanında semantik arama yap."""
        query_emb = self.embed_model.encode([query])[0]
        best_sim = -1
        best_doc = None
        for i, doc_emb in enumerate(self.doc_embeddings):
            sim = cosine_similarity(query_emb, doc_emb)
            if sim > best_sim:
                best_sim = sim
                best_doc = self.knowledge_base[i]
        self.action_log.append({
            "action": "Search",
            "input": query,
            "result": best_doc["title"],
            "similarity": best_sim,
        })
        return best_doc
    def lookup(self, document, keyword):
        """Dokümanda belirli bir anahtar kelimeyi ara."""
        content = document["content"].lower()
        found = keyword.lower() in content
        self.action_log.append({
            "action": "Lookup",
            "input": f"'{keyword}' in '{document['title']}'",
            "result": "Bulundu ✅" if found else "Bulunamadı ❌",
        })
        if found:
            # Anahtar kelimenin etrafındaki bağlamı döndür
            idx = content.index(keyword.lower())
            start = max(0, idx - 50)
            end = min(len(content), idx + len(keyword) + 100)
            return document["content"][start:end]
        return None
    def clear_log(self):
        """Aksiyon logunu temizle."""
        self.action_log = []
def standard_prompting(question, llm):
    """
    Strateji 1: Standard Prompting
    Direkt soru sor, cevap al. Düşünme süreci yok, araç kullanımı yok.
    """
    trace = {
        "strategy": "Standard Prompting",
        "steps": [{"type": "Direct Question", "content": question}],
    }
    if llm is None:
        trace["answer"] = "[Simülasyon: Model direkt cevap verir, kaynak gösteremez]"
        trace["steps"].append({
            "type": "Answer",
            "content": "Model kendi parametrik hafızasından cevap üretir. "
                       "Doğruluğu garanti değildir."
        })
        return trace
    prompt = f"Aşağıdaki soruyu kısaca cevapla:\n\nSoru: {question}\nCevap:"
    response = llm.invoke(prompt)
    trace["answer"] = response.content if hasattr(response, 'content') else str(response)
    return trace
def chain_of_thought(question, llm):
    """
    Strateji 2: Chain-of-Thought (CoT) Prompting
    Wei et al. (2022) — "Chain-of-Thought Prompting Elicits Reasoning"
    LLM'den adım adım düşünmesini iste. Araç kullanmaz ama
    mantıksal çıkarım sürecini açıkça gösterir.
    """
    trace = {
        "strategy": "Chain-of-Thought (CoT)",
        "steps": [],
    }
    if llm is None:
        trace["steps"] = [
            {"type": "Thought 1", "content": "Bu soruyu cevaplamak için konuyu analiz etmeliyim."},
            {"type": "Thought 2", "content": "Soru şunu soruyor: " + question[:50] + "..."},
            {"type": "Thought 3", "content": "Bildiğim bilgilere göre düşünmeliyim..."},
            {"type": "Reasoning", "content": "Adım adım düşünerek bir sonuca varıyorum."},
            {"type": "Answer", "content": "[Simülasyon: Model düşünce zinciri ile cevap verir, "
                                          "ancak hâlâ dış kaynak kullanmaz]"},
        ]
        trace["answer"] = trace["steps"][-1]["content"]
        return trace
    prompt = f"""Aşağıdaki soruyu adım adım düşünerek cevapla.
Her adımı "Düşünce N:" ile başlat ve son cevabı "Cevap:" ile ver.
Soru: {question}
Düşünce 1:"""
    response = llm.invoke(prompt)
    answer = response.content if hasattr(response, 'content') else str(response)
    # Düşünce adımlarını parse et
    lines = answer.split('\n')
    for line in lines:
        line = line.strip()
        if line.startswith("Düşünce") or line.startswith("Thought"):
            trace["steps"].append({"type": "Thought", "content": line})
        elif line.startswith("Cevap") or line.startswith("Answer"):
            trace["steps"].append({"type": "Answer", "content": line})
    trace["answer"] = answer
    return trace
def react_prompting(question, toolbox, llm):
    """
    Strateji 3: ReAct (Reasoning + Acting)
    Yao et al. (2022) — "ReAct: Synergizing Reasoning and Acting"
    Model düşünür → Aksiyon alır → Gözlem yapar → Tekrar düşünür
    Bu döngü, doğru cevaba ulaşana kadar devam eder.
    ReAct Döngüsü:
    Thought 1: [Düşünce — ne yapılmalı?]
    Action 1: Search[query]
    Observation 1: [Arama sonucu]
    Thought 2: [Yeni düşünce — ne öğrendim?]
    Action 2: Lookup[keyword]
    Observation 2: [Doğrulama sonucu]
    Thought 3: [Sonuç — cevaplamaya hazırım]
    Action 3: Finish[answer]
    """
    toolbox.clear_log()
    trace = {
        "strategy": "ReAct (Reason + Act)",
        "steps": [],
    }
    # ─── Adım 1: İlk düşünce ───
    trace["steps"].append({
        "type": "Thought 1",
        "content": f"Bu soruyu cevaplamak için bilgi tabanımda arama yapmalıyım: '{question[:60]}...'"
    })
    # ─── Adım 2: Arama aksiyonu ───
    trace["steps"].append({
        "type": "Action 1",
        "content": f"Search[{question[:40]}]"
    })
    doc = toolbox.search(question)
    trace["steps"].append({
        "type": "Observation 1",
        "content": f"Bulunan doküman: '{doc['title']}' — {doc['content'][:100]}..."
    })
    # ─── Adım 3: İkinci düşünce ───
    trace["steps"].append({
        "type": "Thought 2",
        "content": f"'{doc['title']}' dokümanını buldum. Soruyla ilgili anahtar bilgileri doğrulamalıyım."
    })
    # ─── Adım 4: Doğrulama aksiyonu ───
    # Sorudan anahtar kelimeleri çıkar ve dokümanda ara
    keywords = [w for w in question.split() if len(w) > 3 and w.lower() not in 
                {"hangi", "nasıl", "nedir", "neden", "kimdir", "nerede", "kadar",
                 "arasında", "olarak", "olarak", "tarafından"}]
    if keywords:
        lookup_keyword = keywords[0]
        trace["steps"].append({
            "type": "Action 2",
            "content": f"Lookup[{lookup_keyword}]"
        })
        lookup_result = toolbox.lookup(doc, lookup_keyword)
        trace["steps"].append({
            "type": "Observation 2",
            "content": f"'{lookup_keyword}' araması: " + 
                      (f"'{lookup_result[:80]}...'" if lookup_result else "Bulunamadı")
        })
    # ─── Adım 5: Son düşünce ve cevap ───
    trace["steps"].append({
        "type": "Thought 3",
        "content": "Yeterli bilgiyi topladım. Cevabı oluşturabilirim."
    })
    # Cevap üretimi
    if llm is not None:
        prompt = f"""Aşağıdaki bağlam bilgisini kullanarak soruyu kapsamlı cevapla.
Bağlam: {doc['content']}
Soru: {question}
Cevap:"""
        response = llm.invoke(prompt)
        answer = response.content if hasattr(response, 'content') else str(response)
    else:
        answer = (
            f"[ReAct Simülasyonu] Kaynak: '{doc['title']}'\n"
            f"  Bilgi tabanından elde edilen bağlam:\n"
            f"  {doc['content'][:200]}..."
        )
    trace["steps"].append({
        "type": "Action 3",
        "content": f"Finish[{answer[:100]}...]"
    })
    trace["answer"] = answer
    trace["actions"] = toolbox.action_log.copy()
    return trace
def print_trace(trace):
    """Bir stratejinin izleme adımlarını güzel formatta yazdır."""
    for step in trace["steps"]:
        icon = {
            "Thought 1": "💭", "Thought 2": "💭", "Thought 3": "💭",
            "Action 1": "🔧", "Action 2": "🔧", "Action 3": "🔧",
            "Observation 1": "👁️", "Observation 2": "👁️",
            "Direct Question": "❓",
            "Thought": "💭", "Answer": "✅",
            "Reasoning": "🧠",
        }.get(step["type"], "•")
        print(f"     {icon} [{step['type']}] {step['content'][:100]}")
def run_experiment():
    """Ana deney fonksiyonu."""
    print_banner("DENEY 5: ReAct vs Chain-of-Thought vs Standard Prompting")
    print("📖 Referanslar:")
    print("   • Yao et al. (2022) — 'ReAct: Synergizing Reasoning and Acting'")
    print("   • Wei et al. (2022) — 'Chain-of-Thought Prompting'")
    print("   • Lewis et al. (2020) — RAG Foundations\n")
    print("   ReAct makalesinin temel iddiası:")
    print("   'Düşünme (Reasoning) ve Eylem (Acting) birleştirildiğinde,")
    print("    sadece düşünme veya sadece eylemden daha iyi sonuçlar elde edilir.'\n")
    # ─── Ortam hazırlığı ───
    print_section("Adım 1: Ortam Hazırlanıyor")
    embed_model = get_embeddings()
    if embed_model is None:
        print("❌ Embedding modeli yüklenemedi.")
        return
    llm = get_llm()
    if llm is None:
        print("  ℹ️  LLM yapılandırılmamış. Simülasyon modunda devam ediliyor.\n")
    toolbox = SimpleToolbox(embed_model, KNOWLEDGE_BASE)
    # ─── ReAct vs CoT vs Standard — Yapısal Farkları Göster ───
    print_section("Adım 2: Stratejilerin Yapısal Karşılaştırması")
    print("  ┌─────────────────────────────────────────────────────────────────┐")
    print("  │ Standard Prompting:                                             │")
    print("  │   Soru → [Model] → Cevap                                       │")
    print("  │   • Düşünme süreci yok                                          │")
    print("  │   • Araç kullanımı yok                                          │")
    print("  │   • Kaynak gösteremez                                           │")
    print("  ├─────────────────────────────────────────────────────────────────┤")
    print("  │ Chain-of-Thought (CoT):                                         │")
    print("  │   Soru → [Düşünce 1] → [Düşünce 2] → ... → Cevap              │")
    print("  │   • Adım adım mantıksal çıkarım                               │")
    print("  │   • Araç kullanımı yok                                          │")
    print("  │   • Düşünce süreci görünür                                     │")
    print("  ├─────────────────────────────────────────────────────────────────┤")
    print("  │ ReAct (Reason + Act):                                           │")
    print("  │   Soru → [Düşünce] → [Aksiyon] → [Gözlem] → ... → Cevap       │")
    print("  │   • Düşünme + araç kullanımı döngüsü                           │")
    print("  │   • Dış bilgi kaynaklarına erişim (RAG + Agent)                │")
    print("  │   • En güçlü ama en karmaşık yaklaşım                          │")
    print("  └─────────────────────────────────────────────────────────────────┘")
    # ─── Her soru için 3 stratejiyi çalıştır ───
    print_section("Adım 3: Detaylı Karşılaştırma — Her Soru İçin 3 Strateji")
    all_results = []
    for i, mhq in enumerate(MULTI_HOP_QUESTIONS, 1):
        print(f"\n  {'═' * 65}")
        print(f"  ❓ Soru {i}: {mhq['question']}")
        print(f"     Karmaşıklık: {mhq['complexity']}")
        print(f"     Gerekli kaynaklar: {', '.join(mhq['requires'])}")
        print(f"  {'═' * 65}")
        # 1) Standard
        print(f"\n  📝 [1] Standard Prompting:")
        standard_trace = standard_prompting(mhq["question"], llm)
        print_trace(standard_trace)
        # 2) CoT
        print(f"\n  🧠 [2] Chain-of-Thought:")
        cot_trace = chain_of_thought(mhq["question"], llm)
        print_trace(cot_trace)
        # 3) ReAct
        print(f"\n  🤖 [3] ReAct (Reason + Act):")
        react_trace = react_prompting(mhq["question"], toolbox, llm)
        print_trace(react_trace)
        # Aksiyonları göster
        if react_trace.get("actions"):
            print(f"\n     📊 ReAct Aksiyon Logu:")
            for action in react_trace["actions"]:
                print(f"        → {action['action']}({action['input'][:40]}) = {action['result']}")
        all_results.append({
            "question": mhq["question"][:40] + "...",
            "standard": len(standard_trace["steps"]),
            "cot": len(cot_trace["steps"]),
            "react": len(react_trace["steps"]),
            "react_actions": len(react_trace.get("actions", [])),
        })
    # ─── Sonuç Özeti ───
    print_section("Adım 4: Karşılaştırma Özeti")
    print("  ┌──────────────────────────┬──────────┬──────────┬──────────┬──────────┐")
    print("  │ Soru                     │ Standard │   CoT    │  ReAct   │ Aksiyon  │")
    print("  │                          │ (adım)   │ (adım)   │ (adım)   │ (sayı)   │")
    print("  ├──────────────────────────┼──────────┼──────────┼──────────┼──────────┤")
    for r in all_results:
        print(f"  │ {r['question'][:24]:<24} │ {r['standard']:>8} │ {r['cot']:>8} │ {r['react']:>8} │ {r['react_actions']:>8} │")
    print("  └──────────────────────────┴──────────┴──────────┴──────────┴──────────┘")
    # ─── Yao et al. (2022) makalesindeki benchmark sonuçları ───
    print_section("Adım 5: Yao et al. (2022) Makalesi — Orijinal Benchmark Sonuçları")
    print("  📊 HotpotQA (Çok adımlı soru-cevap) — Exact Match:")
    print()
    print("  ┌────────────────────────────┬──────────┬──────────┐")
    print("  │ Yöntem                     │    EM    │  F1      │")
    print("  ├────────────────────────────┼──────────┼──────────┤")
    print("  │ Standard Prompting         │   28.7   │  38.0    │")
    print("  │ Chain-of-Thought (CoT)     │   29.4   │  39.2    │")
    print("  │ Act-Only                   │   25.6   │  32.7    │")
    print("  │ ReAct                      │   35.1   │  41.5    │")
    print("  └────────────────────────────┴──────────┴──────────┘")
    print()
    print("  📊 FEVER (Fact Verification) — Accuracy:")
    print()
    print("  ┌────────────────────────────┬──────────┐")
    print("  │ Yöntem                     │ Accuracy │")
    print("  ├────────────────────────────┼──────────┤")
    print("  │ Standard Prompting         │   57.1   │")
    print("  │ Chain-of-Thought (CoT)     │   56.3   │")
    print("  │ Act-Only                   │   58.9   │")
    print("  │ ReAct                      │   64.6   │")
    print("  └────────────────────────────┴──────────┘")
    # ─── Analiz ve Çıkarımlar ───
    print_section("Adım 6: Analiz ve Çıkarımlar")
    print("  📌 Temel Bulgular:")
    print()
    print("  1. ReAct > CoT > Standard (çoğu durumda)")
    print("     ReAct, düşünme ve eylem birleştirdiği için en iyi performansı gösterir.")
    print()
    print("  2. CoT bazen ReAct'ten daha iyi olabilir:")
    print("     Eğer soru sadece mantıksal çıkarım gerektiriyorsa ve dış bilgi gerekmiyorsa,")
    print("     CoT daha verimli olabilir (daha az adım, daha hızlı).")
    print()
    print("  3. ReAct'in avantajları:")
    print("     • Dış bilgi kaynaklarını kullanabilir → Halüsinasyon azalır")
    print("     • Her adım gözlenebilir → Interpretability (Yorumlanabilirlik)")
    print("     • Hata durumunda kendini düzeltebilir → Self-correction")
    print()
    print("  4. ReAct = RAG + Agent Birleşimi:")
    print("     ReAct, RAG (retrieval) ile Agent (aksiyon) paradigmalarını birleştirir.")
    print("     Bu, modern Agentic RAG sistemlerinin temelini oluşturur.")
    print()
    print("  ┌─────────────────────────────────────────────────────────────────────┐")
    print("  │  Modern AI Uygulamalarında Tercih:                                  │")
    print("  │                                                                     │")
    print("  │  Basit QA        → Standard Prompting (hızlı, ucuz)                │")
    print("  │  Mantık soruları → CoT (adım adım düşünme)                        │")
    print("  │  Bilgi gerektiren → ReAct / Agentic RAG (araştır + düşün + cevapla)│")
    print("  └─────────────────────────────────────────────────────────────────────┘")
    print(f"\n{'=' * 70}")
    print("  ✅ Deney 5 tamamlandı!")
    print(f"{'=' * 70}\n")
if __name__ == "__main__":
    run_experiment()
