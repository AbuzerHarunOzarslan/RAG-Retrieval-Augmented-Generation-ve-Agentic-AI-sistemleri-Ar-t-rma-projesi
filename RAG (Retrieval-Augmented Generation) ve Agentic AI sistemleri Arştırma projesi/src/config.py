"""
config.py — Tüm deneyler için ortak yapılandırma.
Bu modül:
- .env dosyasından API key'lerini okur
- LLM sağlayıcısını yapılandırır
- Embedding modelini yükler (yerel, ücretsiz)
"""
import os
import sys
from pathlib import Path
from dotenv import load_dotenv
# .env dosyasını yükle
PROJECT_ROOT = Path(__file__).parent.parent
load_dotenv(PROJECT_ROOT / ".env")
# ============================================================
# LLM Sağlayıcı Yapılandırması
# ============================================================
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "none").lower()
def get_llm(temperature=0.0):
    """
    Yapılandırmaya göre LLM nesnesini döndürür.
    Returns:
        LLM nesnesi veya None (LLM yoksa)
    """
    if LLM_PROVIDER == "openai":
        try:
            from langchain_openai import ChatOpenAI
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                print("⚠️  OPENAI_API_KEY bulunamadı. .env dosyasını kontrol edin.")
                return None
            return ChatOpenAI(
                model="gpt-3.5-turbo",
                temperature=temperature,
                api_key=api_key
            )
        except ImportError:
            print("⚠️  langchain-openai paketi kurulu değil: pip install langchain-openai")
            return None
    elif LLM_PROVIDER == "gemini":
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
            api_key = os.getenv("GOOGLE_API_KEY")
            if not api_key:
                print("⚠️  GOOGLE_API_KEY bulunamadı. .env dosyasını kontrol edin.")
                return None
            return ChatGoogleGenerativeAI(
                model="gemini-1.5-flash",
                temperature=temperature,
                google_api_key=api_key
            )
        except ImportError:
            print("⚠️  langchain-google-genai paketi kurulu değil: pip install langchain-google-genai")
            return None
    elif LLM_PROVIDER == "ollama":
        try:
            from langchain_community.llms import Ollama
            return Ollama(model="llama3", temperature=temperature)
        except ImportError:
            print("⚠️  Ollama bağlantısı başarısız. Ollama'nın çalıştığından emin olun.")
            return None
    else:
        # LLM yok — simülasyon modunda çalış
        return None
def get_embeddings():
    """
    Yerel embedding modeli döndürür (sentence-transformers).
    Ücretsiz ve API key gerektirmez.
    Returns:
        SentenceTransformer modeli
    """
    try:
        from sentence_transformers import SentenceTransformer
        # Çok dilli, hafif model — Türkçe destekler
        model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
        print("✅ Embedding modeli yüklendi: paraphrase-multilingual-MiniLM-L12-v2")
        return model
    except ImportError:
        print("⚠️  sentence-transformers paketi kurulu değil: pip install sentence-transformers")
        return None
def print_banner(title: str):
    """Deney başlığını güzel formatta yazdır."""
    width = 70
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width + "\n")
def print_section(title: str):
    """Alt bölüm başlığı yazdır."""
    print(f"\n{'─' * 50}")
    print(f"  📌 {title}")
    print(f"{'─' * 50}\n")
