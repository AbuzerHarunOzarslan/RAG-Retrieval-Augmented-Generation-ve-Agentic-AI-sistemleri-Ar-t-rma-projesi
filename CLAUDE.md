# RAG ve Agentic AI araştırma projesi

Python araştırma/uygulama deposu: `src/` (kod, `src/config.py` LLM sağlayıcı seçimi), `papers/`, `requirements.txt`.

- `.env` (gitignore'da): `LLM_PROVIDER` = openai | gemini | ollama | none; ilgili `OPENAI_API_KEY` / `GOOGLE_API_KEY`.

## Yapılanlar
- 2026-11-18: `.env` şablonu oluşturuldu (LLM_PROVIDER=none, anahtarlar boş).
- 2026-11-29: TürkRAG (turkrag) kütüphanesi ayrı klasörde başlatılıyor: `Projelerim/turkrag`. Bu repo yalnızca kod kaynağı (chunking/arama deneyleri) olarak kullanılacak.
- 2026-11-30: TürkRAG v0.1 fazları 1–6 tamamlandı. Ayrıntılar turkrag/CLAUDE.md içinde.
- 2026-11-30: TürkRAG v0.1.0 yayında: github.com/AbuzerHarunOzarslan/turkrag, pypi.org/project/turkrag, abuzerharunozarslan.github.io/turkrag.
