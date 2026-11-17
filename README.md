# RAG (Retrieval-Augmented Generation) ve Agentic AI Sistemleri Araştırma Projesi

Bu depo, **Retrieval-Augmented Generation (RAG)** ve **Ajantik Yapay Zeka (Agentic AI)** sistemleri üzerine yapılan kapsamlı bir araştırma ve uygulama projesidir. 

Proje, RAG mimarisinin temellerinden başlayıp, büyük dil modellerinin (LLM) bağımsız karar verebilen ajanlara (Agent) dönüşme sürecini hem teorik hem de pratik (Python) düzlemde incelemektedir.

## Proje Yapısı

- `papers/` - Araştırma kapsamında okunan temel makalelerin özetleri, notları ve Türkçe çevirileri.
- `src/` - Araştırılan kavramların uygulamalı (Python) deneyleri (Temel RAG, Chunking stratejileri, Vektör aramaları ve ReAct ajan mimarisi).
- `articles/` - Yapılan araştırmaların sonuçlarını ve teknik detaylarını içeren taslak yazılar.

## Araştırma Kapsamında İncelenen Temel Makaleler

Bu araştırma projesinin teorik altyapısını oluşturmak amacıyla aşağıdaki öncü makaleler derinlemesine incelenmiş ve notlandırılmıştır:

1. **Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks** *(Lewis et al., 2020)*
   - RAG kavramının literatüre kazandırıldığı temel makaledir. Parametrik (LLM) ve parametrik olmayan (Vektör DB) hafızanın nasıl birleştirildiğini açıklar.
2. **Retrieval-Augmented Generation for Large Language Models: A Survey** *(Gao et al., 2023)*
   - RAG sistemlerinin evrimini, gelişmiş veri parçalama (chunking) ve hibrit arama stratejilerini inceleyen kapsamlı bir derlemedir.
3. **ReAct: Synergizing Reasoning and Acting in Language Models** *(Yao et al., 2022)*
   - Agentic (ajantik) yapıların temeli olan "Düşünme ve Eylem" (Reasoning and Acting) döngüsünün nasıl kurgulanması gerektiğini açıklayan temel araştırmadır.
4. **Generative Agents: Interactive Simulacra of Human Behavior** *(Park et al., 2023)*
   - Birden fazla yapay zeka ajanının, hafıza ve planlama yetenekleriyle otonom olarak nasıl etkileşime girebileceğini gösteren çalışmadır.

*(Bu makalelerle ilgili okuma notları ve özetlere `papers/` dizini altından ulaşabilirsiniz.)*

## Kurulum ve Kullanım

Projedeki deneyleri kendi bilgisayarınızda çalıştırmak için:

```bash
# Gerekli kütüphaneleri yükleyin
pip install -r requirements.txt
```

API anahtarlarınızı yapılandırmak için ana dizinde bulunan `.env.example` dosyasının adını `.env` olarak değiştirin ve ilgili alanları doldurun. Deney dosyalarını `src/` klasörü altından çalıştırabilirsiniz.
