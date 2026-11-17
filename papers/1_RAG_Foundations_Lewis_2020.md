# Paper 1: Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks

**Authors:** Patrick Lewis et al. (Meta AI / Facebook AI Research)  
**Year:** 2020  
**Link:** [Read on arXiv](https://arxiv.org/abs/2005.11401) | [Download PDF](https://arxiv.org/pdf/2005.11401.pdf)

## Overview & Importance
This is the foundational paper that coined the term "RAG". Before this paper, Large Language Models (LLMs) relied solely on the knowledge baked into their parameters during training. This meant they were prone to "hallucinations" (making things up) and couldn't answer questions about recent events or private data. 

The authors proposed a solution: combine a pre-trained parametric-memory generation model (like BART) with a non-parametric memory (a dense vector index of Wikipedia accessed with a neural retriever).

## Key Concepts to Learn

1. **Parametric vs. Non-Parametric Memory:**
   - *Parametric:* The weights of the neural network (what it learned during training).
   - *Non-Parametric:* An external database (like Wikipedia documents) that can be searched.

2. **The RAG Architecture:**
   - **Retriever:** Given a user query `x`, the retriever (DPR - Dense Passage Retriever) finds the top-K relevant documents `z` from the external database.
   - **Generator:** The generator (BART) takes the original query `x` AND the retrieved documents `z` to generate the final answer `y`.

3. **Two Models Proposed:**
   - **RAG-Sequence:** Uses the same retrieved document to generate the entire answer sequence.
   - **RAG-Token:** Can retrieve different documents for generating different parts (tokens) of the answer.

## Your Task (Action Items)
1. [ ] Read the Abstract and Introduction sections of the paper from the link above.
2. [ ] Understand why "hallucination" is a problem and how combining an external database solves it.
3. [ ] Take some notes here in this file on what you found most interesting.

---
*Note: In our next step, we will look at how this basic idea evolved into "Advanced RAG" with different chunking and searching methods.*
