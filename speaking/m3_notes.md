# M3 presentation speaker notes (~2½ minutes)

## Slide 1 — retrieval pipeline (about 75 seconds)

My responsibility is M3: query embedding, evidence retrieval and the interface to M4. We are using the exact four-document corpus contributed by M1, not artificial chunks. M1 produced 506 shorter Strategy A chunks and 225 longer Strategy B chunks. We build both real indexes using M2's multilingual MiniLM embedding model and SQLite backend.

When a user asks a question, M3 uses the **same 384-dimensional model** as the document index to encode the query. It queries only the selected A or B index, asks M2 for the 100 nearest candidates, and ranks these with a hybrid score combining semantic similarity and BM25 lexical evidence. Five chunks are returned with stable document IDs, chunk IDs, source and location. M4 receives the exact text-plus-ID shape it requires for citation checking.

We verified that all 731 M1 chunks were stored successfully and all 21 of M2's index checks passed. In our separate interface run, 48 real retrieval payloads were accepted by M4's actual input validator. I also implemented a main entry point that can run real retrieval before M4 is installed, and it never makes an LLM API request unless explicitly approved. The official workflow additionally checks the actual M4 generator against real retrieved chunks using a synthetic callback, so the real interface is exercised without spending on another API request. The shared provider, token limit, temperature and retry settings are passed through from config, and transport errors are reduced to safe categories rather than exposing API details.

## Slide 2 — measured results and limitations (about 75 seconds)

For the original four M1 development questions, both A and B achieved 100 percent Hit at five after our hybrid reranking. But that result could be overfitted because we used those questions to develop the method. So we constructed another twenty source-anchored questions from the four M1 documents, without changing the reranker weights. On these questions, A Hybrid achieved 95 percent Hit at five, but B Hybrid reached only 50 percent.

The reason matters. For four of the twenty B questions, the correct labelled chunk was not even in the first 100 semantic candidates. Reranking alone cannot fix a missing candidate. M5's later real LLM evaluation also recorded higher Hit at five for A, about 95.8 percent, versus 62.5 percent for B, and answer accuracy of about 91.7 versus 66.7 percent.

M5 also found that the section metadata weight helped A but hurt B, so we should not claim that a single weight is best for both strategies. The final relevance labels require independent checking, especially two unanswerable questions with corpus conflicts. Our contribution is therefore a **tested and reproducible retrieval pipeline**, with clear errors and measurable limits rather than perfect scores.

**Handoff reminder:** M3 PR #2 contains the code and exact real run. M5 PR #5 contains the team's full evaluation. The technical results should be verified against the latest reviewed question labels before final slides are frozen.
