from typing import List
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

class MyEnsembleRetriever(BaseRetriever):
    """Custom ensemble retriever that fuses results from multiple retrievers
    using Reciprocal Rank Fusion (RRF).

    RRF score for a document d across retriever i:
        score(d) = sum over i of [ weight_i * (1 / (rank_i(d) + rrf_k)) ]

    rrf_k is a smoothing constant (default 60) — it dampens the outsized
    advantage of rank-1 documents so lower-ranked results still contribute.
    Documents not returned by a retriever contribute 0 for that retriever.
    """

    retrievers: List[BaseRetriever]
    weights: List[float]
    rrf_k: int = 60

    def _get_relevant_documents(
        self, query: str, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        # Collect ranked result lists from every retriever
        all_results: List[List[Document]] = [
            retriever.invoke(query) for retriever in self.retrievers
        ]

        # Accumulate RRF scores; key by page_content to deduplicate
        # doc_scores maps page_content -> (accumulated_score, Document)
        doc_scores: dict[str, tuple[float, Document]] = {}

        for retriever_idx, results in enumerate(all_results): # 2 iterations each for my retriever list[documents]
            weight = self.weights[retriever_idx] # 0.8
            for rank, doc in enumerate(results):
                # RRF contribution from this retriever for this document
                rrf_score = weight * (1.0 / (rank + self.rrf_k)) 
                key = doc.page_content
                if key in doc_scores:   # if doc is in dict
                    # Add contribution to existing score
                    prev_score, prev_doc = doc_scores[key]  # fetching score and doc object
                    doc_scores[key] = (prev_score + rrf_score, prev_doc)  # updating score and creating the tuple again
                else:
                    doc_scores[key] = (rrf_score, doc)

        # Sort by accumulated score descending and return the documents
        sorted_docs = sorted(doc_scores.values(), key=lambda x: x[0], reverse=True)
        return [doc for _, doc in sorted_docs]