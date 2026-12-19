from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import PrivateAttr


class HybridRerankRetriever(BaseRetriever):
    """Hybrid search followed by reranking.

    1. Every retriever in `retrievers` returns its own candidates.
    2. Candidates are merged and deduplicated (text + page).
    3. A reranker scores each (query, chunk) pair and the best `top_n` are returned.
    """

    retrievers: list[BaseRetriever]
    backend: str = "flashrank"      # "flashrank" or "cross-encoder"
    reranker_model: str = ""        # empty -> default for the chosen backend
    top_n: int = 5
    max_length: int = 512           # must fit your longest chunk + query (tokens)

    _model: object = PrivateAttr(default=None)

    # ---------- reranker ----------
    def _resolve_model(self) -> str:
        if self.reranker_model:
            return self.reranker_model
        return "ms-marco-MiniLM-L-12-v2" if self.backend == "flashrank" else "BAAI/bge-reranker-base"

    def _load(self):
        if self._model is None:                      # load once, on first use
            if self.backend == "flashrank":
                from flashrank import Ranker
                self._model = Ranker(model_name=self._resolve_model(), max_length=self.max_length)
            else:
                from sentence_transformers import CrossEncoder
                self._model = CrossEncoder(self._resolve_model(), max_length=self.max_length)
        return self._model

    def _score(self, query: str, texts: list[str]) -> list[float]:
        model = self._load()
        if self.backend == "flashrank":
            from flashrank import RerankRequest
            passages = [{"id": i, "text": t} for i, t in enumerate(texts)]
            out = model.rerank(RerankRequest(query=query, passages=passages))
            by_id = {p["id"]: float(p["score"]) for p in out}
            return [by_id[i] for i in range(len(texts))]
        return [float(s) for s in model.predict([(query, t) for t in texts])]

    # ---------- pipeline ----------
    def _rank(self, query: str, callbacks=None):
        found: dict[tuple, list] = {}
        for i, retriever in enumerate(self.retrievers):
            for doc in retriever.invoke(query, config={"callbacks": callbacks}):
                key = (doc.page_content, doc.metadata.get("page_number"))
                entry = found.setdefault(key, [doc, set()])
                entry[1].add(i)                      # which retrievers found it
        if not found:
            return []

        keys = list(found)
        scores = self._score(query, [k[0] for k in keys])
        ranked = sorted(zip(keys, scores), key=lambda x: x[1], reverse=True)
        return [(found[k][0], s, found[k][1]) for k, s in ranked]

    def _get_relevant_documents(
        self, query: str, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        ranked = self._rank(query, run_manager.get_child())
        return [
            Document(
                id=doc.id,
                page_content=doc.page_content,
                metadata={**doc.metadata, "rerank_score": round(score, 4)},
            )
            for doc, score, _ in ranked[: self.top_n]
        ]

    def explain(self, query: str) -> None:
        """Print every candidate with its rerank score and which retrievers found it."""
        names = [type(r).__name__[:10] for r in self.retrievers]
        print(f"Query: {query}   backend={self.backend}   model={self._resolve_model()}")
        for pos, (doc, score, srcs) in enumerate(self._rank(query), start=1):
            mark = "*" if pos <= self.top_n else " "
            found_by = "+".join(names[i] for i in sorted(srcs))
            text = doc.page_content[:60].replace("\n", " ")
            print(f"{pos:>2}{mark} {score:>8.4f}  p{doc.metadata.get('page_number')}  {found_by:<24} {text}")