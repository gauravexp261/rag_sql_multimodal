
from typing import Any
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever


# Custom LLM extractor that mirrors LLMChainExtractor using a Runnable chain internally
class CustomLLMExtractorChain:
    """Extracts relevant portions from documents using an LLM chain."""

    def __init__(self, llm_chain):
        self.llm_chain = llm_chain

    @classmethod
    def from_llm(cls, llm):
        # Same prompt pattern used by LangChain's LLMChainExtractor
        prompt = ChatPromptTemplate.from_template(
            "Given the following question and context, extract any part of the context "
            "*AS IS* that is relevant to answer the question. If none of the context is "
            "relevant return NO_OUTPUT.\n\n"
            "Remember, *DO NOT* edit the extracted parts of the context.\n\n"
            "> Question: {question}\n"
            "> Context:\n>>>\n{context}\n>>>\n"
            "Extracted relevant parts:"
        )
        # create the chain
        llm_chain = prompt | llm | StrOutputParser()
        return cls(llm_chain=llm_chain)

    def compress_documents(self, documents: list[Document], query: str) -> list[Document]:
        compressed = []
        for doc in documents:
            result = self.llm_chain.invoke({"question": query, "context": doc.page_content})
            result = result.strip()
            if result and result != "NO_OUTPUT":
                compressed.append(Document(page_content=result, metadata=doc.metadata))
        return compressed
    
    

# Custom retriever that composes base retrieval with LLM compression
class CustomContextualCompressionRetriever(BaseRetriever):
    """Retriever that compresses documents using a custom LLM extractor chain."""

    base_retriever: BaseRetriever
    base_compressor: Any  # CustomLLMExtractorChain instance

    def _get_relevant_documents(self, query: str) -> list[Document]:
        # Step 1: retrieve documents from the base retriever
        docs = self.base_retriever.invoke(query)
        # Step 2: compress using the LLM extractor
        compressed_docs = self.base_compressor.compress_documents(docs, query)
        return compressed_docs