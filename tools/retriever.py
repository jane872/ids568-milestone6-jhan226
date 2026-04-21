from sentence_transformers import SentenceTransformer
import faiss
import os
import numpy as np
from CONFIG import CONFIG
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

class RetrieverTool:
    """Retriever Tool: Reuse Part 1's RAG retrieval logic, adapted for Agent calls.
    Function: Retrieve relevant document chunks from local documents based on user queries."""
    
    def __init__(self):
        # Initialize embedding model (reuse Part 1's configuration)
        self.embedding_model = SentenceTransformer(
            CONFIG["embedding_model"],
            local_files_only=True  # Avoid re-downloading models
        )
        # Initialize text splitter (reuse Part 1's parameters)
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CONFIG["chunk_size"],
            chunk_overlap=CONFIG["chunk_overlap"]
        )
        # Load or build FAISS vector index (reuse Part 1's logic)
        self.index = self._load_or_build_index()
        # Load document chunks (for matching retrieval results)
        self.document_chunks = self._load_document_chunks()

    def _load_document_chunks(self):
        """Load documents from ./documents and split into chunks (reused from Part 1)"""
        document_chunks = []
        if not os.path.exists(CONFIG["document_dir"]):
            os.makedirs(CONFIG["document_dir"])
        # Load all .txt documents in the directory
        for filename in os.listdir(CONFIG["document_dir"]):
            if filename.endswith(".txt"):
                loader = TextLoader(
                    os.path.join(CONFIG["document_dir"], filename),
                    encoding="utf-8"
                )
                documents = loader.load()
                chunks = self.text_splitter.split_documents(documents)
                document_chunks.extend([chunk.page_content for chunk in chunks])
        return document_chunks

    def _load_or_build_index(self):
        """Load existing FAISS index or build a new one (reused from Part 1)"""
        if os.path.exists(CONFIG["faiss_index_path"]):
            index = faiss.read_index(CONFIG["faiss_index_path"])
        else:
            # Build index if it does not exist
            chunks = self._load_document_chunks()
            if not chunks:
                raise ValueError("No document chunks found! Place at least one .txt file in ./documents.")
            # Encode chunks into embeddings
            embeddings = self.embedding_model.encode(chunks, convert_to_tensor=False)
            # Initialize FAISS index (L2 distance)
            index = faiss.IndexFlatL2(embeddings.shape[1])
            index.add(np.array(embeddings))
            # Save index to local file
            faiss.write_index(index, CONFIG["faiss_index_path"])
        return index

    def run(self, query: str, return_scores: bool = True):
        """
        Agent call interface: Execute retrieval and return results in Agent-friendly format.
        :param query: Query string input by Agent (task-related question)
        :param return_scores: Whether to return relevance scores
        :return: Dict with retrieval results and metadata (easy for Agent to use)
        """
        # Generate query embedding
        query_embedding = self.embedding_model.encode([query], convert_to_tensor=False)
        # Retrieve top-k results
        distances, indices = self.index.search(query_embedding, CONFIG["top_k_retrieval"])
        # Organize results (filter results below relevance threshold)
        results = []
        for i, idx in enumerate(indices[0]):
            # Normalize distance to relevance score (0-1, higher = more relevant)
            relevance_score = 1 - (distances[0][i] / np.max(distances[0])) if np.max(distances[0]) != 0 else 0.0
            if relevance_score >= CONFIG["tool_relevance_threshold"]:
                results.append({
                    "chunk_content": self.document_chunks[idx],
                    "relevance_score": round(relevance_score, 3),
                    "chunk_index": idx,
                    "source": f"Document chunk {idx + 1}"
                })
        # Return standardized results
        return {
            "tool_name": "RetrieverTool",
            "query": query,
            "retrieval_results": results,
            "has_relevant_results": len(results) > 0,
            "metadata": {
                "top_k": CONFIG["top_k_retrieval"],
                "relevance_threshold": CONFIG["tool_relevance_threshold"],
                "total_chunks": len(self.document_chunks)
            }
        }

    def describe(self):
        """Tool description: For Agent's decision-making (expose tool function clearly)"""
        return (
            "RetrieverTool: Retrieves relevant content from local .txt documents in ./documents directory. "
            "Use this tool when the task requires factual information, document-specific content, or when existing context is insufficient. "
            "Input: A query string (task-related question). "
            "Output: A list of relevant document chunks with relevance scores (scores ≥ 0.7 are valid). "
            "If no valid results are returned, the task may not require retrieval or the document lacks relevant information."
        )