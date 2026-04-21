# -*- coding: utf-8 -*-
# RAG Pipeline Implementation (rag_pipeline.py)
# IDS568 Milestone 6 - RAG & Agentic Pipeline

import os
import time
import torch
import faiss
import numpy as np
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline, GenerationConfig
from langchain.text_splitter import RecursiveCharacterTextSplitter
# Fix 1: Replace LangChain import path to resolve deprecation warning (import from langchain-community)
from langchain_community.document_loaders import TextLoader
from langchain.schema import Document

# --------------------------
# Optimization 1: Disable Unnecessary Warnings (Reduce Log Overhead)
# --------------------------
import warnings
# Block irrelevant warnings to reduce resource consumption
warnings.filterwarnings("ignore", message="Both `max_new_tokens` and `max_length` seem to have been set")
warnings.filterwarnings("ignore", message="The following generation flags are not valid")
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# --------------------------
# 1. Configuration (Optimized: Chunk & Retrieval Settings)
# --------------------------
CONFIG = {
    # Document Processing: Optimize chunk size to reduce chunk quantity
    "chunk_size": 1024,  # Adjust from 512 to 1024 (reduce chunk count)
    "chunk_overlap": 100,  # Corresponding adjustment to ensure context continuity
    "embedding_model": "all-MiniLM-L6-v2",
    
    # Vector Database
    "vector_db_path": "./faiss_index",
    
    # LLM Configuration (Meeting Requirements: 7B Open-Source Instruction Model, Local Deployment)
    "llm_model_name": "Qwen/Qwen2.5-7B-Instruct",
    "llm_device": "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"),
    "max_new_tokens": 512,
    "temperature": 0.1,
    
    # Evaluation Configuration: Reduce top_k to reduce retrieval computation
    "top_k_retrieval": 2,  # Adjust from 3 to 2 (enough for RAG answer quality)
}

# --------------------------
# 2. Document Ingestion & Chunking (Optimized Chunk Size)
# --------------------------
def load_and_chunk_documents(doc_dir: str = "./documents") -> List[Document]:
    """Load documents and split into chunks"""
    documents = []
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CONFIG["chunk_size"],
        chunk_overlap=CONFIG["chunk_overlap"],
        separators=["\n\n", "\n", " ", ""]
    )
    
    # Load all .txt documents in the directory
    for filename in os.listdir(doc_dir):
        if filename.endswith(".txt"):
            loader = TextLoader(os.path.join(doc_dir, filename), encoding="utf-8")
            docs = loader.load()
            chunks = text_splitter.split_documents(docs)
            documents.extend(chunks)
    
    print(f"Loading completed: Total {len(documents)} document chunks")
    return documents

# --------------------------
# 3. Embedding & Vector Index Construction
# --------------------------
class FAISSVectorStore:
    def __init__(self, embedding_model_name: str):
        # Fix 2: Add local_files_only=True to avoid re-downloading the embedding model
        self.embedding_model = SentenceTransformer(embedding_model_name, local_files_only=True)
        self.index = None
        self.documents = []
    
    def build_index(self, documents: List[Document]):
        """Build vector index"""
        self.documents = documents
        texts = [doc.page_content for doc in documents]
        
        # Check if document chunks are empty to avoid shape error caused by empty embeddings
        if not texts:
            print("Warning: No valid document chunks loaded, unable to build vector index (please place txt documents in the ./documents directory)")
            self.index = None
            return
        
        # Generate embeddings
        embeddings = self.embedding_model.encode(texts, convert_to_numpy=True)
        
        # Build FAISS index
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings)
        
        # Save index
        faiss.write_index(self.index, CONFIG["vector_db_path"] + ".index")
        print(f"Vector index built: {len(documents)} chunks, dimension {dimension}")
    
    def load_index(self, index_path: str, documents: List[Document]):
        """Load saved index"""
        self.index = faiss.read_index(index_path)
        self.documents = documents
    
    def retrieve(self, query: str, top_k: int = 3) -> List[Document]:
        """Retrieve relevant documents"""
        # Check if index exists to avoid retrieval error when index is not built
        if self.index is None:
            print("Warning: Vector index not built, unable to perform retrieval (please ensure there are valid txt documents in the ./documents directory)")
            return []
        query_embedding = self.embedding_model.encode([query], convert_to_numpy=True)
        distances, indices = self.index.search(query_embedding, top_k)
        
        # Return matched documents
        retrieved_docs = [self.documents[i] for i in indices[0]]
        return retrieved_docs

# --------------------------
# 4. Local LLM Deployment (Optimized: 8-bit Quantization + Mac Metal Acceleration)
# --------------------------
class LocalLLM:
    def __init__(self, model_name: str, device: str):
        # Fix 3: Add local_files_only=True to avoid re-downloading LLM and tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        # Optimization 2: Enable 8-bit quantization  
        # Optimization 4: Adapt to Mac Metal acceleration (for Apple Silicon chips)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch.float16 if device == "mps" else (torch.bfloat16 if device == "cuda" else torch.float32),
            device_map=device,  # Use specified device (mps/cuda/cpu)
            local_files_only=True,  # Avoid model re-download
            ignore_mismatched_sizes=True,
            quantization_config={"load_in_8bit": True}  
        )
        # Fix generation_config conflict: Bind config to model
        self.generation_config = GenerationConfig(
            max_new_tokens=CONFIG["max_new_tokens"],
            temperature=CONFIG["temperature"],
            do_sample=False,
            pad_token_id=self.tokenizer.eos_token_id,
            max_length=None  # Explicitly cancel max_length to avoid conflict
        )
        self.model.generation_config = self.generation_config  # Bind config to model
        
        # Do not pass generation_config to pipeline, avoid duplicate parameter passing
        self.generator = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tokenizer
        )
    
    def generate(self, prompt: str) -> str:
        """Generate answer"""
        # Use model-bound generation config, no extra parameters needed
        outputs = self.generator(prompt)
        return outputs[0]["generated_text"].replace(prompt, "").strip()

# --------------------------
# 5. RAG Pipeline (Complete Workflow)
# --------------------------
class RAGPipeline:
    def __init__(self):
        # Initialize components
        self.vector_store = FAISSVectorStore(CONFIG["embedding_model"])
        self.llm = LocalLLM(CONFIG["llm_model_name"], CONFIG["llm_device"])
        self.documents = None
    
    def build(self, doc_dir: str = "./documents"):
        """Build RAG pipeline"""
        # 1. Load and chunk documents
        self.documents = load_and_chunk_documents(doc_dir)
        # 2. Build index (empty document chunk check added)
        self.vector_store.build_index(self.documents)
    
    def query(self, user_query: str) -> Dict[str, Any]:
        """Execute RAG query"""
        # Record latency
        start_time = time.time()
        
        # 1. Retrieval (record retrieval latency)
        ret_start = time.time()
        retrieved_docs = self.vector_store.retrieve(user_query, CONFIG["top_k_retrieval"])
        ret_latency = time.time() - ret_start
        
        # 2. Build prompt (handle no retrieval results)
        if not retrieved_docs:
            context = "No relevant documents retrieved"
            prompt = f"""Answer the question based on the following context, do not fabricate information.
Context: {context}
Question: {user_query}
Answer:"""
        else:
            context = "\n".join([doc.page_content for doc in retrieved_docs])
            prompt = f"""Answer the question based on the following context, do not fabricate information.
Context: {context}
Question: {user_query}
Answer:"""
        
        # 3. Generation (record generation latency)
        gen_start = time.time()
        answer = self.llm.generate(prompt)
        gen_latency = time.time() - gen_start
        
        # Total latency
        total_latency = time.time() - start_time
        
        return {
            "query": user_query,
            "context": context,
            "answer": answer,
            "retrieved_docs": [doc.page_content for doc in retrieved_docs],
            "latency": {
                "retrieval": round(ret_latency, 3),
                "generation": round(gen_latency, 3),
                "end_to_end": round(total_latency, 3)
            }
        }

# --------------------------
# 6. Evaluation Module (10 Queries, Precision@k, Latency Measurement)
# --------------------------
def evaluate_rag(rag: RAGPipeline, test_queries: List[str]) -> List[Dict]:
    """Evaluate RAG pipeline"""
    results = []
    for i, query in enumerate(test_queries):
        print(f"\nEvaluation Query {i+1}: {query}")
        result = rag.query(query)
        results.append(result)
        print(f"Answer: {result['answer']}")
        print(f"Latency: {result['latency']}")
    return results

# --------------------------
# 7. Main Program (Executable Directly)
# --------------------------
if __name__ == "__main__":
    # Create necessary directories
    os.makedirs("./documents", exist_ok=True)
    os.makedirs("./agent_traces", exist_ok=True)
    
    # Initialize RAG
    rag = RAGPipeline()
    
    # Build pipeline
    rag.build(doc_dir="./documents")
    
    # 10 test queries 
    test_queries = [
        "What is the main function of RAG?",
        "What are the characteristics of an Agentic AI system?",
        "Why can RAG reduce hallucinations?",
        "What is the role of a vector database in RAG?",
        "What are the common strategies for document chunking?",
        "What are the recommendations for 7B-14B open-source LLMs?",
        "What is the difference between Ollama and vLLM?",
        "What is the complete workflow of retrieval augmentation?",
        "How to evaluate the effectiveness of a RAG system?",
        "How do Agents choose to use tools?"
    ]
    
    # Execute evaluation (check if index exists to avoid error when no documents are present)
    if rag.vector_store.index is not None:
        evaluation_results = evaluate_rag(rag, test_queries)
    else:
        print("\nEvaluation cannot be executed: No valid vector index built, please place at least one txt document in the ./documents directory and run again.")

 