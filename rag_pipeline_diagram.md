# RAG Pipeline Diagram (rag_pipeline.py)
This document describes the workflow of the RAG pipeline in detail and provides a visual diagram (using Mermaid syntax) to show the logical relationship between each component.

## 1. Pipeline Overview
The RAG pipeline is composed of 5 core components: Document Ingestion & Chunking, Embedding Model, Vector Database, Local LLM, and Evaluation Module. The overall workflow is: **Document Loading → Chunking → Embedding → Vector Index Construction → Query Retrieval → Context Construction → LLM Generation → Result Output**.

## 2. Component Description
### 2.1 Document Ingestion & Chunking
- Function: Load `.txt` documents from the `./documents` directory, split them into fixed-size chunks (to adapt to the embedding model’s input length), and retain context continuity.
- Key Parameters:
  - `chunk_size=1024`: The maximum length of each document chunk (optimized from 512 to reduce chunk quantity)
  - `chunk_overlap=100`: The overlap length between adjacent chunks (ensures no context loss)
- Dependencies: `langchain-community.TextLoader` (document loading), `langchain.text_splitter.RecursiveCharacterTextSplitter` (chunking)

### 2.2 Embedding Model
- Model: `all-MiniLM-L6-v2` (lightweight, fast, suitable for local deployment)
- Function: Convert document chunks and user queries into 384-dimensional vector embeddings (used for similarity retrieval)
- Optimization: `local_files_only=True` (avoids model re-download)
- Dependencies: `sentence_transformers.SentenceTransformer`

### 2.3 Vector Database
- Tool: FAISS (lightweight vector database, suitable for local deployment)
- Function: Store the embeddings of document chunks, build a vector index, and perform similarity retrieval based on user query embeddings.
- Key Operations:
  - Build index: Encode document chunks into embeddings, build an L2 distance index, and save it to `./faiss_index.index`.
  - Retrieval: Retrieve the top-2 most similar document chunks (optimized from top-3) based on the query embedding.
- Dependencies: `faiss-cpu`

### 2.4 Local LLM
- Model: `Qwen/Qwen2.5-7B-Instruct` (7B open-source instruction model, local deployment)
- Function: Generate accurate answers based on the retrieved context and user query (no fabrication of information).
- Optimizations:
  - 8-bit quantization: Reduce memory usage and speed up inference (via `quantization_config={"load_in_8bit": True}`)
  - Mac Metal acceleration: Use Apple Silicon GPU to speed up generation (via `device_map="mps"`)
  - Parameter conflict resolution: Bind `generation_config` to the model to avoid duplicate parameter passing.
- Dependencies: `transformers.AutoTokenizer`, `transformers.AutoModelForCausalLM`, `torch`

### 2.5 Evaluation Module
- Function: Automatically run 10 pre-defined test queries, record the latency of each link (retrieval, generation, end-to-end), and output the generated answer and latency data.
- Test Queries: Cover core RAG and Agent-related questions (e.g., "What is the main function of RAG?", "How do Agents choose to use tools?")

## 3. Pipeline Workflow Diagram (Mermaid)
```mermaid
flowchart TD
    A[Start] --> B[Document Ingestion & Chunking]
    B -->|Load .txt from ./documents, split into chunks| C[Embedding Model]
    C -->|Encode chunks into 384D embeddings| D[Vector Database (FAISS)]
    D -->|Build vector index, save to ./faiss_index.index| E[User Query/Test Query]
    E --> F[Embedding Model]
    F -->|Encode query into embedding| G[Vector Database (FAISS)]
    G -->|Retrieve top-2 relevant chunks| H[Context Construction]
    H -->|Combine retrieved chunks into context| I[Local LLM (Qwen2.5-7B-Instruct)]
    I -->|Generate answer based on context & query| J[Result Output (Answer + Latency)]
    J --> K[Evaluation Module]
    K -->|Record latency, check quality| L[End]
    
    %% Component Notes
    note1[Chunk Size: 1024, Overlap: 100] --> B
    note2[Model: all-MiniLM-L6-v2, 384D Embeddings] --> C
    note3[FAISS Index, Top-k=2] --> D
    note4[Optimizations: 8-bit Quantization + Metal Acceleration] --> I
    note5[10 Test Queries, Latency Recording] --> K
```

## 4. Key Workflow Notes
1. The pipeline is fully executable locally: No proprietary API is used, and all models (embedding + LLM) are deployed locally.
2. Optimization focus: The main optimizations are concentrated on the LLM (quantization + acceleration) and retrieval link (chunk size + top-k adjustment), which effectively reduces running latency.
3. Error handling: The pipeline includes error handling for empty documents (no valid chunks) and vector index non-existence, avoiding runtime crashes.
4. Continuity: After the first query is generated, the pipeline automatically executes the next test query until all 10 queries are completed.
