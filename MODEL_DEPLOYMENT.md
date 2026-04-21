# Model Deployment Guide for RAG Pipeline
## 1. Deployment Overview
This document details the deployment steps, environment configuration, and common problem solutions for the RAG pipeline’s core models (embedding model + LLM). The deployment goal is to realize local deployment of all models (no network dependency after model download) and ensure the pipeline runs stably and efficiently.

## 2. Pre-Requisites
### 2.1 Hardware Requirements
| Hardware Type | Minimum Requirement | Recommended Requirement |
|---------------|---------------------|-------------------------|
| CPU | Intel i5/M1 or above | Intel i7/M2 or above |
| Memory | 16GB RAM | 32GB RAM |
| GPU | None (CPU fallback) | Apple Silicon / NVIDIA CUDA (Windows/Linux) |
| Disk Space | ≥20GB (for model storage) | ≥30GB (reserve space for document storage and index) |

### 2.2 Software Requirements
- Python Version: 3.10 (compatible with all dependencies, avoid 3.11+ to prevent compatibility issues)
- Virtual Environment: venv (recommended, to avoid dependency conflicts)
- Operating System: macOS (Apple Silicon/Intel), Windows (CPU/CUDA), Linux (CPU/CUDA)

## 3. Deployment Steps
### 3.1 Create & Activate Virtual Environment
1. Open the terminal, enter the project root directory (where `rag_pipeline.py` is located):
   ```bash
   cd /path/to/UIC-ids568-milestone6
   ```
2. Create a virtual environment:
   ```bash
   python3 -m venv venv
   ```
3. Activate the virtual environment:
   - macOS/Linux:
     ```bash
     source venv/bin/activate
     ```
   - Windows (Command Prompt):
     ```bash
     venv\Scripts\activate.bat
     ```

### 3.2 Install Dependencies
Run the following command in the activated virtual environment to install all required dependencies:
```bash
# Install core dependencies
pip install transformers==4.41.0 sentence-transformers==2.7.0 langchain-community==0.2.10 faiss-cpu==1.8.0 torch==2.3.0 numpy==1.26.4

# Install 8-bit quantization dependency (required for LLM optimization)
pip install bitsandbytes==0.43.0
```

### 3.3 Model Download (Automatic, No Manual Operation)
The pipeline is configured with `local_files_only=True` for all models, which means:
1. When running the pipeline for the first time, the models will be automatically downloaded from Hugging Face and saved to the local cache (default path: `~/.cache/huggingface/`).
2. For subsequent runs, the pipeline will directly load the local model (no re-download, saving network resources).

#### Model Details (Auto-Downloaded)
| Model Type | Model Name | Size | Purpose |
|------------|------------|------|---------|
| Embedding Model | all-MiniLM-L6-v2 | ~80MB | Convert documents/queries into vector embeddings |
| LLM | Qwen/Qwen2.5-7B-Instruct | ~13GB (8-bit quantized) | Generate answers based on retrieved context |

### 3.4 Document Preparation
1. Create a `./documents` directory in the project root directory (if it does not exist):
   ```bash
   mkdir ./documents
   ```
2. Place at least one `.txt` document in the `./documents` directory (used for building the vector index). The document content can be any text (e.g., RAG/Agent-related materials, meeting the IDS568 milestone requirements).

### 3.5 Run the Pipeline (Deploy & Test)
After completing the above steps, run the pipeline directly:
```bash
python3 rag_pipeline.py
```

#### Deployment Success Criteria
- The embedding model loads successfully (ignore the `embeddings.position_ids | UNEXPECTED` prompt).
- The LLM loads successfully (no `unexpected keyword argument` errors).
- Document chunks are loaded and the vector index is built successfully (output: "Loading completed: Total X document chunks" and "Vector index built: X chunks, dimension 384").
- The pipeline automatically starts executing test queries (output: "Evaluation Query 1: What is the main function of RAG?").

## 4. Model Optimization Configuration (Already Integrated in Code)
### 4.1 Embedding Model Optimization
- `local_files_only=True`: Avoid model re-download.
- Lightweight model selection: `all-MiniLM-L6-v2` is used (fast inference, small size, suitable for local deployment).

### 4.2 LLM Optimization (Key for Speed)
#### 4.2.1 8-bit Quantization
- Configuration: `quantization_config={"load_in_8bit": True}`
- Effect: Reduce model memory usage by half (from ~26GB to ~13GB), speed up inference by 2-3 times.
- Note: If an error related to `bitsandbytes` occurs, re-install the library: `pip install bitsandbytes --upgrade`.

#### 4.2.2 Mac Metal Acceleration (Apple Silicon Only)
- Configuration: `device_map="mps"`, `dtype=torch.float16`
- Effect: Use Apple Silicon GPU to accelerate LLM generation, speed up by 3-5 times compared to CPU.
- Note: For Intel MacBooks, the pipeline will automatically fall back to CPU (no manual modification required).

#### 4.2.3 Parameter Conflict Resolution
- Bind `generation_config` to the LLM model, avoiding duplicate parameter passing (resolves the "Passing generation_config together with generation-related arguments is deprecated" warning).

## 5. Common Deployment Problems & Solutions
### 5.1 Model Download Failure
- Problem: The model fails to download due to network issues.
- Solution: Manually download the model from Hugging Face and place it in the local cache directory:
  - Embedding Model: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
  - LLM: https://huggingface.co/Qwen/Qwen2.5-7B-Instruct
  - Cache path: `~/.cache/huggingface/models/`

### 5.2 LLM Loading Error ("unexpected keyword argument 'load_in_8bit'")
- Problem: Qwen2.5-7B-Instruct does not support the `load_in_8bit` parameter directly.
- Solution: The code has been optimized to use `quantization_config={"load_in_8bit": True}` (no manual modification required).

### 5.3 Insufficient Memory (Model Parameters Offloaded to Disk)
- Problem: The terminal outputs "Some parameters are on the meta device because they were offloaded to the disk".
- Solution:
  1. Ensure 8-bit quantization is enabled (already configured in the code).
  2. Close other memory-intensive applications (e.g., Xcode, Chrome).
  3. For Intel MacBooks, reduce `max_new_tokens` to 256 (modify `CONFIG["max_new_tokens"]` in the code).

### 5.4 No Valid Vector Index (Evaluation Cannot Be Executed)
- Problem: The terminal outputs "Evaluation cannot be executed: No valid vector index built".
- Solution: Place at least one `.txt` document in the `./documents` directory and re-run the pipeline.

### 5.5 Metal Acceleration Not Taking Effect (Apple Silicon)
- Problem: The LLM still runs on CPU (slow speed).
- Solution: Re-install the Metal-compatible PyTorch version:
  ```bash
  pip uninstall torch
  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
  ```

## 6. Deployment Maintenance
1. Model Update: To update the model, modify the `embedding_model` or `llm_model_name` in the `CONFIG` dictionary (ensure the new model is compatible with the pipeline).
2. Dependency Update: Regularly update dependencies to avoid compatibility issues:
   ```bash
   pip install --upgrade transformers sentence-transformers langchain-community bitsandbytes
   ```
3. Cache Cleanup: If the local cache occupies too much space, delete the `~/.cache/huggingface/models/` directory (models will be re-downloaded on the next run).

## 7. Deployment Summary
The RAG pipeline’s model deployment is fully automated (no manual model configuration required) and optimized for local deployment (lightweight embedding model, 8-bit quantized LLM, Metal acceleration). By following the above steps, you can quickly deploy the pipeline and ensure it runs stably and efficiently. For macOS users (especially Apple Silicon), the pipeline will automatically enable GPU acceleration to achieve the best running effect.