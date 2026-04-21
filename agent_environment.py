# agent_environment.py
# Environment configuration for Multi-Tool Agent (slightly different from Part 1)
# Dependencies are consistent with Part 1; add notes for Agent-specific configuration

def print_environment_info():
    """Print Agent environment information (for deployment verification)"""
    import torch
    import transformers
    import sentence_transformers
    import faiss
    import langchain_community
    import bitsandbytes
    
    print("="*60)
    print("Multi-Tool Agent Environment Information")
    print("="*60)
    print(f"Python Version: 3.10 (required, avoid 3.11+)")
    print(f"PyTorch Version: {torch.__version__} (Metal/CUDA compatible)")
    print(f"Transformers Version: {transformers.__version__} (4.41.0 required)")
    print(f"Sentence-Transformers Version: {sentence_transformers.__version__} (2.7.0 required)")
    print(f"FAISS Version: {faiss.__version__} (1.8.0 required)")
    print(f"LangChain-Community Version: {langchain_community.__version__} (0.2.10 required)")
    print(f"Bitsandbytes Version: {bitsandbytes.__version__} (0.43.0 required)")
    print(f"Device: {CONFIG['device_map']} (MPS for Apple Silicon, CPU for Intel/Windows)")
    print(f"LLM Model: {CONFIG['llm_model_name']} (7B open-weight instruct model)")
    print("="*60)

def verify_environment():
    """Verify if the environment meets Agent's requirements"""
    import torch
    import os
    
    # Check Python version
    import sys
    if sys.version_info < (3, 10) or sys.version_info >= (3, 11):
        raise EnvironmentError("Python 3.10 is required (3.11+ has compatibility issues)")
    
    # Check dependencies
    required_deps = {
        "transformers": "4.41.0",
        "sentence_transformers": "2.7.0",
        "langchain_community": "0.2.10",
        "faiss-cpu": "1.8.0",
        "torch": "2.3.0",
        "bitsandbytes": "0.43.0"
    }
    
    for dep, version in required_deps.items():
        try:
            installed = __import__(dep.replace("-", "_"))
            if installed.__version__ != version:
                print(f"Warning: {dep} version {installed.__version__} (required {version})")
        except ImportError:
            raise ImportError(f"{dep} {version} is required. Install with: pip install {dep}=={version}")
    
    # Check document directory
    if not os.path.exists(CONFIG["document_dir"]):
        os.makedirs(CONFIG["document_dir"])
        print(f"Warning: ./documents directory created (place .txt documents here for retrieval)")
    else:
        txt_files = [f for f in os.listdir(CONFIG["document_dir"]) if f.endswith(".txt")]
        if not txt_files:
            print(f"Warning: No .txt documents found in ./documents (retrieval will fail)")
    
    # Check model cache
    model_cache = os.path.expanduser("~/.cache/huggingface/models/")
    if not os.path.exists(model_cache):
        print(f"Note: Model cache directory not found. Models will be downloaded automatically on first run.")
    
    print("Environment verification passed! Agent is ready to run.")

# Run environment verification (execute directly to check environment)
if __name__ == "__main__":
    from CONFIG import CONFIG
    print_environment_info()
    verify_environment()