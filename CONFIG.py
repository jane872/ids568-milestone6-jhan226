# CONFIG.py 完整兼容版（修复所有导入错误）
import torch

CONFIG = {
    # 模型配置
    "llm_model_name": "Qwen/Qwen2.5-7B-Instruct",
    "quantization_config": {"load_in_8bit": True},
    "device_map": "mps" if torch.backends.mps.is_available() else "cpu",
    "agent_llm_max_new_tokens": 128,

    # 检索配置
    "embedding_model": "all-MiniLM-L6-v2",
    "document_dir": "./documents",
    "faiss_index_path": "./faiss_index.index",
    "chunk_size": 1024,
    "chunk_overlap": 100,
    "top_k_retrieval": 1,
    "tool_relevance_threshold": 0.6,

    # 任务
    "max_task_steps": 2,
    "evaluation_tasks_path": "./tasks.json",
    "trace_save_path": "./traces.json"
}

# 必须加这个！否则 summarizer.py 会报错
AGENT_GENERATION_CONFIG = {
    "max_new_tokens": 128,
    "temperature": 0.1,
    "top_p": 0.9,
    "do_sample": False
}