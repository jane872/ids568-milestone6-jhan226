# agent_controller.py（稳定简化版）
import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
from tools import RetrieverTool, SummarizerTool
from CONFIG import CONFIG

class MultiToolAgent:
    def __init__(self):
        # 初始化工具
        self.retriever = RetrieverTool()
        self.summarizer = SummarizerTool()
        self.tools = {"retriever": self.retriever, "summarizer": self.summarizer}

        # 初始化 LLM（复用配置，禁用冗余警告）
        self.tokenizer = AutoTokenizer.from_pretrained(
            CONFIG["llm_model_name"],
            local_files_only=True,
            trust_remote_code=True
        )
        self.llm = AutoModelForCausalLM.from_pretrained(
            CONFIG["llm_model_name"],
            quantization_config=CONFIG["quantization_config"],
            device_map=CONFIG["device_map"],
            local_files_only=True,
            trust_remote_code=True
        )
        self.llm.generation_config = GenerationConfig(
            max_new_tokens=CONFIG["agent_llm_max_new_tokens"],
            do_sample=False,
            pad_token_id=self.tokenizer.eos_token_id
        )

    def run_task(self, task: str):
        """单步执行，不做多轮循环，减少卡死概率"""
        print(f"🔹 Processing task: {task[:50]}...")
        context = {}
        decision = self._simple_decision(task)

        # 执行工具调用
        if decision["tool_name"] == "retriever":
            print("🔹 Calling RetrieverTool...")
            result = self.retriever.run(query=task)
            context["retrieval"] = result
        elif decision["tool_name"] == "summarizer":
            print("🔹 Calling SummarizerTool...")
            text = task
            if "retrieval" in context:
                text = " ".join([r["chunk_content"] for r in context["retrieval"]["retrieval_results"]])
            result = self.summarizer.run(text=text, summary_type="concise")
            context["summary"] = result

        # 直接生成答案（不做多轮推理）
        print("🔹 Generating final answer...")
        prompt = f"""
        Task: {task}
        Context: {json.dumps(context, ensure_ascii=False)}
        Answer concisely in 1-2 sentences.
        """
        inputs = self.tokenizer(prompt, return_tensors="pt").to(CONFIG["device_map"])
        outputs = self.llm.generate(**inputs)
        answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
        return answer, {}

    def _simple_decision(self, task: str):
        """极简决策，不依赖 LLM 推理，直接按关键词匹配，避免卡死"""
        if "retrieve" in task.lower() or "search" in task.lower():
            return {"tool_name": "retriever", "reason": "Task requires document retrieval"}
        elif "summarize" in task.lower() or "summary" in task.lower():
            return {"tool_name": "summarizer", "reason": "Task requires text summarization"}
        else:
            return {"tool_name": None, "reason": "Task can be answered directly"}