# agent_evaluation.py（极简执行版）
from agent_controller_part2 import MultiToolAgent
from CONFIG import CONFIG
import json
import time

def main():
    # 3个超简化任务，避免多步骤卡死
    tasks = [
        "Retrieve 8-bit quantization info, explain its memory benefit for 7B models.",
        "Retrieve Metal acceleration info, give a 1-sentence summary.",
        "Retrieve RAG pipeline core function, answer concisely."
    ]

    print("="*60)
    print("Starting simplified evaluation (3 tasks, low complexity)")
    print("="*60)

    agent = MultiToolAgent()
    results = []

    for idx, task in enumerate(tasks, 1):
        print(f"\nTask {idx}/{len(tasks)}")
        start = time.time()
        answer, _ = agent.run_task(task)
        elapsed = round(time.time() - start, 2)

        print(f"✅ Completed in {elapsed}s")
        print(f"Answer: {answer[:150]}...\n")
        results.append({"task": task, "answer": answer, "time": elapsed})

    # 保存结果
    with open("./evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("\n" + "="*60)
    print("All tasks completed! Results saved to evaluation_results.json")

if __name__ == "__main__":
    main()