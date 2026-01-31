import json
import os
import time
from datetime import datetime
from .embedding_util import get_embedding, cosine_similarity
from .importance_llm import get_importance_score

class MemoryStore:
    def __init__(self, memory_file= r"D:\SelfWorkCode\AdaP-CoIS\my_data\486_PlannerAgent_0709.json", decay_rate=0.01, log_file="memory_retrieval.log", result_json="memory_retrieval_results_0711.json"):
        self.memory_file = memory_file
        self.decay_rate = decay_rate
        self.log_file = log_file
        self.result_json = result_json
        self.memories = self.load_memory()

    def load_memory(self):
        if os.path.exists(self.memory_file):
            with open(self.memory_file, "r", encoding="utf-8") as f:
                return json.load(f)
        return []

    def save_memory(self):
        with open(self.memory_file, "w", encoding="utf-8") as f:
            json.dump(self.memories, f, ensure_ascii=False, indent=2)

    def add_or_update(self, record):
        now = time.time()
        for mem in self.memories:
            if mem["id"] == record["id"]:
                mem.update(record)
                mem["last_access"] = now
                self.save_memory()
                return
        record["last_access"] = now
        record["embedding"] = get_embedding(record["instruction"])
        record["importance"] = get_importance_score(record)
        self.memories.append(record)
        self.save_memory()

    def score_recency(self, mem):
        hours_passed = (time.time() - mem.get("last_access", time.time())) / 3600
        return (1 - self.decay_rate) ** hours_passed

    def score_relevance(self, query_emb, mem_emb):
        return max(cosine_similarity(query_emb, mem_emb), 0)

    def retrieve(self, query_instruction, top_k=3):
        query_emb = get_embedding(query_instruction)
        scored = []
        log_lines = []
        for mem in self.memories:
            imp = mem.get("importance", 0.5)
            rec = self.score_recency(mem)
            rel = self.score_relevance(query_emb, mem.get("embedding", query_emb))
            score = (imp + rec + rel) / 3
            scored.append({
                "id": mem.get("id"),
                "instruction": mem.get("instruction"),
                "input": mem.get("input", ""),
                "output": mem.get("output", ""),
                "category": mem.get("category", ""),
                "subcategory": mem.get("subcategory", ""),
                "domain": mem.get("domain", ""),
                "complexity": mem.get("complexity", ""),
                "importance": imp,
                "recency": rec,
                "relevance": rel,
                "score": score
            })
            log_line = (
                f"Memory ID: {mem.get('id')} | Importance: {imp:.4f} | Recency: {rec:.4f} | Relevance: {rel:.4f} | Final Score: {score:.4f}\n"
                f"Instruction: {mem.get('instruction')}\n"
            )
            print(log_line)
            log_lines.append(log_line)
        # Sort by score
        scored.sort(key=lambda x: x["score"], reverse=True)
        # Write log
        with open(self.log_file, "a", encoding="utf-8") as logf:
            logf.write(f"==== Retrieval at {datetime.now().isoformat()} for query: {query_instruction} ====" + "\n")
            for line in log_lines:
                logf.write(line)
            logf.write("\n")
        # Write JSON result (only the specified fields)
        with open(self.result_json, "w", encoding="utf-8") as jf:
            json.dump(scored, jf, ensure_ascii=False, indent=2)
        # Return top-k memories (full memory dicts)
        top_ids = set(x["id"] for x in scored[:top_k])
        return [mem for mem in self.memories if mem["id"] in top_ids]

    def update_access_time(self, mem_id):
        for mem in self.memories:
            if mem["id"] == mem_id:
                mem["last_access"] = time.time()
        self.save_memory() 