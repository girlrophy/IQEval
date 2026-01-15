import numpy as np
from openai import OpenAI
import os
import httpx

def get_embedding(text):
    http_client = httpx.Client(timeout=30.0)
    client = OpenAI(
        api_key=os.getenv("DASHSCOPE_API_KEY"),
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        http_client=http_client,
    )
    resp = client.embeddings.create(model="text-embedding-ada-002", input=[text])
    return resp.data[0].embedding

def cosine_similarity(vec1, vec2):
    v1, v2 = np.array(vec1), np.array(vec2)
    return float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)) 