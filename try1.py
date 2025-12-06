import requests
import json

url = "https://10.211.49.38:6101/dense_embedding"   

headers = {
    "Authorization": "4ffe96abf5697243b44d13bcbe456935",   # 固定不变
    "Content-Type": "application/json"
}

# 要计算 embedding 的句子（支持一次传多条，批量更快）
texts = [
    "今天天气真好",
    "机器学习是人工智能的一个分支",
    "北京故宫门票多少钱",
    "我喜欢吃火锅和烤串"
]

payload = {
    "texts": texts
}

response = requests.post(url, headers=headers, json=payload)

if response.status_code == 200:
    result = response.json()
    embeddings = result["embeddings"]      # 直接就是列表套列表
    print(f"成功获取 {len(embeddings)} 条向量")
    print(f"每条向量维度：{len(embeddings[0])}")   # 一般是 1024 或 768
    print("第一条向量前10维：", embeddings[0][:10])
else:
    print("出错了！")
    print(response.status_code)
    print(response.text)