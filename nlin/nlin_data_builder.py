import json
import requests
import os
import time
from tqdm import tqdm

# ================= 配置区 =================
SOURCE_FILE = 'arxiv-metadata-oai-snapshot.json'
OUTPUT_FILE = 'nlin_hypergraph.json'
TARGET_CATEGORY = 'nlin'

# 限制论文数量（控制超边在"千"的数量级）
# 设为 10000 篇论文，通常会生成 5000-8000 个节点
PAPER_LIMIT = 10000 

# API 配置 (无 Key 模式建议 Batch=16)
API_BATCH_SIZE = 32 
API_URL = "https://api.semanticscholar.org/graph/v1/paper/batch"
# ==========================================

def extract_arxiv_ids():
    """从原始大数据中提取指定领域的 ID"""
    print(f"[Step 1] 扫描 {SOURCE_FILE} 提取 {TARGET_CATEGORY}...")
    ids = []
    try:
        with open(SOURCE_FILE, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    doc = json.loads(line)
                    categories = doc.get('categories', '').split()
                    # 检查是否存在以 'nlin.' 开头的类别
                    if any(cat.startswith(TARGET_CATEGORY + '.') for cat in categories):
                        ids.append(doc['id'])
                        if len(ids) >= PAPER_LIMIT:
                            break
                except Exception as e:
                    continue  # 忽略解析错误的行
    except FileNotFoundError:
        print("❌ 错误：找不到源文件，请确保 arxiv-metadata-oai-snapshot.json 在当前目录。")
        return []
    
    print(f"   共提取 {len(ids)} 个 arXiv ID。")
    return ids

def fetch_metadata(arxiv_ids):
    """调用 API 获取论文标题、作者 ID、h-index"""
    print(f"[Step 2] 调用 Semantic Scholar API 获取元数据...")
    
    # 构造请求 ID 列表
    payloads = [f"ARXIV:{aid}" for aid in arxiv_ids]
    
    # 结果容器
    nodes_registry = {}  # {author_id: {name, h_index}}
    hyperedges = []      # [{paper_id, title, members: [author_ids]}]
    
    # 分批请求
    for i in tqdm(range(0, len(payloads), API_BATCH_SIZE), desc="API Request"):
        batch = payloads[i : i + API_BATCH_SIZE]
        
        try:
            # 请求字段：标题、作者ID、名字、h-index
            params = {"fields": "title,authors.authorId,authors.name,authors.hIndex"}
            resp = requests.post(API_URL, json={"ids": batch}, params=params, timeout=10)
            
            if resp.status_code == 200:
                results = resp.json()
                
                for item in results:
                    # 数据清洗：必须有作者且非空
                    if not item or not item.get('authors'):
                        continue
                    
                    paper_authors = []
                    for auth in item['authors']:
                        aid = auth.get('authorId')
                        if not aid: continue
                        
                        # 1. 注册节点 (作者)
                        if aid not in nodes_registry:
                            nodes_registry[aid] = {
                                "name": auth.get('name', 'Unknown'),
                                "h_index": auth.get('hIndex') if auth.get('hIndex') is not None else 0
                            }
                        
                        paper_authors.append(aid)
                    
                    # 2. 注册超边 (论文) - 至少2人才能构成交互
                    if len(paper_authors) >= 2:
                        hyperedges.append({
                            "paper_id": item.get('paperId'), # S2 ID
                            "title": item.get('title', 'Untitled'),
                            "members": paper_authors # 仅存储 ID 引用
                        })
            
            # 礼貌性延迟，防止封 IP
            time.sleep(1.0)
            
        except Exception as e:
            # 网络错误跳过当前批次
            time.sleep(1)
            continue

    return nodes_registry, hyperedges

def save_hypergraph(nodes, edges):
    """保存为标准 JSON 格式"""
    data = {
        "meta": {
            "timestamp": time.time(),
            "category": TARGET_CATEGORY,
            "description": "Hypergraph: Nodes=Authors, Hyperedges=Papers"
        },
        "stats": {
            "node_count": len(nodes),
            "hyperedge_count": len(edges)
        },
        "nodes": nodes,       # 字典: ID -> Info
        "hyperedges": edges   # 列表: [Edge1, Edge2...]
    }
    
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        
    print(f"\n[Step 3] 超图构建完成！")
    print(f"   📄 文件已保存至: {OUTPUT_FILE}")
    print(f"   🟢 节点数量 (Nodes): {len(nodes)}")
    print(f"   🔗 超边数量 (Hyperedges): {len(edges)}")

if __name__ == "__main__":
    # 1. 获取 ID
    target_ids = extract_arxiv_ids()
    if target_ids:
        # 2. 获取数据并构建结构
        nodes_data, edges_data = fetch_metadata(target_ids)
        # 3. 保存
        save_hypergraph(nodes_data, edges_data)