import json
import pandas as pd
import os
from scipy import stats
from collections import defaultdict

# ================= 配置区 =================
INPUT_FILE = 'cond_mat_hypergraph.json'
TOP_PERCENT = 0.10  # 前 30%
# ==========================================

def load_hypergraph():
    print(f"[Step 1] 加载超图数据: {INPUT_FILE}...")
    if not os.path.exists(INPUT_FILE):
        print("❌ 错误：找不到超图文件，请先运行程序一。")
        return None, None
        
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    nodes = data['nodes']
    edges = data['hyperedges']
    print(f"   加载成功: {len(nodes)} 个节点, {len(edges)} 条超边。")
    return nodes, edges

def calculate_rankings(nodes_dict, hyperedges):
    print(f"[Step 2] 执行两种排序算法...")
    
    # 初始化分数
    score_ours = defaultdict(float)  # 本文方案
    score_base = defaultdict(float)  # 团展开方案
    
    for edge in hyperedges:
        members = edge['members']
        k = len(members)
        
        # 必须有交互
        if k < 2: continue
        
        # === 核心算法差异 ===
        # 1. 本文方案 (Hypergraph RW): 权重 = (k-1)^2
        w_ours = (k - 1) ** 2
        
        # 2. 团展开方案 (Clique Expansion): 权重 = (k-1)
        w_base = (k - 1)
        
        for author_id in members:
            score_ours[author_id] += w_ours
            score_base[author_id] += w_base
            
    # 将分数与节点信息合并
    results = []
    for aid, meta in nodes_dict.items():
        # 如果该作者在有效超边中出现过
        if aid in score_ours:
            results.append({
                "id": aid,
                "name": meta['name'],
                "h_index": meta['h_index'],
                "score_ours": score_ours[aid],
                "score_base": score_base[aid]
            })
            
    return pd.DataFrame(results)

def analyze_and_export(df):
    print(f"[Step 3] 提取 Top {int(TOP_PERCENT*100)}% 并评估...")
    
    # 计算截断数量
    top_n = int(len(df) * TOP_PERCENT)
    print(f"   总人数: {len(df)}, 截取前 {top_n} 名")
    
    # --- 1. 排序并截取 ---
    # 方法 A: Ours
    df_ours = df.sort_values('score_ours', ascending=False).head(top_n).copy()
    df_ours['rank_ours'] = range(1, top_n + 1)
    
    # 方法 B: Baseline
    df_base = df.sort_values('score_base', ascending=False).head(top_n).copy()
    df_base['rank_base'] = range(1, top_n + 1)
    
    # --- 2. 计算 h-index 之和 (影响力验证) ---
    sum_h_ours = df_ours['h_index'].sum()
    sum_h_base = df_base['h_index'].sum()
    
    print("\n" + "="*50)
    print(f"📊 影响力对比 (Top {int(TOP_PERCENT*100)}% h-index 总和)")
    print("="*50)
    print(f"本文方案 (Ours):   {sum_h_ours}")
    print(f"传统方案 (Base):   {sum_h_base}")
    
    if sum_h_ours > sum_h_base:
        print(">> 结论: ✅ 本文方案选出的学者影响力更高。")
    else:
        print(">> 结论: 传统方案选出的学者影响力更高。")

    # --- 3. 计算相似度 ---
    print("\n" + "="*50)
    print("🔗 排名相似度分析")
    print("="*50)
    
    ids_ours = set(df_ours['id'])
    ids_base = set(df_base['id'])
    
    # Jaccard (重叠度)
    intersection = ids_ours.intersection(ids_base)
    union = ids_ours.union(ids_base)
    jaccard = len(intersection) / len(union) if union else 0
    
    print(f"1. 集合重叠度 (Jaccard Index): {jaccard:.4f}")
    print(f"   (共有 {len(intersection)} 人同时出现在两个名单中)")
    
    # Kendall's Tau (排序一致性) - 仅计算重叠部分
    if len(intersection) > 10:
        sub_ours = df_ours.set_index('id').loc[list(intersection)]
        sub_base = df_base.set_index('id').loc[list(intersection)]
        
        tau, _ = stats.kendalltau(sub_ours['rank_ours'], sub_base['rank_base'])
        print(f"2. 排序一致性 (Kendall's Tau): {tau:.4f}")
        print("   (范围 -1 到 1，越接近 1 表示两者的内部排序越像)")

    # --- 4. 保存表格 ---
    # 只保存要求的字段
    cols = ['id', 'name', 'h_index', 'score_ours']
    df_ours[cols].to_csv('cond_mat_top_nodes_ours.csv', index=False)
    
    cols_base = ['id', 'name', 'h_index', 'score_base']
    df_base[cols_base].to_csv('cond_mat_top_nodes_base.csv', index=False)
    
    print(f"\n[Step 4] 结果已保存:")
    print("   - cond_mat_top_nodes_ours.csv")
    print("   - cond_mat_top_nodes_base.csv")

if __name__ == "__main__":
    # 加载
    nodes, edges = load_hypergraph()
    
    if nodes and edges:
        # 计算
        df_all = calculate_rankings(nodes, edges)
        # 分析与导出
        analyze_and_export(df_all)