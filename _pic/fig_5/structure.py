import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
import random
from collections import defaultdict, Counter

# ================= 配置区 (ICML 风格) =================
plt.rcParams.update({
    # 字体设置: Times New Roman + STIX (标准学术风格)
    #'font.family': 'serif',
    #'font.serif': ['Times New Roman'],
    #'mathtext.fontset': 'stix',
    
    # 字号设置
    'font.size': 14,
    'axes.labelsize': 16,
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
    'legend.fontsize': 13,
    
    # 线条与刻度
    'lines.linewidth': 1.5,
    'axes.linewidth': 1.2,
    'xtick.major.width': 1.2,
    'ytick.major.width': 1.2,
    'xtick.direction': 'in',  # 刻度朝内
    'ytick.direction': 'in',
    'xtick.top': True,        # 显示上刻度
    'ytick.right': True,      # 显示右刻度
    
    # 输出设置
    'figure.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05
})

# 实验参数
N_NODES = 30
NUM_TRIALS = 20  # 重复次数

def simulate_evolution():
    """ 模拟演化过程 (N=30) """
    G = nx.cycle_graph(N_NODES)
    metrics_counts = defaultdict(list)
    metrics_jaccards = defaultdict(list)
    l_steps = []
    
    # 准备所有可能的边
    all_possible_edges = set()
    for u in range(N_NODES):
        for v in range(u + 1, N_NODES):
            all_possible_edges.add((u, v))
            
    # 移除初始环状网络的边
    current_edges = set(tuple(sorted(e)) for e in G.edges())
    available_edges = list(all_possible_edges - current_edges)
    random.shuffle(available_edges)
    
    while True:
        # 记录当前的边数 (起点是 30)
        num_links = G.number_of_edges()
        l_steps.append(num_links)
        
        # A. 识别超边 (Maximal Cliques)
        cliques = list(nx.find_cliques(G))
        hyperedges = [c for c in cliques if len(c) >= 2]
        sizes = [len(c) for c in hyperedges]
        size_counts = Counter(sizes)
        metrics_counts[3].append(size_counts.get(3, 0))
        metrics_counts[4].append(size_counts.get(4, 0))
        metrics_counts[5].append(size_counts.get(5, 0))
        
        # B. 排名计算
        # 1. 投影网络 (Degree)
        degrees = dict(G.degree())
        # 排序时使用 (degree, node_id) 作为key，确保稳定性
        rank_proj = sorted(degrees.keys(), key=lambda x: (degrees[x], x), reverse=True)
        
        # 2. 超图 (Weighted Degree)
        scores_hyper = defaultdict(float)
        for edge in hyperedges:
            weight = (len(edge) - 1) ** 2
            for node in edge:
                scores_hyper[node] += weight
        rank_hyper = sorted(scores_hyper.keys(), key=lambda x: (scores_hyper[x], x), reverse=True)
        
        # C. Jaccard Index (Top 5, 10, 15)
        for M in [5, 10, 15]:
            set_proj = set(rank_proj[:M])
            set_hyper = set(rank_hyper[:M])
            intersection = len(set_proj.intersection(set_hyper))
            union = len(set_proj.union(set_hyper))
            j = intersection / union if union > 0 else 0
            metrics_jaccards[M].append(j)
        
        # D. 加边
        if not available_edges: break
        new_edge = available_edges.pop()
        G.add_edge(*new_edge)
        
    return l_steps, metrics_counts, metrics_jaccards

def run_experiment():
    print(f"Running simulation ({NUM_TRIALS} trials)...")
    avg_counts = {3: None, 4: None, 5: None}
    avg_jaccards = {5: None, 10: None, 15: None}
    x_axis = None
    
    for i in range(NUM_TRIALS):
        l_steps, counts, jaccards = simulate_evolution()
        
        if x_axis is None:
            x_axis = np.array(l_steps)
            for k in avg_counts: avg_counts[k] = np.zeros_like(x_axis, dtype=float)
            for k in avg_jaccards: avg_jaccards[k] = np.zeros_like(x_axis, dtype=float)
        
        for k in avg_counts: avg_counts[k] += np.array(counts[k])
        for k in avg_jaccards: avg_jaccards[k] += np.array(jaccards[k])
        
    for k in avg_counts: avg_counts[k] /= NUM_TRIALS
    for k in avg_jaccards: avg_jaccards[k] /= NUM_TRIALS
    
    return x_axis, avg_counts, avg_jaccards

def plot_fig_5_final(x, counts, jaccards):
    # 创建画布，共享 X 轴
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8), sharex=True)
    
    # 调整子图间距
    plt.subplots_adjust(hspace=0.08)
    
    # === 上图: 超边数量 ===
    markevery = 15
    ax1.plot(x, counts[3], 'o:', color='#666666', mfc='none', mec='#666666', 
             markevery=markevery, label=r'$|E_\alpha|=3$')
    ax1.plot(x, counts[4], 's:', color='#666666', mfc='none', mec='#666666', 
             markevery=markevery, label=r'$|E_\alpha|=4$')
    ax1.plot(x, counts[5], 'D:', color='#666666', mfc='none', mec='#666666', 
             markevery=markevery, label=r'$|E_\alpha|=5$')

    ax1.set_ylabel('Number of hyperedges')
    ax1.legend(frameon=False, loc='upper left', handlelength=1.5)
    
    # === 下图: Jaccard Index ===
    # M=5 (Blue)
    ax2.plot(x, jaccards[5], '-', color='#1f77b4', lw=1.5, label=r'$M=5$')
    # M=10 (Red)
    ax2.plot(x, jaccards[10], '-', color='#d62728', lw=1.5, label=r'$M=10$')
    # M=15 (Green)
    ax2.plot(x, jaccards[15], '-', color='#2ca02c', lw=1.5, label=r'$M=15$')

    ax2.set_ylabel('Jaccard Index')
    ax2.set_xlabel('Total number of links')
    
    ax2.legend(frameon=False, loc='lower right', handlelength=1.5)
    
    # [关键修改] 设置 X 轴范围从 0 开始
    # 数据 x 从 30 开始，所以 0-30 区间会自动留白
    ax2.set_xlim(0, 450)
    ax2.set_ylim(0.4, 1.02)
    
    # 保存
    plt.savefig('fig_5.png')
    plt.savefig('fig_5.pdf')
    print("绘图完成！已保存为 fig_5.pdf")
    plt.show()

if __name__ == "__main__":
    x_data, counts_data, jaccards_data = run_experiment()
    plot_fig_5_final(x_data, counts_data, jaccards_data)