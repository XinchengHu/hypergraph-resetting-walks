import json
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict, Counter
import os

# ================= 配置区 =================
INPUT_FILE = 'astro_ph_hypergraph.json'
SAVE_NAME = 'fig_13_degree_distribution'
# ==========================================

def load_data():
    if not os.path.exists(INPUT_FILE):
        print(f"错误：找不到 {INPUT_FILE}")
        return None
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data['hyperedges']

def calculate_projected_degrees(hyperedges):
    """
    计算投影度 (Projected Degree) k
    定义：节点在投影网络中的邻居数量 (即合作者数量)
    """
    print("正在计算节点度...")
    adjacency = defaultdict(set)
    
    for edge in hyperedges:
        members = edge['members']
        k_size = len(members)
        if k_size < 2: continue
            
        # 团展开 (Clique Expansion)
        for i in range(k_size):
            u = members[i]
            for j in range(i + 1, k_size):
                v = members[j]
                adjacency[u].add(v)
                adjacency[v].add(u)
    
    # 提取度数
    degrees = [len(neighbors) for neighbors in adjacency.values()]
    
    # 统计分布
    cnt = Counter(degrees)
    total = len(degrees)
    
    # 排序用于绘图
    x = sorted(cnt.keys())
    y = [cnt[k]/total for k in x]
    
    return x, y

def setup_paper_style():
    """配置符合计算机顶会的绘图风格 (Times New Roman + Math)"""
    plt.rcParams.update({
        # 字体设置
        #'font.family': 'serif',
        #'font.serif': ['Times New Roman'],
        #'mathtext.fontset': 'stix',
        
        # 字号
        'font.size': 14,
        'axes.labelsize': 16,
        'xtick.labelsize': 14,
        'ytick.labelsize': 14,
        
        # 线条与刻度
        'axes.linewidth': 1.5,
        'xtick.major.width': 1.5,
        'ytick.major.width': 1.5,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.top': True,
        'ytick.right': True,
        
        # 输出
        'figure.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.05
    })

def plot_graph(x, y):
    setup_paper_style()
    
    fig, ax = plt.subplots(figsize=(6, 4.5))
    
    # === 绘制散点 (Log-Log) ===
    # 使用深蓝色实心圆点，与超边分布图(红色)形成对比，但风格保持一致
    ax.loglog(x, y, 'o', 
              color='#1F77B4',       # 经典的学术蓝 (Matplotlib tab:blue)
              markeredgecolor='white',
              markeredgewidth=0.8,
              markersize=7, 
              alpha=0.9,
              zorder=10)

    # === 坐标轴标签 (LaTeX 格式) ===
    # k 表示度，p(k) 表示概率
    ax.set_xlabel(r'$k$')
    ax.set_ylabel(r'$p(k)$')
    
    # === 标注 (Annotation) ===
    ax.text(0.95, 0.95, 'astro-ph', 
            transform=ax.transAxes, 
            fontsize=16, 
            fontweight='normal',
            verticalalignment='top', 
            horizontalalignment='right',
            bbox=dict(boxstyle='square,pad=0.4', fc='white', ec='black', lw=1.2))

    # === 网格线 ===
    ax.grid(True, which="major", ls="--", color='#DDDDDD', lw=1.0)
    
    # === 范围微调 ===
    if x:
        ax.set_xlim(min(x)*0.8, max(x)*1.5)
        # y轴自动
        
    # === 保存 ===
    plt.savefig(f'{SAVE_NAME}.pdf')
    plt.savefig(f'{SAVE_NAME}.png')
    
    print(f"绘图完成！")
    print(f"矢量图: {SAVE_NAME}.pdf")
    print(f"预览图: {SAVE_NAME}.png")
    plt.show()

if __name__ == "__main__":
    hyperedges = load_data()
    if hyperedges:
        x, y = calculate_projected_degrees(hyperedges)
        if x:
            print(f"最大度 (Max Degree): {max(x)}")
            plot_graph(x, y)
        else:
            print("计算出的度分布为空 (可能所有论文都是单作者?)")