import json
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict
import os

# ================= 配置区 =================
INPUT_FILE = 'astro_ph_hypergraph.json'
SAVE_NAME = 'fig_15_ranking_comparison'
# ==========================================

def load_data():
    if not os.path.exists(INPUT_FILE):
        print(f"错误：找不到 {INPUT_FILE}")
        return None
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data['hyperedges']

def calculate_normalized_scores(hyperedges):
    """
    计算两种随机游走的稳态概率分布，并进行最大值归一化
    """
    print("正在计算节点分数...")
    
    raw_p = defaultdict(float) # Hypergraph (k-1)^2
    raw_q = defaultdict(float) # Projected (k-1)
    
    for edge in hyperedges:
        members = edge['members']
        k = len(members)
        if k < 2: continue
        
        w_p = (k - 1) ** 2
        w_q = (k - 1)
        
        for node_id in members:
            raw_p[node_id] += w_p
            raw_q[node_id] += w_q
            
    if not raw_p: return [], []

    nodes = list(raw_p.keys())
    max_p = max(raw_p.values())
    max_q = max(raw_q.values())
    
    y_values = [raw_p[n] / max_p for n in nodes] 
    x_values = [raw_q[n] / max_q for n in nodes] 
    
    return x_values, y_values

def setup_paper_style():
    """设置顶会论文绘图风格"""
    plt.rcParams.update({
        #'font.family': 'serif',
        #'font.serif': ['Times New Roman'],
        #'mathtext.fontset': 'stix',
        'font.size': 14,
        'axes.labelsize': 16,
        'xtick.labelsize': 14,
        'ytick.labelsize': 14,
        'axes.linewidth': 1.2,
        'xtick.major.width': 1.2,
        'ytick.major.width': 1.2,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.top': True,
        'ytick.right': True,
        'figure.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.05
    })

def plot_comparison(x, y):
    setup_paper_style()
    
    # 正方形画布
    fig, ax = plt.subplots(figsize=(6, 4.5))
    
    # === 绘制散点 ===
    ax.scatter(x, y, 
               s=4, 
               c='black', 
               marker='o', 
               alpha=0.6, 
               edgecolors='none')

    # === 辅助线 ===
    ax.axvline(x=0.5, color='black', linestyle='-', linewidth=0.8, alpha=0.5)
    ax.axhline(y=0.5, color='black', linestyle='-', linewidth=0.8, alpha=0.5)

    # === 坐标轴标签 (LaTeX) ===
    ax.set_xlabel(r'$q_i^{(\infty)} / \max_j q_j^{(\infty)}$')
    ax.set_ylabel(r'$p_i^{(\infty)} / \max_j p_j^{(\infty)}$')
    
    # === 范围设置 ===
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    
    # === [修改点] 标注数据集 (带方框) ===
    ax.text(0.95, 0.95, 'astro-ph', 
            transform=ax.transAxes, 
            fontsize=16, 
            fontweight='normal',
            verticalalignment='top', 
            horizontalalignment='right',
            # 添加 bbox 参数实现方框效果
            bbox=dict(boxstyle='square,pad=0.4', fc='white', ec='black', lw=1.2))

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
        x, y = calculate_normalized_scores(hyperedges)
        if x:
            print(f"包含节点数: {len(x)}")
            plot_comparison(x, y)
        else:
            print("数据为空，无法绘图。")