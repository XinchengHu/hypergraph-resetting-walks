import json
import matplotlib.pyplot as plt
import numpy as np
from collections import Counter
import os

# ================= 配置区 =================
INPUT_FILE = 'math_ph_hypergraph.json'
SAVE_NAME = 'fig_14_hyperedge_distribution'
# ==========================================

def load_data():
    if not os.path.exists(INPUT_FILE):
        print(f"错误：找不到 {INPUT_FILE}，请先运行数据构建程序。")
        return None
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data['hyperedges']

def calculate_distribution(hyperedges):
    # 提取每篇论文的作者数 (超边大小)
    sizes = [len(edge['members']) for edge in hyperedges]
    
    # 统计
    cnt = Counter(sizes)
    total = len(sizes)
    
    # 排序
    x = sorted(cnt.keys())
    y = [cnt[k]/total for k in x]
    return x, y

def setup_paper_style():
    """配置符合计算机顶会的绘图风格 (Times New Roman + Math)"""
    plt.rcParams.update({
        # 1. 字体设置
        #'font.family': 'serif',
        #'font.serif': ['Times New Roman'],  # 强制使用新罗马
        #'mathtext.fontset': 'stix',         # 数学公式使用 STIX 字体 (与 Times 风格一致)
        
        # 2. 字号设置
        'font.size': 14,
        'axes.labelsize': 16,
        'xtick.labelsize': 14,
        'ytick.labelsize': 14,
        
        # 3. 线条与刻度
        'axes.linewidth': 1.5,
        'xtick.major.width': 1.5,
        'ytick.major.width': 1.5,
        'xtick.direction': 'in',            # 刻度朝内
        'ytick.direction': 'in',
        'xtick.top': True,                  # 上方显示刻度
        'ytick.right': True,                # 右侧显示刻度
        
        # 4. 输出设置
        'figure.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.05
    })

def plot_graph(x, y):
    setup_paper_style()
    
    # 6x4.5 英寸是典型的单栏插图尺寸
    fig, ax = plt.subplots(figsize=(6, 4.5))
    
    # === 绘制散点 (Log-Log) ===
    # 使用红色实心圆点，带白色描边（增加对比度，防止重叠时糊成一片）
    ax.loglog(x, y, 'o', 
              color='#D62728',       # 经典的学术红
              markeredgecolor='white',
              markeredgewidth=0.8,
              markersize=7, 
              alpha=0.9,
              zorder=10)             # 确保点在网格之上

    # === 坐标轴标签 (LaTeX 格式公式) ===
    # 使用 r'$...$' 包裹公式
    ax.set_xlabel(r'$|E_{\alpha}|$')
    ax.set_ylabel(r'$p(|E_{\alpha}|)$')
    
    # === 标注 (Annotation) ===
    # 在右上角标注数据集名称，Times New Roman 字体
    ax.text(0.95, 0.95, 'math-ph', 
            transform=ax.transAxes, 
            fontsize=16, 
            fontweight='normal',    # Times New Roman 不建议用 bold，除非必要
            verticalalignment='top', 
            horizontalalignment='right',
            bbox=dict(boxstyle='square,pad=0.4', fc='white', ec='black', lw=1.2))

    # === 网格线 ===
    # 灰色虚线网格，显得干净
    ax.grid(True, which="major", ls="--", color='#DDDDDD', lw=1.0)
    
    # === 范围微调 ===
    if x:
        ax.set_xlim(min(x)*0.8, max(x)*1.5)
        # y轴通常不需要设限，自动即可，或者留一点余地
        
    # === 保存 ===
    plt.savefig(f'{SAVE_NAME}.pdf')
    plt.savefig(f'{SAVE_NAME}.png')
    
    print(f"绘图完成！")
    print(f"矢量图: {SAVE_NAME}.pdf (请使用此文件插入论文)")
    print(f"预览图: {SAVE_NAME}.png")
    plt.show()

if __name__ == "__main__":
    edges = load_data()
    if edges:
        x, y = calculate_distribution(edges)
        if x:
            plot_graph(x, y)
        else:
            print("数据为空，无法绘图")