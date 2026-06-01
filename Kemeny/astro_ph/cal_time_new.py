import json
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import bicgstab, LinearOperator
import matplotlib.pyplot as plt
from matplotlib import rcParams
from collections import defaultdict
from tqdm import tqdm
import os
import time

# ============================
# 配置区
# ============================
HYPERGRAPH_FILE = "../../astro_ph/astro_ph_hypergraph.json"  # 超图文件
DATASET_TAG = "astro-ph"                                  # legend 内标注

GAMMAS = np.linspace(0.02, 0.95, 40)                   # gamma 扫描区间

# [Hutch++ 优化参数]
# 根据论文 Theorem 1.1，Hutch++ 分为三个阶段，总查询次数 m = 3 * k。
# 我们保持总样本数（矩阵向量乘法次数）与之前相当，但精度会显著提升。
NSAMPLES = 12                                          # 必须为3的倍数 (k = 4)
CG_RTL = 1e-4                                          # 针对大规模网络的容差
CG_MAXITER = 1000                                      # 最大迭代次数

SAVE_BASENAME = "K_gamma_curve_hutchpp"                
OUT_DIR = "."                                          
SEED = 0                                               


# ============================
# 论文级绘图风格
# ============================
def setup_paper_style():
    rcParams.update({
        'font.size': 18,
        'axes.labelsize': 20,
        'axes.titlesize': 20,
        'xtick.labelsize': 18,
        'ytick.labelsize': 18,
        'legend.fontsize': 16,
        'axes.linewidth': 1.5,
        'xtick.major.width': 1.3,
        'ytick.major.width': 1.3,
        'xtick.major.size': 6,
        'ytick.major.size': 6,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.top': True,
        'ytick.right': True,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.03,
    })


# ============================
# Step 1. 读取超图
# ============================
def load_hypergraph(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Cannot find hypergraph file: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    hyperedges = data["hyperedges"]
    nodes = list(data["nodes"].keys())
    node2idx = {nid: i for i, nid in enumerate(nodes)}
    N = len(nodes)
    edges = [[node2idx[x] for x in e["members"] if x in node2idx] for e in hyperedges]
    edges = [e for e in edges if len(e) >= 2]
    print(f"Nodes = {N}, Hyperedges = {len(edges)}")
    return N, edges


# ============================
# Step 2. 构造超图随机游走转移矩阵 T
# ============================
def build_transition_matrix(N, hyperedges):
    weight = defaultdict(float)
    degree = np.zeros(N, dtype=np.float64)
    for edge in hyperedges:
        s = len(edge)
        w = s - 1
        for i in range(s):
            u = edge[i]
            for j in range(s):
                if i == j: continue
                v = edge[j]
                weight[(u, v)] += w
                degree[u] += w
    rows, cols, data = [], [], []
    for (u, v), w in weight.items():
        if degree[u] > 0:
            rows.append(u); cols.append(v); data.append(w / degree[u])
    return sp.csr_matrix((data, (rows, cols)), shape=(N, N), dtype=np.float64)


# ============================
# Step 3. Hutch++ 核心实现
# ============================
def solve_batch(M, B):
    """批量求解线性方程组 MX = B，使用更稳健的 bicgstab"""
    N, k = B.shape
    X = np.zeros((N, k), dtype=np.float64)
    for i in range(k):
        # 对非对称拉普拉斯矩阵，bicgstab 比 cg 更可靠
        x, info = bicgstab(M, B[:, i], rtol=CG_RTL, atol=1e-8, maxiter=CG_MAXITER)
        X[:, i] = x
    return X

def estimate_kemeny_hutchpp(L, gamma, rng, m):
    """
    根据论文 Algorithm 1 实现 Hutch++ 迹估计。
    查询总数 m = 3 * k。
    """
    N = L.shape[0]
    I_sp = sp.eye(N, format="csr")
    M = gamma * I_sp + (1 - gamma) * L
    
    k = m // 3
    
    # 1. 采样与生成近似子空间 Q
    # 采样 S (m/3)
    S = rng.choice([-1.0, 1.0], size=(N, k))
    # 求解 Y = A*S (此处 A = M^-1)
    Y = solve_batch(M, S)
    # 计算正交基 Q
    Q, _ = np.linalg.qr(Y)
    
    # 2. 低秩部分 (Adaptive step)
    # 计算 Z = A*Q
    Z = solve_batch(M, Q)
    # tr(Q^T A Q)
    tr_low_rank = np.sum(Q * Z)
    
    # 3. 随机估计部分 (Hutchinson on residue)
    # 采样 G (m/3)
    G = rng.choice([-1.0, 1.0], size=(N, k))
    # 投影 G 得到 G_perp = (I - QQ^T)G
    G_perp = G - Q @ (Q.T @ G)
    # 求解 W = A * G_perp
    W = solve_batch(M, G_perp)
    # 投影 W 得到 W_perp = (I - QQ^T)W
    W_perp = W - Q @ (Q.T @ W)
    # 残差项 tr_res = (1/k) * tr(G^T * W_perp)
    tr_res = np.sum(G * W_perp) / k
    
    trace_est = tr_low_rank + tr_res
    return trace_est - 1.0 / gamma


# ============================
# Step 4. 主程序与绘图
# ============================
def plot_k_curve(gammas, Ks, tag, save_basename, out_dir="."):
    setup_paper_style()
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    ax.plot(gammas, Ks, marker='o', linestyle='-', linewidth=2.4, markersize=5.5,
            color='#D62728', markeredgecolor='white', label=r"$K(\gamma)$ (Hutch++)")
    ax.set_xlabel(r"$\gamma$"); ax.set_ylabel(r"$K(\gamma)$")
    ax.grid(True, linestyle="--", alpha=0.8)
    ax.legend(title=tag).get_frame().set_linewidth(1.2)
    plt.savefig(os.path.join(out_dir, f"{save_basename}.pdf"))
    plt.show()

def main():
    rng = np.random.default_rng(SEED)
    N, hyperedges = load_hypergraph(HYPERGRAPH_FILE)
    T = build_transition_matrix(N, hyperedges)
    L = sp.eye(N, format="csr") - T

    print(f"\n[Hutch++] Computing {len(GAMMAS)} points with total queries m={NSAMPLES}...")
    start_time = time.time()

    Ks = [estimate_kemeny_hutchpp(L, g, rng, NSAMPLES) for g in tqdm(GAMMAS)]

    elapsed = time.time() - start_time
    print(f"\n✅ Finished! Total Time: {elapsed:.2f}s, Avg: {elapsed/len(GAMMAS):.2f}s/pt")

    os.makedirs(OUT_DIR, exist_ok=True)
    np.save(os.path.join(OUT_DIR, "K_values_hutchpp.npy"), np.array(Ks))
    plot_k_curve(GAMMAS, Ks, DATASET_TAG, SAVE_BASENAME, OUT_DIR)

if __name__ == "__main__":
    main()