import json
import numpy as np
import scipy.sparse as sp
import scipy.linalg as spl  # 用于QR分解
from scipy.sparse.linalg import cg, LinearOperator
import matplotlib.pyplot as plt
from matplotlib import rcParams
from collections import defaultdict
from tqdm import tqdm
import os
import time

# ============================
# 配置区
# ============================
HYPERGRAPH_FILE = "../../cond_mat/cond_mat_hypergraph.json"  # 超图文件
DATASET_TAG = "cond-mat"                                  # legend 内标注

GAMMAS = np.linspace(0.02, 0.95, 40)                   # gamma 扫描区间

# [Hutch++ 优化]
# 标准 Hutchinson 需要较多样本才能收敛，Hutch++ 利用低秩近似降噪，
# 只需要约 1/3 到 1/2 的样本量即可达到更高精度。
# 此处将样本数从 25 降低至 12 以实现加速 (12 / 3 = 4, 每个阶段4个向量)。
NSAMPLES = 12                                          

CG_RTL = 1e-5                                          # CG 求解精度
CG_MAXITER = 800

SAVE_BASENAME = "K_gamma_curve_hutchpp"                # 修改文件名以示区别
OUT_DIR = "."                                          # 输出目录
SEED = 0                                               # 固定随机种子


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

    edges = []
    for e in hyperedges:
        members = [node2idx[x] for x in e["members"] if x in node2idx]
        if len(members) >= 2:
            edges.append(members)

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
        w = s - 1  # |E|-1
        for i in range(s):
            u = edge[i]
            for j in range(s):
                if i == j:
                    continue
                v = edge[j]
                weight[(u, v)] += w
                degree[u] += w

    rows, cols, data = [], [], []
    for (u, v), w in weight.items():
        if degree[u] > 0:
            rows.append(u)
            cols.append(v)
            data.append(w / degree[u])

    T = sp.csr_matrix((data, (rows, cols)), shape=(N, N), dtype=np.float64)
    return T


# ============================
# Step 3. Hutch++ 迹估计核心算法
# ============================
def solve_batch(M, B):
    """
    辅助函数：批量求解线性方程组 MX = B
    由于 scipy 的 cg 只能解向量，这里对 B 的每一列循环求解。
    """
    N, k = B.shape
    X = np.zeros((N, k), dtype=np.float64)
    for i in range(k):
        # 使用上一次的解作为 warm start 通常能加速，但随机向量间相关性低，效果有限
        # 这里直接求解
        x, info = cg(M, B[:, i], rtol=CG_RTL, atol=0.0, maxiter=CG_MAXITER)
        X[:, i] = x
    return X

def estimate_kemeny_hutchpp(L, gamma, rng, total_samples):
    """
    使用 Hutch++ 算法估计 K(gamma)
    K(gamma) = tr(A) - 1/gamma, 其中 A = (gamma*I + (1-gamma)L)^(-1)
    """
    N = L.shape[0]
    
    # 定义线性算子 M = gamma*I + (1-gamma)L
    # 使用 LinearOperator 可以避免显式构建稠密矩阵（虽然这里L是稀疏的，M也是稀疏的，但通用性更好）
    I_op = sp.eye(N, format="csr")
    M = gamma * I_op + (1 - gamma) * L
    
    # 确保采样数能被3整除，Hutch++分为3个阶段
    k = max(1, total_samples // 3)
    
    # --- Phase 1: 随机采样与基底生成 (Randomized Low-Rank Approximation) ---
    # 生成随机矩阵 S (Rademacher distribution)
    S = rng.choice([-1.0, 1.0], size=(N, k)).astype(np.float64)
    
    # 计算 AS (这里 A = M^-1)，即求解 M * Y = S
    Y = solve_batch(M, S)
    
    # 正交化 Y 得到 Q (QR分解)
    Q, _ = spl.qr(Y, mode='economic')
    
    # --- Phase 2: 精确计算低秩部分的迹 ---
    # 计算 Z = AQ = M^-1 Q
    Z = solve_batch(M, Q)
    
    # tr(Q^T A Q) = tr(Q^T Z) = sum(Q * Z)
    tr_exact = np.sum(Q * Z)
    
    # --- Phase 3: 随机估计残差部分的迹 ---
    # 生成随机矩阵 G
    G = rng.choice([-1.0, 1.0], size=(N, k)).astype(np.float64)
    
    # 计算投影后的 G: G_perp = (I - QQ^T)G = G - Q(Q^T G)
    G_perp = G - Q @ (Q.T @ G)
    
    # 计算 A * G_perp: W = M^-1 G_perp
    W = solve_batch(M, G_perp)
    
    # 再次投影: W_perp = (I - QQ^T)W
    W_perp = W - Q @ (Q.T @ W)
    
    # Hutchinson 估计残差迹: (1/k) * tr(G^T W_perp)
    # 实际上等于 (1/k) * sum(G * W_perp)
    tr_res = np.sum(G * W_perp) / k
    
    # 总迹估计
    trace_est = tr_exact + tr_res
    
    # 计算 Kemeny 常数
    K = trace_est - 1.0 / gamma
    return K


# ============================
# Step 4. 绘图
# ============================
def plot_k_curve(gammas, Ks, tag, save_basename, out_dir="."):
    setup_paper_style()
    fig, ax = plt.subplots(figsize=(6.2, 4.6))

    ax.plot(
        gammas, Ks,
        marker='o',
        linestyle='-',
        linewidth=2.4,
        markersize=5.5,
        color='#D62728', # 使用不同颜色区分（Hutch++ 常用红色对比）
        markeredgecolor='white',
        markeredgewidth=0.8,
        alpha=0.95,
        label=r"$K(\gamma)$ (Hutch++)",
        zorder=5
    )

    ax.set_xlabel(r"$\gamma$")
    ax.set_ylabel(r"$K(\gamma)$")

    ax.grid(True, which="major", linestyle="--", linewidth=0.8, color="#DDDDDD", alpha=0.8)

    leg = ax.legend(
        title=tag,
        loc="best",
        frameon=True,
        fancybox=False,
        edgecolor="black",
        framealpha=1.0,
        borderpad=0.6,
        handlelength=2.8
    )
    title = leg.get_title()
    title.set_fontsize(18)
    leg.get_frame().set_linewidth(1.2)

    ax.margins(x=0.02)
    ax.tick_params(pad=6)

    png_path = os.path.join(out_dir, f"{save_basename}.png")
    pdf_path = os.path.join(out_dir, f"{save_basename}.pdf")
    plt.savefig(png_path)
    plt.savefig(pdf_path)
    plt.show()


def main():
    rng = np.random.default_rng(SEED)

    N, hyperedges = load_hypergraph(HYPERGRAPH_FILE)

    print("Building transition matrix...")
    T = build_transition_matrix(N, hyperedges)

    # 随机游走拉普拉斯
    L = sp.eye(N, format="csr", dtype=np.float64) - T

    # ================= 计时与计算 =================
    print(f"\n[Timing Started] Calculating K(gamma) using Hutch++ for {len(GAMMAS)} points...")
    print(f"Algorithm: Hutch++, Samples: {NSAMPLES} (Reduced from original for speedup)")
    
    start_time = time.time()

    Ks = []
    # 使用 Hutch++ 替代原有的 estimate_kemeny
    for g in tqdm(GAMMAS, desc="Computing K(gamma)"):
        Ks.append(estimate_kemeny_hutchpp(L, g, rng=rng, total_samples=NSAMPLES))

    end_time = time.time()
    elapsed_seconds = end_time - start_time
    
    hours, rem = divmod(elapsed_seconds, 3600)
    minutes, seconds = divmod(rem, 60)
    
    print("-" * 50)
    print(f"✅ Calculation Finished (Hutch++)!")
    print(f"Total Time: {elapsed_seconds:.4f} seconds")
    print(f"Formatted : {int(hours)}h {int(minutes)}m {seconds:.2f}s")
    print(f"Avg Time  : {elapsed_seconds / len(GAMMAS):.4f} seconds per gamma")
    print("-" * 50)

    Ks = np.array(Ks, dtype=np.float64)

    os.makedirs(OUT_DIR, exist_ok=True)

    np.save(os.path.join(OUT_DIR, "gammas_hutchpp.npy"), GAMMAS)
    np.save(os.path.join(OUT_DIR, "K_values_hutchpp.npy"), Ks)
    np.save(os.path.join(OUT_DIR, "num_nodes.npy"), np.array([N], dtype=np.int64))

    meta = {
        "dataset": DATASET_TAG,
        "method": "Hutch++",
        "hypergraph_file": HYPERGRAPH_FILE,
        "num_nodes": int(N),
        "gamma_min": float(GAMMAS.min()),
        "gamma_max": float(GAMMAS.max()),
        "num_gamma": int(len(GAMMAS)),
        "nsamples": int(NSAMPLES),
        "cg_rtol": float(CG_RTL),
        "cg_maxiter": int(CG_MAXITER),
        "seed": int(SEED),
        "timestamp": time.time(),
        "total_computation_time_sec": float(elapsed_seconds)
    }
    with open(os.path.join(OUT_DIR, "meta_hutchpp.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    plot_k_curve(GAMMAS, Ks, DATASET_TAG, SAVE_BASENAME, OUT_DIR)


if __name__ == "__main__":
    main()