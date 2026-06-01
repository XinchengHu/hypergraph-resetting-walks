import json
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import bicgstab  # 更换为适用于非对称矩阵的求解器
import matplotlib.pyplot as plt
from matplotlib import rcParams
from collections import defaultdict
from tqdm import tqdm
import os
import time

# ============================
# 配置区
# ============================
HYPERGRAPH_FILE = "../../astro_ph/astro_ph_hypergraph.json"   # 超图文件
DATASET_TAG = "astro-ph"                                  # legend 内标注

GAMMAS = np.linspace(0.02, 0.95, 40)                   # gamma 扫描区间
NSAMPLES = 25                                          # Hutchinson 样本数
CG_RTL = 1e-4                                          # 针对大规模矩阵稍微放宽容差以确保收敛
CG_MAXITER = 2000                                      # 增加迭代次数以应对 30,000 节点规模

SAVE_BASENAME = "K_gamma_curve"                        # 会保存 .png 与 .pdf
OUT_DIR = "."                                          # 输出目录
SEED = 0                                               # 固定随机种子保证可复现


# ============================
# 论文级绘图风格（Times New Roman + STIX math）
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
# Step 3. Hutchinson 迹估计 K(gamma)
# 使用 BiCGSTAB 处理非对称矩阵 M
# ============================
def estimate_kemeny(L, gamma, rng):
    N = L.shape[0]
    I = sp.eye(N, format="csr", dtype=np.float64)
    M = gamma * I + (1 - gamma) * L

    trace_est = 0.0
    for _ in range(NSAMPLES):
        z = rng.choice([-1.0, 1.0], size=N).astype(np.float64)
        # 核心改动：使用 bicgstab 替代 cg
        x, info = bicgstab(M, z, rtol=CG_RTL, atol=1e-8, maxiter=CG_MAXITER)
        if info != 0:
            print(f"⚠️ BiCGSTAB not fully converged (info={info}) at gamma={gamma:.4f}")
        trace_est += float(z @ x)

    trace_est /= NSAMPLES
    K = trace_est - 1.0 / gamma
    return K


# ============================
# Step 4. 绘图（保持原有输出）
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
        color='#1F77B4',
        markeredgecolor='white',
        markeredgewidth=0.8,
        alpha=0.95,
        label=r"$K(\gamma)$",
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
    leg.get_title().set_fontsize(18)
    leg.get_frame().set_linewidth(1.2)

    ax.margins(x=0.02)
    ax.tick_params(pad=6)

    png_path = os.path.join(out_dir, f"{save_basename}.png")
    pdf_path = os.path.join(out_dir, f"{save_basename}.pdf")
    plt.savefig(png_path)
    plt.savefig(pdf_path)
    plt.show()

    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")


def main():
    rng = np.random.default_rng(SEED)

    N, hyperedges = load_hypergraph(HYPERGRAPH_FILE)

    print("Building transition matrix...")
    T = build_transition_matrix(N, hyperedges)

    # 随机游走拉普拉斯（非对称）
    L = sp.eye(N, format="csr", dtype=np.float64) - T

    # --- 仅添加这两行 ---
    start_time = time.time() 
    Ks = [estimate_kemeny(L, g, rng=rng) for g in tqdm(GAMMAS, desc="Computing K(gamma)")]
    print(f"\nExecution time: {time.time() - start_time:.2f} seconds")
    # ------------------

    Ks = []
    for g in tqdm(GAMMAS, desc="Computing K(gamma)"):
        Ks.append(estimate_kemeny(L, g, rng=rng))

    Ks = np.array(Ks, dtype=np.float64)

    os.makedirs(OUT_DIR, exist_ok=True)

    # 保存数据
    np.save(os.path.join(OUT_DIR, "gammas.npy"), GAMMAS)
    np.save(os.path.join(OUT_DIR, "K_values.npy"), Ks)
    np.save(os.path.join(OUT_DIR, "num_nodes.npy"), np.array([N], dtype=np.int64))

    # 保存元信息
    meta = {
        "dataset": DATASET_TAG,
        "hypergraph_file": HYPERGRAPH_FILE,
        "num_nodes": int(N),
        "num_hyperedges": int(len(hyperedges)),
        "gamma_min": float(GAMMAS.min()),
        "gamma_max": float(GAMMAS.max()),
        "num_gamma": int(len(GAMMAS)),
        "nsamples": int(NSAMPLES),
        "cg_rtol": float(CG_RTL),
        "cg_maxiter": int(CG_MAXITER),
        "seed": int(SEED),
        "timestamp": time.time()
    }
    with open(os.path.join(OUT_DIR, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("Saved gammas.npy, K_values.npy, num_nodes.npy, meta.json")

    # 绘图
    plot_k_curve(GAMMAS, Ks, DATASET_TAG, SAVE_BASENAME, OUT_DIR)


if __name__ == "__main__":
    main()