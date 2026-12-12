import json
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import cg
import matplotlib.pyplot as plt
from matplotlib import rcParams
from collections import defaultdict
from tqdm import tqdm
import os
import time

# ============================
# 配置区
# ============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HYPERGRAPH_FILE = os.path.normpath(os.path.join(BASE_DIR, "../../cs_gr/cs_gr_hypergraph.json"))
DATASET_TAG = "cs.GR"                                  # legend 内标注

GAMMAS = np.linspace(0.02, 0.95, 40)                   # gamma 扫描区间
NSAMPLES = 25                                          # Hutchinson 样本数
CG_RTL = 1e-5                                          # SciPy 新版用 rtol/atol
CG_MAXITER = 800

SAVE_BASENAME = "K_gamma_curve"                        # 会保存 .png 与 .pdf
OUT_DIR = BASE_DIR                                     # 输出到脚本所在目录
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
# ============================
def estimate_kemeny(L, gamma, rng):
    N = L.shape[0]
    I = sp.eye(N, format="csr", dtype=np.float64)
    M = gamma * I + (1 - gamma) * L

    trace_est = 0.0
    for _ in range(NSAMPLES):
        z = rng.choice([-1.0, 1.0], size=N).astype(np.float64)
        x, info = cg(M, z, rtol=CG_RTL, atol=0.0, maxiter=CG_MAXITER)
        if info != 0:
            print(f"⚠️ CG not fully converged (info={info}) at gamma={gamma:.4f}")
        trace_est += float(z @ x)

    trace_est /= NSAMPLES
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

    # ================= 修改区域 Start =================
    print(f"\n[Timing Started] Calculating K(gamma) for {len(GAMMAS)} points...")
    start_time = time.time()  # 记录开始时间

    Ks = []
    for g in tqdm(GAMMAS, desc="Computing K(gamma)"):
        Ks.append(estimate_kemeny(L, g, rng=rng))

    end_time = time.time()    # 记录结束时间
    elapsed_seconds = end_time - start_time
    
    # 格式化输出时间
    hours, rem = divmod(elapsed_seconds, 3600)
    minutes, seconds = divmod(rem, 60)
    
    print("-" * 50)
    print(f"✅ Calculation Finished!")
    print(f"Total Time: {elapsed_seconds:.4f} seconds")
    print(f"Formatted : {int(hours)}h {int(minutes)}m {seconds:.2f}s")
    print(f"Avg Time  : {elapsed_seconds / len(GAMMAS):.4f} seconds per gamma")
    print("-" * 50)
    # ================= 修改区域 End =================

    Ks = np.array(Ks, dtype=np.float64)

    os.makedirs(OUT_DIR, exist_ok=True)

    np.save(os.path.join(OUT_DIR, "gammas.npy"), GAMMAS)
    np.save(os.path.join(OUT_DIR, "K_values.npy"), Ks)
    np.save(os.path.join(OUT_DIR, "num_nodes.npy"), np.array([N], dtype=np.int64))

    # 更新 meta 信息，加入计算时间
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
        "timestamp": time.time(),
        "total_computation_time_sec": float(elapsed_seconds)  # <--- 新增字段
    }
    with open(os.path.join(OUT_DIR, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("Saved gammas.npy, K_values.npy, num_nodes.npy, meta.json")

    plot_k_curve(GAMMAS, Ks, DATASET_TAG, SAVE_BASENAME, OUT_DIR)


if __name__ == "__main__":
    main()
