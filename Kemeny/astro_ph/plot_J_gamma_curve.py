import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
import os
import json

# ============================
# 论文风格配置（Times New Roman + STIX math）
# ============================
def setup_paper_style():
    rcParams.update({
        # ===== 字体 =====
        #'font.family': 'serif',
        #'font.serif': ['Times New Roman'],
        #'mathtext.fontset': 'stix',

        # ===== 字号 =====
        'font.size': 18,
        'axes.labelsize': 20,
        'axes.titlesize': 20,
        'xtick.labelsize': 18,
        'ytick.labelsize': 18,
        'legend.fontsize': 16,

        # ===== 坐标轴线条 =====
        'axes.linewidth': 1.5,
        'xtick.major.width': 1.3,
        'ytick.major.width': 1.3,
        'xtick.major.size': 6,
        'ytick.major.size': 6,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.top': True,
        'ytick.right': True,

        # ===== 保存质量 =====
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.03,
    })


# ============================
# 配置区
# ============================
K_FILE = "K_values.npy"
GAMMAS_FILE = "gammas.npy"
N_FILE = "num_nodes.npy"
META_FILE = "meta.json"

SAVE_BASENAME = "J_gamma_curve"

# 是否使用无量纲目标
USE_NORMALIZED_OBJECTIVE = True
ALPHA = 1.0        # 无量纲权重参数


# ============================
# Step 1. 读取数据
# ============================
gammas = np.load(GAMMAS_FILE)
Ks = np.load(K_FILE)
n = int(np.load(N_FILE)[0])

dataset_tag = "astro-ph"
if os.path.exists(META_FILE):
    try:
        with open(META_FILE, "r", encoding="utf-8") as f:
            meta = json.load(f)
        dataset_tag = meta.get("dataset", dataset_tag)
    except Exception:
        pass

print(f"Loaded n = {n}, dataset = {dataset_tag}")


# ============================
# Step 2. 构造目标函数 J(gamma)
# ============================
if USE_NORMALIZED_OBJECTIVE:
    # 无量纲版本
    J = Ks / n + ALPHA * gammas / (1 - gammas)
    ylabel = r"$J(\gamma)$"
    C_equiv = ALPHA * n
    print(f"Using normalized objective, equivalent C = alpha * n = {C_equiv:.3f}")
else:
    # 规模版本
    C = ALPHA * n
    J = Ks + C * gammas / (1 - gammas)
    ylabel = r"$J(\gamma)$"
    print(f"Using unnormalized objective, C = {C:.3f}")

idx = int(np.argmin(J))
gamma_star = float(gammas[idx])
J_min = float(J[idx])

print(f"Optimal gamma = {gamma_star:.4f}")
print(f"Minimum J = {J_min:.6f}")


# ============================
# Step 3. 绘图
# ============================
setup_paper_style()
fig, ax = plt.subplots(figsize=(6.2, 4.6))

# ---- 主曲线 ----
ax.plot(
    gammas, J,
    marker='o',
    linestyle='-',
    linewidth=2.4,
    markersize=5.5,
    color='#1F77B4',
    markeredgecolor='white',
    markeredgewidth=0.8,
    alpha=0.95,
    label=r"$J(\gamma)$",
    zorder=5
)

# ---- 最优 gamma 竖线 ----
ax.axvline(
    gamma_star,
    linestyle='--',
    linewidth=2.0,
    color='#D62728',
    alpha=0.9,
    label=fr"$\gamma^* = {gamma_star:.3f}$",
    zorder=4
)

# ---- 坐标轴标签 ----
ax.set_xlabel(r"$\gamma$")
ax.set_ylabel(ylabel)

# ---- 网格 ----
ax.grid(
    True,
    which="major",
    linestyle="--",
    linewidth=0.8,
    color="#DDDDDD",
    alpha=0.8
)

# ---- 图例（固定左上，避免遮挡曲线）----
leg = ax.legend(
    title=dataset_tag,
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
#title.set_fontweight("bold")
#title.set_family("Times New Roman")
leg.get_frame().set_linewidth(1.2)

# ---- 细节微调 ----
ax.margins(x=0.02)
ax.tick_params(pad=6)

# ---- 保存 ----
png_path = f"{SAVE_BASENAME}.png"
pdf_path = f"{SAVE_BASENAME}.pdf"
plt.savefig(png_path)
plt.savefig(pdf_path)
plt.show()

print(f"Saved: {png_path}")
print(f"Saved: {pdf_path}")
