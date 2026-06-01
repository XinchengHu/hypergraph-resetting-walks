import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (3D projection)
from scipy import sparse
from scipy.sparse import identity, diags
from scipy.sparse.linalg import eigs
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
import sys

# ==========================================
# 0. 全局绘图风格设置（与示例代码一致：Times New Roman + STIX）
# ==========================================
def set_publication_style():
    # Times New Roman（衬线）
    #plt.rcParams['font.family'] = 'serif'
    #plt.rcParams['font.serif'] = ['Times New Roman']

    # 数学公式字体（类似 LaTeX）
    #plt.rcParams['mathtext.fontset'] = 'stix'

    # 字号
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.labelsize'] = 14
    plt.rcParams['axes.titlesize'] = 16
    plt.rcParams['xtick.labelsize'] = 10
    plt.rcParams['ytick.labelsize'] = 10
    plt.rcParams['legend.fontsize'] = 12

    # PDF/PS 字体嵌入（可选中复制，兼容性更好）
    plt.rcParams['pdf.fonttype'] = 42
    plt.rcParams['ps.fonttype'] = 42


set_publication_style()

# ==========================================
# 1. 数据读取与预处理
# ==========================================
print("=== [1/6] 读取数据 ===")
try:
    data = pd.read_csv('mushroom_data.csv')

    # 检查是否存在索引列
    if data.columns[0].startswith('Unnamed') or data.iloc[:, 0].dtype != object:
        labels_raw = data.iloc[:, 1].astype(str).str.strip()
        features = data.iloc[:, 2:]
    else:
        labels_raw = data.iloc[:, 0].astype(str).str.strip()
        features = data.iloc[:, 1:]

    # 标签转换：p=1, e=0
    labels = np.where(labels_raw == 'p', 1, 0)

    # 容错：如果只读到一种标签，则回退强制第0列
    if len(np.unique(labels)) < 2:
        print("警告：标签提取异常，检测到只有一种类别。尝试强制使用第0列作为标签...")
        labels_raw = data.iloc[:, 0].astype(str).str.strip()
        labels = np.where(labels_raw == 'p', 1, 0)
        features = data.iloc[:, 1:]

    N = features.shape[0]
    print(f"  - 节点数 N = {N}")
    print(f"  - 有毒样本(p): {np.sum(labels==1)}")
    print(f"  - 可食样本(e): {np.sum(labels==0)}")

except Exception as e:
    print(f"数据读取错误: {e}")
    sys.exit(1)

# ==========================================
# 2. 构建超图（保留你的逻辑）
# ==========================================
def build_hypergraph_from_features(features_df):
    """
    根据论文方法构建超图：每个特征的每个取值作为一个超边
    """
    N_local = features_df.shape[0]
    hyperedges = []
    hyperedge_descriptions = []

    print("\n=== [2/6] 构建超图关联矩阵 H ===")

    for col in features_df.columns:
        unique_values = features_df[col].unique()
        for value in unique_values:
            node_indices = np.where(features_df[col] == value)[0]
            hyperedges.append(node_indices)
            hyperedge_descriptions.append(f"{col}={value}")

    M_local = len(hyperedges)

    data_list, row_list, col_list = [], [], []
    for col_idx, indices in enumerate(hyperedges):
        row_list.extend(indices)
        col_list.extend([col_idx] * len(indices))
        data_list.extend([1] * len(indices))

    H_sparse = sparse.coo_matrix(
        (data_list, (row_list, col_list)),
        shape=(N_local, M_local)
    ).tocsr()

    print(f"  - 超图构建完成: {H_sparse.shape} ({N_local} 节点, {M_local} 超边)")
    return H_sparse, hyperedge_descriptions


H, descriptions = build_hypergraph_from_features(features)

# ==========================================
# 3. 计算权重与转移矩阵（稀疏运算）
# ==========================================
print("\n=== [3/6] 计算加权拉普拉斯算子 ===")

edge_sizes = np.array(H.sum(axis=0)).flatten()
weights = np.maximum(edge_sizes - 1, 0)
D_w = diags(weights)

print("  - 计算 K_H 矩阵乘法...")
K_H = H @ D_w @ H.T
K_H.setdiag(0)
K_H.eliminate_zeros()

d_H = np.array(K_H.sum(axis=1)).flatten()

with np.errstate(divide='ignore'):
    d_H_inv = 1.0 / d_H
d_H_inv[np.isinf(d_H_inv)] = 0
D_inv_mat = diags(d_H_inv)

T = D_inv_mat @ K_H

# ==========================================
# 4. 特征分解
# ==========================================
print("\n=== [4/6] 特征分解 ===")

L = identity(N, format="csr") - T

k = 4
print(f"  - 求解 L.T 的前 {k} 个最小模特征值...")
vals, vecs = eigs(L.T, k=k, which='SM', tol=1e-5)

vals = vals.real
vecs = vecs.real
idx = np.argsort(vals)
vals = vals[idx]
vecs = vecs[:, idx]

print(f"  - 特征值: {vals}")

embedding = vecs[:, 1:4]

# ==========================================
# 5. 计算 ARI
# ==========================================
print("\n=== [5/6] 计算 ARI 指标 ===")

kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
labels_pred = kmeans.fit_predict(embedding)
ari_score = adjusted_rand_score(labels, labels_pred)

print(f"  >>> Adjusted Rand Index (ARI): {ari_score:.5f}")
print(f"  (注: 论文结果通常在 0.32 左右)")

# ==========================================
# 6. 绘图与保存（保证右侧坐标轴完整 + 导出 PNG/PDF）
# ==========================================
print("\n=== [6/6] 生成并保存图像 ===")

fig = plt.figure(figsize=(12, 9))
ax = fig.add_subplot(111, projection='3d')

idx_p = (labels == 1)
idx_e = (labels == 0)

# 点云更柔和：不画边框、适度透明；关闭depthshade避免颜色发灰
ax.scatter(
    embedding[idx_e, 0], embedding[idx_e, 1], embedding[idx_e, 2],
    c="#0095ff", s=8, alpha=0.30, edgecolors='none',
    label='Edible (e)', depthshade=False
)
ax.scatter(
    embedding[idx_p, 0], embedding[idx_p, 1], embedding[idx_p, 2],
    c="#ff0000", s=8, alpha=0.30, edgecolors='none',
    label='Poisonous (p)', depthshade=False
)

ax.set_xlabel('Eigenvector 2', fontsize=14, labelpad=10)
ax.set_ylabel('Eigenvector 3', fontsize=14, labelpad=10)
ax.set_zlabel('Eigenvector 4', fontsize=14, labelpad=15)

ax.set_title(
    f"Hypergraph Embedding\nARI Score: {ari_score:.4f}",
    fontsize=18, y=1.02
)

ax.view_init(elev=30, azim=135)

# 去掉pane填充
ax.xaxis.pane.fill = False
ax.yaxis.pane.fill = False
ax.zaxis.pane.fill = False

# 网格线样式：细、点线、半透明（更像论文）
ax.grid(True, linestyle=':', linewidth=0.5, alpha=0.5)

ax.legend(loc='upper right', framealpha=0.9, fontsize=14)

# 关键：3D 图不要 tight_layout / bbox_inches='tight'，否则右侧轴可能被裁掉
plt.subplots_adjust(left=0.05, right=0.95, bottom=0.05, top=0.92)

# 保存（统一前缀）
base_name = "hyper_mushroom_embedding"
png_name = f"{base_name}.png"
pdf_name = f"{base_name}.pdf"

plt.savefig(png_name, dpi=300)
plt.savefig(pdf_name)  # 矢量PDF，文字可选中复制

print(f"  >>> 图片已保存为: {png_name}")
print(f"  >>> PDF 已保存为: {pdf_name}")

plt.show()
