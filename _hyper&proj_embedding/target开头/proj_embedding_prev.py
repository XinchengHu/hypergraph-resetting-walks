import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy import sparse
from scipy.sparse import csr_matrix, identity, diags
from scipy.sparse.linalg import eigs
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
import os
import sys


# ==========================================
# 0. 全局绘图风格设置 (ICML 标准)
# ==========================================
def set_publication_style():
    plt.rcParams['mathtext.fontset'] = 'stix'

    # PDF / PS 字体嵌入（保证论文可复制、无乱码）
    plt.rcParams['pdf.fonttype'] = 42
    plt.rcParams['ps.fonttype'] = 42

    # 设置字号
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.labelsize'] = 14
    plt.rcParams['axes.titlesize'] = 16
    plt.rcParams['xtick.labelsize'] = 10
    plt.rcParams['ytick.labelsize'] = 10
    plt.rcParams['legend.fontsize'] = 12


set_publication_style()


def projected_network_embedding(filepath):
    print(f"\n{'=' * 60}")
    print(f"正在处理数据: {filepath}")
    print(f"{'=' * 60}")

    # ==========================================
    # Part 1: 数据读取 (采用 Code A 的通用逻辑)
    # ==========================================
    try:
        # header=None 是关键，因为 UCI 数据通常没有列名
        data = pd.read_csv(filepath, header=None)
    except FileNotFoundError:
        print(f"错误: 找不到文件 '{filepath}'。")
        return

    # 提取特征和标签 (Code A 逻辑)
    labels_raw = data.iloc[:, 0]
    features = data.iloc[:, 1:]

    # 自动数值化标签 (支持多分类)
    labels, label_names = pd.factorize(labels_raw)
    num_classes = len(label_names)

    N = features.shape[0]
    print(f"  - 节点数 N: {N}")
    print(f"  - 特征数: {features.shape[1]}")
    print(f"  - 类别数: {num_classes} {label_names.tolist()}")

    # ==========================================
    # Part 2: 构建投影网络矩阵 (Code B 逻辑)
    # 算法: Clique Expansion (A = HH^T)
    # ==========================================
    print("  - [1/3] 构建投影网络 (A = HH^T)...")

    # 1. 构建稀疏关联矩阵 H
    # 使用列表构建 (data, (row, col)) 格式，比 dense matrix 更快且省内存
    row_list = []
    col_list = []
    data_list = []

    hyperedge_count = 0

    for col_idx in range(features.shape[1]):
        col_data = features.iloc[:, col_idx]
        unique_vals = col_data.unique()

        for val in unique_vals:
            # 找到含有该特征值的节点索引
            indices = np.where(col_data == val)[0]

            # 记录: 节点 indices 属于 超边 hyperedge_count
            row_list.extend(indices)
            col_list.extend([hyperedge_count] * len(indices))
            data_list.extend([1] * len(indices))

            hyperedge_count += 1

    # H 形状: (N, M)
    H = sparse.coo_matrix((data_list, (row_list, col_list)), shape=(N, hyperedge_count)).tocsr()

    # 2. 计算投影邻接矩阵 A = H @ H.T
    # 这一步将超图投影为普通图 (Clique Expansion)
    # A_ij 表示节点 i 和 j 共同拥有的特征数量
    A_proj = H @ H.T

    # 3. 去除对角线 (不考虑自环)
    A_proj.setdiag(0)
    A_proj.eliminate_zeros()

    # ==========================================
    # Part 3: 特征分解 (Code B 逻辑)
    # 算法: Normalized Laplacian
    # ==========================================
    print("  - [2/3] 计算拉普拉斯特征分解...")

    # 计算度矩阵 D 的对角元素 (行和)
    dn = np.array(A_proj.sum(axis=1)).flatten()

    # 计算 D^(-1/2)
    with np.errstate(divide='ignore'):
        dn_inv_sqrt = 1.0 / np.sqrt(dn)
    dn_inv_sqrt[np.isinf(dn_inv_sqrt)] = 0  # 处理孤立点
    D_inv_sqrt = diags(dn_inv_sqrt)

    # 归一化拉普拉斯矩阵: L_sym = I - D^-1/2 * A * D^-1/2
    L_sym = identity(N) - D_inv_sqrt @ A_proj @ D_inv_sqrt

    # 求解特征值和特征向量 (求最小的 k 个)
    # 注意：对于 L_sym，特征值范围 [0, 2]，最小特征值为 0
    k = 4
    vals, vecs = eigs(L_sym, k=k, which='SM', tol=1e-5)

    vals = vals.real
    vecs = vecs.real

    # 排序并取第 2, 3, 4 个向量 (丢弃第1个 trivial vector)
    idx = np.argsort(vals)
    embedding_vectors = vecs[:, idx][:, 1:4]

    # ==========================================
    # Part 4: 评估 ARI (Code B + A 融合)
    # ==========================================
    kmeans = KMeans(n_clusters=num_classes, random_state=42, n_init=10)
    labels_pred = kmeans.fit_predict(embedding_vectors)
    ari_score = adjusted_rand_score(labels, labels_pred)
    print(f"  >>> ARI Score: {ari_score:.5f}")

    # ==========================================
    # Part 5: 绘图与保存 (Code A 的高亮风格)
    # ==========================================
    print("  - [3/3] 生成图像...")

    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')

    # --- 高亮色盘 (Bright Palette) ---
    bright_palette = [
        "#0095ff",  # 亮蓝
        "#ff0000",  # 亮红
        "#32cd32",  # 亮绿 (Lime)
        "#ffcc00",  # 明黄 (Gold)
        "#bf00ff",  # 亮紫
        "#00ced1",  # 青色
        "#ff6600"  # 亮橙
    ]

    # --- 添加抖动 (Jitter) ---
    # 投影网络的数据也是离散的，必须加抖动才能看清
    jitter_strength = 0.02 * (embedding_vectors.max() - embedding_vectors.min())
    embedding_jittered = embedding_vectors + np.random.normal(0, jitter_strength, embedding_vectors.shape)

    # --- 循环绘制每一类 ---
    for cls_idx in range(num_classes):
        indices = np.where(labels == cls_idx)[0]
        if len(indices) == 0: continue

        # 循环取色
        color_hex = bright_palette[cls_idx % len(bright_palette)]

        ax.scatter(
            embedding_jittered[indices, 0],
            embedding_jittered[indices, 1],
            embedding_jittered[indices, 2],
            color=color_hex,
            s=8,  # 点大小
            alpha=0.35,  # 透明度
            edgecolors='none',  # 去边框
            label=f'{label_names[cls_idx]}',
            depthshade=False  # 关闭深度阴影，保持颜色明亮
        )

    # 设置标题和标签
    file_basename = os.path.basename(filepath)
    dataset_name = os.path.splitext(file_basename)[0]

    ax.set_title(
        f"Projected Network ({dataset_name})\nARI Score: {ari_score:.4f}",
        fontsize=16, y=1.02
    )

    ax.set_xlabel('Eigenvector 2', fontsize=12, labelpad=10)
    ax.set_ylabel('Eigenvector 3', fontsize=12, labelpad=10)
    ax.set_zlabel('Eigenvector 4', fontsize=12, labelpad=15)

    # 调整视角
    ax.view_init(elev=30, azim=135)

    # 样式美化 (去背景填充)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.grid(True, linestyle=':', linewidth=0.5, alpha=0.5)

    # 图例
    ax.legend(loc='upper right', framealpha=0.9, fontsize=10)

    # 调整边距
    plt.subplots_adjust(left=0.05, right=0.95, bottom=0.05, top=0.92)

    # 保存图片
    png_name = f"proj_{dataset_name}_embedding.png"
    pdf_name = f"proj_{dataset_name}_embedding.pdf"

    plt.savefig(png_name, dpi=300)
    plt.savefig(pdf_name)

    print(f"  >>> PNG 已保存: {png_name}")
    print(f"  >>> PDF 已保存: {pdf_name}")

    plt.show()


if __name__ == '__main__':
    # 在这里运行你的数据集
    projected_network_embedding("breast-cancer.data")
    projected_network_embedding("balance-scale.data")
    projected_network_embedding("house-votes-84.data")
    # projected_network_embedding("primary-tumor.data")  # 22个类别，效果辣鸡