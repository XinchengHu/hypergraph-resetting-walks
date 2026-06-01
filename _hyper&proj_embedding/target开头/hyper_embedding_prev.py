import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.sparse import identity
from scipy.sparse.linalg import eigs
# 新增引入 sklearn 用于计算 ARI
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
import os

# ==========================================
# 0. 全局绘图风格设置（与示例代码一致：Times New Roman + STIX）
# ==========================================
def set_publication_style():

    # 数学公式字体（类似 LaTeX）
    plt.rcParams['mathtext.fontset'] = 'stix'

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

def classification(filepath):
    # ==========================================
    # Part 1: 数据读取与逻辑运算 (保持不变)
    # ==========================================

    # 1. 读取数据
    try:
        data = pd.read_csv(filepath, header=None)
    except FileNotFoundError:
        print(f"找不到文件，请确保 '{filepath}' 在当前目录下")
        return  # 使用 return 而不是 exit() 以便批量运行

    # 2. 修正特征和标签提取逻辑
    print(f"[{filepath}] 正在处理数据...")
    labels_raw = data.iloc[:, 0]
    features = data.iloc[:, 1:]

    # 3. 自动数值化标签
    labels, label_names = pd.factorize(labels_raw)
    num_classes = len(label_names)
    print(f"  检测到的标签类别 ({num_classes}类): {label_names.tolist()}")

    # 获取节点数
    N = features.shape[0]
    print(f"  节点数 N = {N}")

    # --- 构建超图 (逻辑保持不变) ---
    def build_hypergraph_from_features(features):
        N = features.shape[0]
        hyperedges = []

        print("  构建超图关联矩阵 H...")
        for col_idx in range(features.shape[1]):
            col_data = features.iloc[:, col_idx]
            unique_values = col_data.unique()

            for value in unique_values:
                node_indices = np.where(col_data == value)[0]
                hyperedge = np.zeros(N, dtype=np.int8)
                hyperedge[node_indices] = 1
                hyperedges.append(hyperedge)

        H = np.column_stack(hyperedges)
        return H

    H = build_hypergraph_from_features(features)
    # print(f"  关联矩阵 H 形状: {H.shape}")

    # --- 计算矩阵 (逻辑保持不变) ---
    print("  计算转移矩阵 T...")
    edge_sizes = H.sum(axis=0).astype(np.float64)
    D_e = np.diag(edge_sizes - 1)
    H_float = H.astype(np.float64)

    # 矩阵计算
    K_H = H_float @ D_e @ H_float.T
    np.fill_diagonal(K_H, 0)

    d_H = K_H.sum(axis=1)
    epsilon = 1e-10
    T = np.zeros_like(K_H)
    nonzero = d_H > epsilon
    T[nonzero, :] = K_H[nonzero, :] / (d_H[nonzero, np.newaxis] + epsilon)

    # --- 特征分解 ---
    print("  进行特征分解...")
    L = identity(N, format="csr") - T
    k = 4
    eigvals, eigvecs = eigs(L.T, k=k, which='SM', tol=1e-6)

    eigvals = eigvals.real
    eigvecs = eigvecs.real

    idx = np.argsort(eigvals)
    eigvecs_sorted = eigvecs[:, idx]
    embedding_vectors = eigvecs_sorted[:, 1:4]  # 取第 2,3,4 个向量

    # ==========================================
    # Part 2: 新增功能 - 计算 ARI 指标
    # ==========================================
    print("\n=== 计算聚类性能 (ARI) ===")

    # 动态设置聚类数，而不是死板的 2
    kmeans = KMeans(n_clusters=num_classes, random_state=42, n_init=10)
    labels_pred = kmeans.fit_predict(embedding_vectors)  # 使用原始嵌入计算聚类
    ari_score = adjusted_rand_score(labels, labels_pred)

    print(f"  >>> Adjusted Rand Index (ARI): {ari_score:.5f}")

    # ==========================================
    # Part 3: 优化绘图 (融合 Code A 的 Jitter 和 Code B 的样式)
    # ==========================================
    print("\n=== 生成并保存图像 ===")

    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')

    # ---------------------------------------------------------
    # [关键修改] 自定义高亮色盘 (Bright Color Palette)
    # ---------------------------------------------------------
    # 颜色顺序：
    # 1. 亮蓝 (Code B)
    # 2. 亮红 (Code B)
    # 3. 亮绿 (Lime Green - 非常显眼)
    # 4. 明黄 (Gold/Orange Yellow - 纯黄在白底看不清，这个颜色最合适)
    # 5. 亮紫 (Magenta)
    # 6. 青色 (Cyan)
    # 7. 亮橙 (Orange)
    bright_palette = [
        "#0095ff",  # Blue (Code B style)
        "#ff0000",  # Red (Code B style)
        "#32cd32",  # Lime Green
        "#ffcc00",  # Vivid Yellow/Gold
        "#bf00ff",  # Bright Purple
        "#00ced1",  # Dark Turquoise
        "#ff6600"   # Bright Orange
    ]

    # 添加抖动 (Jitter) - 针对离散数据非常重要
    # 抖动幅度根据坐标范围动态调整
    jitter_strength = 0.02 * (embedding_vectors.max() - embedding_vectors.min())
    embedding_jittered = embedding_vectors + np.random.normal(0, jitter_strength, embedding_vectors.shape)

    # 循环绘制每一类 (通用化处理，不再硬编码 'e'/'p')
    for cls_idx in range(num_classes):
        indices = np.where(labels == cls_idx)[0]
        if len(indices) == 0: continue

        # 循环取色，防止类别数超过颜色数报错
        color_hex = bright_palette[cls_idx % len(bright_palette)]

        # 使用 Code B 的样式参数：
        # alpha=0.3-0.5 (透明度), edgecolors='none' (无黑边), depthshade=False (颜色更纯)
        ax.scatter(
            embedding_jittered[indices, 0],
            embedding_jittered[indices, 1],
            embedding_jittered[indices, 2],
            color=color_hex,
            s=8,  # 点大小
            alpha=0.3,  # 透明度
            edgecolors='none',  # 去掉边缘
            label=f'{label_names[cls_idx]}',
            depthshade=False  # 关闭深度阴影，颜色更鲜艳
        )

    # 设置坐标轴标签
    ax.set_xlabel('Eigenvector 2', fontsize=12, labelpad=10)
    ax.set_ylabel('Eigenvector 3', fontsize=12, labelpad=10)
    ax.set_zlabel('Eigenvector 4', fontsize=12, labelpad=15)

    # 设置标题 (包含文件名和 ARI 分数)
    file_basename = os.path.basename(filepath)
    dataset_name = os.path.splitext(file_basename)[0]
    ax.set_title(
        f"Hypergraph Embedding ({dataset_name})\n ARI Score:{ari_score:.4f}",
        fontsize=16, y=1.02
    )

    # 调整视角
    ax.view_init(elev=30, azim=135)

    # Code B 的精细样式：去掉背景填充
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False

    # Code B 的网格样式：细、点线
    ax.grid(True, linestyle=':', linewidth=0.5, alpha=0.5)

    # 图例
    ax.legend(loc='upper right', framealpha=0.9, fontsize=10)

    # 调整布局，防止右侧被切
    plt.subplots_adjust(left=0.05, right=0.95, bottom=0.05, top=0.92)

    # 自动生成文件名保存
    dataset_name = os.path.splitext(file_basename)[0]
    png_name = f"hyper_{dataset_name}_embedding.png"
    pdf_name = f"hyper_{dataset_name}_embedding.pdf"

    # 保存文件
    plt.savefig(png_name, dpi=300)
    plt.savefig(pdf_name)

    print(f"  >>> 图片已保存为: {png_name}")
    print(f"  >>> PDF 已保存为: {pdf_name}")
    print("-" * 50)

    plt.show()


if __name__ == "__main__":
    # 在这里开启你想跑的数据集
    classification("breast-cancer.data")
    classification("balance-scale.data")
    classification("house-votes-84.data")
    # classification("primary-tumor.data")  # 22个类别，效果辣鸡
