import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy import sparse
from scipy.sparse import csr_matrix, identity, diags
from scipy.sparse.linalg import eigs
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
import sys

# ==========================================
# 0. 全局绘图风格设置 (ICML 标准)
# ==========================================
def set_publication_style():
    # 字体设置：Times New Roman
    #plt.rcParams['font.family'] = 'serif'
    #plt.rcParams['font.serif'] = ['Times New Roman']
    #plt.rcParams['mathtext.fontset'] = 'stix'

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

def main():
    print("=== 启动：Projected Network Embedding (ICML Style Visualization) ===")

    # ---------------------------------------------------------
    # 1. 数据读取 (保持不变)
    # ---------------------------------------------------------
    try:
        data = pd.read_csv('mushroom_data.csv')
        # 自动识别标签列逻辑
        if data.columns[0].startswith('Unnamed') or data.iloc[:, 0].dtype != object:
            labels_raw = data.iloc[:, 1].astype(str).str.strip()
            features = data.iloc[:, 2:]
        else:
            labels_raw = data.iloc[:, 0].astype(str).str.strip()
            features = data.iloc[:, 1:]

        labels = np.where(labels_raw == 'p', 1, 0)
        
        # 容错处理
        if len(np.unique(labels)) < 2:
            labels_raw = data.iloc[:, 0].astype(str).str.strip()
            labels = np.where(labels_raw == 'p', 1, 0)
            features = data.iloc[:, 1:]

        N = features.shape[0]
        print(f"  - 节点数 N = {N}")

    except Exception as e:
        print(f"数据读取错误: {e}")
        sys.exit(1)

    # ---------------------------------------------------------
    # 2. 构建矩阵 (基准方法：Projected Network)
    # ---------------------------------------------------------
    print("  - 构建投影网络矩阵...")
    hyperedges = []
    for col in features.columns:
        unique_values = features[col].unique()
        for value in unique_values:
            node_indices = np.where(features[col] == value)[0]
            hyperedges.append(node_indices)
            
    M = len(hyperedges)
    data_list = []
    row_list = []
    col_list = []
    
    for col_idx, indices in enumerate(hyperedges):
        row_list.extend(indices)
        col_list.extend([col_idx] * len(indices))
        data_list.extend([1] * len(indices))
        
    H = sparse.coo_matrix((data_list, (row_list, col_list)), shape=(N, M)).tocsr()

    # 投影网络 A = H H^T
    A_proj = H @ H.T
    A_proj.setdiag(0)
    A_proj.eliminate_zeros()
    
    # ---------------------------------------------------------
    # 3. 特征分解
    # ---------------------------------------------------------
    print("  - 执行特征分解...")
    dn = np.array(A_proj.sum(axis=1)).flatten()
    
    with np.errstate(divide='ignore'):
        dn_inv_sqrt = 1.0 / np.sqrt(dn)
    dn_inv_sqrt[np.isinf(dn_inv_sqrt)] = 0
    D_inv_sqrt = diags(dn_inv_sqrt)
    
    # Normalized Laplacian
    L_sym = identity(N) - D_inv_sqrt @ A_proj @ D_inv_sqrt

    vals, vecs = eigs(L_sym, k=4, which='SM', tol=1e-5)
    
    vals = vals.real
    vecs = vecs.real
    idx = np.argsort(vals)
    embedding = vecs[:, idx][:, 1:4]

    # ---------------------------------------------------------
    # 4. 计算 ARI
    # ---------------------------------------------------------
    kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
    labels_pred = kmeans.fit_predict(embedding)
    ari_score = adjusted_rand_score(labels, labels_pred)
    print(f"  >>> ARI Score: {ari_score:.4f}")

    # ---------------------------------------------------------
    # 5. 绘图 (ICML 标准美化)
    # ---------------------------------------------------------
    print("  - 生成出版级图像...")
    
    fig = plt.figure(figsize=(12, 9)) 
    ax = fig.add_subplot(111, projection='3d')
    
    idx_p = (labels == 1)
    idx_e = (labels == 0)
    
    ax.scatter(
        embedding[idx_e, 0], embedding[idx_e, 1], embedding[idx_e, 2],
        c="#0095ff", s=12, alpha=0.3, edgecolors='none', label='Edible (e)'
    )
    ax.scatter(
        embedding[idx_p, 0], embedding[idx_p, 1], embedding[idx_p, 2],
        c="#ff0000", s=12, alpha=0.3, edgecolors='none', label='Poisonous (p)'
    )
    
    ax.set_title(
        f"Projected Network Embedding\nARI Score: {ari_score:.4f}",
        fontsize=18, y=1.02
    )
    
    ax.set_xlabel('Eigenvector 2', fontsize=14, labelpad=10)
    ax.set_ylabel('Eigenvector 3', fontsize=14, labelpad=10)
    ax.set_zlabel('Eigenvector 4', fontsize=14, labelpad=15)
    
    ax.tick_params(axis='both', which='major', labelsize=10)
    ax.view_init(elev=30, azim=135)
    
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.grid(True, linestyle=':', linewidth=0.5, alpha=0.5)
    
    ax.legend(loc='upper right', framealpha=0.9, fontsize=14)
    
    plt.subplots_adjust(left=0.05, right=0.95, bottom=0.05, top=0.9)
    
    # ---------------------------------------------------------
    # 保存图片：PNG + PDF
    # ---------------------------------------------------------
    png_name = 'Projected_Network_Embedding.png'
    pdf_name = 'Projected_Network_Embedding.pdf'

    plt.savefig(png_name, dpi=300)
    plt.savefig(pdf_name)   # 矢量 PDF，适合论文
    
    print(f"  >>> PNG 已保存为: {png_name}")
    print(f"  >>> PDF 已保存为: {pdf_name}")
    
    plt.show()


if __name__ == '__main__':
    main()
