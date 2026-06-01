import pandas as pd
import numpy as np

# 读取数据
data = pd.read_csv('mushroom_data.csv')

# 提取特征和标签
# 假设数据格式：第一列是索引，第二列是标签，后面22列是特征
if data.columns[0] == 'Unnamed: 0':
    labels = data.iloc[:, 1]  # 标签列
    features = data.iloc[:, 2:]  # 22个特征
else:
    labels = data.iloc[:, 0]  # 标签列
    features = data.iloc[:, 1:]  # 22个特征

# 获取节点数（蘑菇样本数）
N = features.shape[0]
print(f"节点数（蘑菇样本数）N = {N}")


# 构建超图关联矩阵 H
def build_hypergraph_from_features(features):
    """
    根据论文方法构建超图：每个特征的每个取值作为一个超边
    参数:
        features: pandas DataFrame, 形状 (N, 22)
    返回:
        H: numpy数组, 形状 (N, M)，M是超边总数
        hyperedge_descriptions: 列表，每个超边的描述
    """
    N = features.shape[0]
    hyperedges = []  # 存储所有超边向量
    hyperedge_descriptions = []  # 存储超边描述

    print("构建超图关联矩阵 H...")
    print("-" * 50)

    # 遍历每个特征（共22个）
    for feature_idx, feature_name in enumerate(features.columns):
        # 获取该特征的所有唯一取值
        unique_values = features[feature_name].unique()

        print(f"特征 '{feature_name}' 有 {len(unique_values)} 个唯一取值")

        # 为每个唯一取值创建一个超边
        for value in unique_values:
            # 找出具有该特征取值的节点（蘑菇）
            # 注意：这里我们包含所有节点，即使是单个节点的超边
            # 论文中没有明确说明是否删除单节点超边，但通常保留
            node_indices = features.index[features[feature_name] == value].tolist()

            # 创建超边向量
            hyperedge = np.zeros(N, dtype=int)
            hyperedge[node_indices] = 1

            # 添加到超边列表
            hyperedges.append(hyperedge)
            hyperedge_descriptions.append(f"{feature_name}={value}")

    # 将超边列表转换为关联矩阵 H
    H = np.column_stack(hyperedges)
    M = H.shape[1]

    print("-" * 50)
    print(f"超图构建完成！")
    print(f"关联矩阵 H 形状: {H.shape} ({N}个节点, {M}个超边)")

    return H, hyperedge_descriptions


# 构建超图
H, hyperedge_descriptions = build_hypergraph_from_features(features)
M = len(hyperedge_descriptions)
# 显示一些超边信息
print("\n前10个超边:")
for i in range(min(10, len(hyperedge_descriptions))):
    size = int(H[:, i].sum())
    print(f"  超边{i}: {hyperedge_descriptions[i]} (包含{size}个节点)")

# 计算节点度和超边大小
node_degrees = H.sum(axis=1)  # 每个节点属于多少个超边
hyperedge_sizes = H.sum(axis=0)  # 每个超边包含多少个节点

print(f"\n节点度统计:")
print(f"  最小度: {node_degrees.min()}")
print(f"  最大度: {node_degrees.max()}")
print(f"  平均度: {node_degrees.mean():.2f}")

print(f"\n超边大小统计:")
print(f"  最小大小: {hyperedge_sizes.min()}")
print(f"  最大大小: {hyperedge_sizes.max()}")
print(f"  平均大小: {hyperedge_sizes.mean():.2f}")

# 2.计算超边大小 C_α
edge_sizes = H.sum(axis=0).astype(np.float64)   # 每个超边包含的节点数 axis=0:按列求和，得到一个一维数组
# print("\n超边大小 C_α:", edge_sizes)

# 3.计算k^H权值矩阵（公式(2)）
# K_H = np.zeros((N, N))
# for i in range(N):
#     for j in range(N):
#         if i != j:  # 对角线元素保持为0
#             for alpha in range(M):
#                 # 如果i和j都在超边alpha中
#                 if H[i, alpha] == 1 and H[j, alpha] == 1:
#                     K_H[i, j] += edge_sizes[alpha] - 1
# H: (N, M)
# edge_sizes: (M,)

#  构造对角矩阵 diag(Cα - 1)
D = np.diag(edge_sizes - 1)

H_float = H.astype(np.float64)

#  直接矩阵乘法
K_H = H_float @ D @ H_float.T

#  对角线置零（i ≠ j）
np.fill_diagonal(K_H, 0)


print("\nk^H 矩阵 (k^H_ij):")
print(K_H)

# 4.计算转移概率矩阵 T (注意：T[i,j] 表示从节点i到节点j的概率)
#  根据公式(3): T_{ij} = k^H_{ij} / (∑_{ℓ≠i} k^H_{iℓ})
# T = np.zeros((N, N))
# for i in range(N):      # 源节点 i
#     for j in range(N):  # 目标节点 j
#         if i != j:
#             # T[i,j] = 从i到j的概率 = k^H[i,j] / (∑_{ℓ≠j} k^H[i,ℓ])
#             denominator = K_H[i, :].sum()  # 第i行求和，即 ∑_{ℓ≠j} k^H_{jℓ},由于K_H对角线元素为0，所以排除了i==l的情况
#             if denominator > 0:
#                 T[i, j] = K_H[i, j] / denominator

# 计算广义度 d^H（行和）
d_H = K_H.sum(axis=1)   # shape: (N,)

# 构造转移矩阵 T（行归一化）
epsilon = 1e-10
T = np.zeros_like(K_H)
nonzero = d_H > epsilon  # 使用epsilon而不是0，避免浮点精度问题

if np.any(nonzero):
    # 使用浮点数除法
    T[nonzero, :] = K_H[nonzero, :] / (d_H[nonzero, np.newaxis] + epsilon)

    # 验证行和
    row_sums = T[nonzero, :].sum(axis=1)
    max_error = np.max(np.abs(row_sums - 1))
    print(f"  行和误差: 最大 {max_error:.2e}")

    if max_error > 1e-8:
        # 重新归一化
        T[nonzero, :] = T[nonzero, :] / (row_sums[:, np.newaxis] + epsilon)
else:
    print("  警告: 所有行的d_H都为0或接近0！")

print("\n转移概率矩阵 T (T[i,j] = 从节点i到节点j的概率):")
print(T)

#  计算每个节点的广义度 d^H_i = ∑_{j≠i} k^H_{ij}——i行的和
d_H = K_H.sum(axis=1)
print("\n每个节点的广义度 d^H_i:", d_H)
#  检查：每列和应为1（从每个节点出发的概率和为1）
print("每列和:", T.sum(axis=0))

# # 5.计算随机游走拉普拉斯矩阵 L = I - T
# I = np.eye(N)
# L = I - T
# print("\n随机游走拉普拉斯矩阵 L = I - T:")
# print(L)

# 验证平稳分布 p(∞) ∝ d^H
# 根据论文，平稳分布 p_j(∞) = d^H_j / ∑_m d^H_m
p_inf = d_H / d_H.sum()
print("\n平稳分布 p(∞) (应满足 p(∞) = T.T·p(∞)):")
print("p(∞) =", p_inf)
# 根据公式$p_i(t+1) = \sum_j p_j(t) T_{ji}$，可见P=P*T，于是
# 验证：T转置·p(∞) 应等于 p(∞)
p_next = T.T @ p_inf
print("T·p(∞) =", p_next)
print("是否等于 p(∞):", np.allclose(p_inf, p_next))


# 6. 对随机游走拉普拉斯 L 做特征分解
# eigvals, eigvecs = np.linalg.eig(L.T)  # 转置后取左特征向量
#
# print("\n特征值:")
# print(eigvals)
#
# print("\n特征向量矩阵 (每一列是一个左特征向量):")
# print(eigvecs)
from scipy.sparse import identity
from scipy.sparse.linalg import eigs
import numpy as np

# 构建拉普拉斯矩阵
L = identity(N, format="csr") - T  # L = I - T

k = 4  # 取4个特征向量，然后丢弃第一个（特征值≈0）

# 计算L.T的特征分解
eigvals, eigvecs = eigs(
    L.T,
    k=k,
    which='SM',   # Smallest Magnitude（模最小）
    tol=1e-6,     # 容差
    maxiter=1000  # 最大迭代次数
)

# 转换为实数（特征值应该是实数，但数值计算可能产生微小虚部）
eigvals = eigvals.real
eigvecs = eigvecs.real

# 按特征值从小到大排序
idx = np.argsort(eigvals)
eigvals_sorted = eigvals[idx]
eigvecs_sorted = eigvecs[:, idx]

print(f"\n计算完成，得到 {k} 个特征值:")
for i in range(k):
    print(f"  λ{i} = {eigvals_sorted[i]:.8f}")

print(f"\n特征向量矩阵形状: {eigvecs_sorted.shape}")

# 丢弃第一个特征向量（特征值≈0），取第2,3,4个作为3D嵌入
embedding_vectors = eigvecs_sorted[:, 1:4]  # 形状: (N, 3)



# 7. 按特征值从小到大排序
idx = np.argsort(eigvals)

eigvals_sorted = eigvals[idx]
eigvecs_sorted = eigvecs[:, idx]

print("\n排序后的特征值:")
print(eigvals_sorted)

# 8. 丢掉第一个特征向量（特征值≈0）
embedding_vectors = eigvecs_sorted[:, 1:4]  # 取第2 3 4个,形成3维嵌入

# 9. 每个节点的低维坐标
# for i in range(N):
#     print(f"节点 {i} 的嵌入坐标:", embedding_vectors[i])

# 10. 定义节点类别（仅用于可视化）
if data.columns[0] == 'Unnamed: 0' or data.columns[0] == '':
    print("检测到索引列，跳过第一列")
    labels_raw = data.iloc[:, 1]  # 第二列是标签
    features = data.iloc[:, 2:]   # 第三列及以后是特征
else:
    # 方法B：如果第一列就是标签
    labels_raw = data.iloc[:, 0]  # 第一列是标签
    features = data.iloc[:, 1:]   # 第二列及以后是特征

# 3. 将字符标签转换为数字标签
# 'e' -> 0 (可食用，蓝色)
# 'p' -> 1 (有毒，红色)
labels = np.where(labels_raw == 'e', 0, 1)

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# 检查嵌入维度
if embedding_vectors.shape[1] < 3:
    print(f"错误: 嵌入维度不足 ({embedding_vectors.shape[1]})，需要至少3维")
    exit()

# 分离两类样本的索引
edible_indices = np.where(labels == 0)[0]
poisonous_indices = np.where(labels == 1)[0]

print(f"  可食用样本: {len(edible_indices)} 个")
print(f"  有毒样本: {len(poisonous_indices)} 个")

# 创建3D图形
fig = plt.figure(figsize=(14, 10))
ax = fig.add_subplot(111, projection='3d')

# 向量化绘制可食用蘑菇（一次性绘制所有）
if len(edible_indices) > 0:
    ax.scatter(
        embedding_vectors[edible_indices, 0],  # x坐标
        embedding_vectors[edible_indices, 1],  # y坐标
        embedding_vectors[edible_indices, 2],  # z坐标
        color='blue',
        s=10,  # 点的大小（8124个点要小一点）
        alpha=0.5,  # 透明度（很多点需要透明）
        edgecolors='none',  # 去掉边缘，提升性能
        label='Edible (0)',
        depthshade=True  # 深度阴影，增强3D效果
    )

# 向量化绘制有毒蘑菇（一次性绘制所有）
if len(poisonous_indices) > 0:
    ax.scatter(
        embedding_vectors[poisonous_indices, 0],
        embedding_vectors[poisonous_indices, 1],
        embedding_vectors[poisonous_indices, 2],
        color='red',
        s=10,
        alpha=0.5,
        edgecolors='none',
        label='Poisonous (1)',
        depthshade=True
    )

# 设置坐标轴标签
ax.set_xlabel("Eigenvector 2", fontsize=12, labelpad=10)
ax.set_ylabel("Eigenvector 3", fontsize=12, labelpad=10)
ax.set_zlabel("Eigenvector 4", fontsize=12, labelpad=10)

# 设置标题
ax.set_title(f"embedding (N={N})",
             fontsize=16, fontweight='bold', pad=20)

# 添加图例
ax.legend(loc='upper left', fontsize=12)

# 调整视角
ax.view_init(elev=25, azim=45)

# 添加网格
ax.grid(True, alpha=0.3)

# 调整布局
plt.tight_layout()

# 显示图形
plt.show()

# 额外：检查维度是否匹配
print(f"\n=== 维度检查 ===")
print(f"节点数 N = {N}")
print(f"标签数量 = {len(labels)}")
print(f"嵌入矩阵形状 = {embedding_vectors.shape}")
print(f"标签数组形状 = {labels.shape}")

if len(labels) != N:
    print(f"错误：标签数量({len(labels)})与节点数({N})不匹配！")
    print("请确保 labels 数组有 {N} 个元素")