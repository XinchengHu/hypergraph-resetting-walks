import matplotlib.pyplot as plt
import numpy as np

# ================= 配置区 =================
plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 14,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'figure.dpi': 300,
    'savefig.bbox': 'tight'
})

# 颜色定义
COLOR_PROJ = '#2CA02C'  # 绿色
COLOR_HYPER = '#FF7F0E' # 橙色

# 参数
K_SIZE = 6
M_MAX = 40

def calculate_probabilities(m, k):
    # Projected
    total_deg_proj = m + k + (m - 1) + (k - 1)**2
    q_h = m / total_deg_proj
    q_c = k / total_deg_proj
    
    # Hypergraph
    total_w_hyper = m*1 + (1 + (k-1)**2) + (m-1)*1 + (k-1)*((k-1)**2)
    p_h = m / total_w_hyper
    p_c = (1 + (k-1)**2) / total_w_hyper
    
    return q_h, q_c, p_h, p_c

def plot_fig_2_refined():
    # 修改1: 调整画布尺寸，只保留左侧大图
    fig = plt.figure(figsize=(8, 5))  # 宽度减半
    
    # 修改2: 创建单列布局，不再使用GridSpec
    ax_main = fig.add_subplot(111)
    
    # ================= 左侧大图 =================
    m_values = np.arange(1, M_MAX + 1)
    qh, qc, ph, pc = [], [], [], []
    for m in m_values:
        res = calculate_probabilities(m, K_SIZE)
        qh.append(res[0]); qc.append(res[1]); ph.append(res[2]); pc.append(res[3])
        
    ax_main.plot(m_values, qh, 'o-', c=COLOR_PROJ, mfc='white', lw=1.5, ms=6, label=r'$q_h^{(\infty)}$ (Proj)')
    ax_main.plot(m_values, qc, 's--', c=COLOR_PROJ, mfc='white', lw=1.5, ms=6, label=r'$q_c^{(\infty)}$ (Proj)')
    ax_main.plot(m_values, ph, 'o-', c=COLOR_HYPER, lw=1.5, ms=6, label=r'$p_h^{(\infty)}$ (Hyper)')
    ax_main.plot(m_values, pc, 's--', c=COLOR_HYPER, lw=1.5, ms=6, label=r'$p_c^{(\infty)}$ (Hyper)')
    
    k_hat, k_tilde = K_SIZE, 1 + (K_SIZE - 1)**2
    
    # 辅助线
    ax_main.axvline(k_hat, c='grey', ls=':', alpha=0.8, lw=2)
    ax_main.axvline(k_tilde, c='grey', ls=':', alpha=0.8, lw=2)
    
    # 底部标注字体减小
    ax_main.text(k_hat, 0.015, r'$\hat{k}=6$', ha='center', va='bottom', fontsize=15)
    ax_main.text(k_tilde, 0.015, r'$\tilde{k}=26$', ha='center', va='bottom', fontsize=15)
    
    ax_main.set_xlabel(r'Hub degree ($m$)', fontsize=16)
    ax_main.set_ylabel('Stationary probability', fontsize=16)
    ax_main.set_title(r'$k=6$', fontsize=18)
    
    # 图例字体加大
    ax_main.legend(loc='upper left', frameon=False, fontsize=15, handlelength=2.0)
    
    ax_main.set_xlim(0, 40)
    ax_main.set_ylim(0, 0.45)
    
    # 保存图片
    plt.savefig('fig_2_refined_left.png')
    plt.savefig('fig_2_refined_left.pdf')
    print("绘图完成！已保存为 fig_2_refined_left.png")
    plt.show()

if __name__ == "__main__":
    plot_fig_2_refined()