import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

# ================= 配置区 =================
plt.rcParams.update({
    #'font.family': 'serif',
    #'font.serif': ['Times New Roman'],
    #'mathtext.fontset': 'stix',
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
    # 画布大小：宽度增加以容纳右侧的坐标轴
    fig = plt.figure(figsize=(16, 5))
    
    # GridSpec 布局
    # wspace=0.35: 增加水平间距，防止右侧小图的Y轴标签和左侧图打架
    gs = gridspec.GridSpec(3, 3, width_ratios=[2, 1, 1], wspace=0.35, hspace=0.55)
    
    ax_main = fig.add_subplot(gs[:, 0])
    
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
    
    # [修改1] 底部标注字体减小 (18 -> 15)，更加协调
    ax_main.text(k_hat, 0.015, r'$\hat{k}=6$', ha='center', va='bottom', fontsize=15)
    ax_main.text(k_tilde, 0.015, r'$\tilde{k}=26$', ha='center', va='bottom', fontsize=15)
    
    ax_main.set_xlabel(r'hub degree ($m$)', fontsize=16)
    ax_main.set_ylabel('Stationary Probability', fontsize=16)
    ax_main.set_title(r'$k=6$', fontsize=18)
    
    # [修改2] 图例字体加大 (12 -> 15)
    ax_main.legend(loc='upper left', frameon=False, fontsize=15, handlelength=2.0)
    
    ax_main.set_xlim(0, 40)
    ax_main.set_ylim(0, 0.45)
    
    # ================= 右侧小图 (全坐标轴版) =================
    
    m_targets = [3, 6, 13, 21, 26, 35]
    grid_pos = [(0,1), (0,2), (1,1), (1,2), (2,1), (2,2)]
    
    def plot_small(ax, m_val):
        res = calculate_probabilities(m_val, K_SIZE)
        width = 0.45 # 稍微加宽一点柱子
        
        # Proj
        ax.bar(1, res[0], width, color='white', edgecolor=COLOR_PROJ, hatch='///', lw=1)
        ax.bar(2, res[1], width, color='white', edgecolor=COLOR_PROJ, lw=1)
        # Hyper
        ax.bar(4, res[2], width, color=COLOR_HYPER)
        ax.bar(5, res[3], width, color=COLOR_HYPER, alpha=0.6)
        
        # 特殊点判断
        is_highlight = m_val in [6, 26]
        
        # 标题 (加粗区分，不再使用丑陋的方框)
        title_text = rf'$\mathbf{{m={m_val}}}$' if is_highlight else f'$m={m_val}$'
        ax.text(0.5, 0.85, title_text, transform=ax.transAxes, 
                ha='center', va='center', fontsize=12)
        
        # 特殊角标
        if m_val == 6:
            ax.text(0.95, 0.95, r'$\hat{k}$', transform=ax.transAxes, ha='right', va='top', fontsize=16, color='black')
        elif m_val == 26:
            ax.text(0.95, 0.95, r'$\tilde{k}$', transform=ax.transAxes, ha='right', va='top', fontsize=16, color='black')

        # 标注 h/c
        y_off = 0.04
        fs = 16
        ax.text(1, res[0]+y_off, '$h$', ha='center', c=COLOR_PROJ, fontsize=fs)
        ax.text(2, res[1]+y_off, '$c$', ha='center', c=COLOR_PROJ, fontsize=fs)
        ax.text(4, res[2]+y_off, '$h$', ha='center', c=COLOR_HYPER, fontsize=fs)
        ax.text(5, res[3]+y_off, '$c$', ha='center', c=COLOR_HYPER, fontsize=fs)
        
        # [修改3] 强制显示所有坐标轴
        ax.set_xticks([1.5, 4.5])
        ax.set_xticklabels(['Proj', 'Hyper'], fontsize=10)
        
        ax.set_ylim(0, 0.5) 
        ax.set_yticks([0, 0.2, 0.4]) # 固定刻度，整洁
        ax.tick_params(axis='y', labelsize=10)
        
        # 恢复左边框 (为了显示Y轴)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(True) 
        ax.spines['bottom'].set_visible(True)

    for m_val, (r, c) in zip(m_targets, grid_pos):
        ax = fig.add_subplot(gs[r, c])
        plot_small(ax, m_val)
            
    plt.savefig('fig_2_refined.png')
    plt.savefig('fig_2_refined.pdf')
    print("绘图完成！已保存为 fig_2_refined.png")
    plt.show()

if __name__ == "__main__":
    plot_fig_2_refined()