import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq
import io
import pandas as pd

# 设置页面配置
st.set_page_config(
    page_title="THz-TDS 幅频特性分析工具",
    page_icon="📊",
    layout="wide"
)

# 标题和说明
st.title("太赫兹时域光谱 (THz-TDS) 幅频特性分析工具")
st.markdown("""
专业的太赫兹样品幅频特性提取工具。上传参考信号和样品信号，自动获取样品的幅频特性曲线、相位谱和光学参数。
""")

def load_thz_data(uploaded_file):
    """
    读取上传的太赫兹数据文件。
    假设第一列是时间(ps)，第二列是电场强度。
    """
    try:
        content = uploaded_file.read().decode('utf-8')
        lines = content.strip().split('\n')
        
        data = []
        for line in lines:
            if line.strip() and not line.startswith('#'):
                values = line.split()
                if len(values) >= 2:
                    try:
                        data.append([float(values[0]), float(values[1])])
                    except ValueError:
                        continue
        
        if len(data) > 0:
            data = np.array(data)
            return data[:, 0], data[:, 1]
        else:
            return None, None
    except Exception as e:
        st.error(f"读取文件出错: {e}")
        return None, None

def process_thz_tds(time, ref_signal, sam_signal, thickness_mm, freq_min=0.2, freq_max=2.5):
    """
    处理太赫兹时域光谱数据，提取幅频特性、相位谱和光学参数。
    """
    # 预处理：去直流分量
    ref_signal = ref_signal - np.mean(ref_signal)
    sam_signal = sam_signal - np.mean(sam_signal)
    
    # 傅里叶变换
    dt = time[1] - time[0]
    n = len(time)
    
    ref_fft = fft(ref_signal)
    sam_fft = fft(sam_signal)
    freqs = fftfreq(n, dt)
    
    # 只取正频率部分
    pos_mask = (freqs >= freq_min) & (freqs <= freq_max)
    f = freqs[pos_mask]
    E_ref = ref_fft[pos_mask]
    E_sam = sam_fft[pos_mask]
    
    # ========== 幅频特性计算 ==========
    # 参考信号幅度谱
    ref_magnitude = np.abs(E_ref)
    
    # 样品信号幅度谱
    sam_magnitude = np.abs(E_sam)
    
    # 透射率谱（样品相对于参考的幅度比）
    transmission_magnitude = sam_magnitude / (ref_magnitude + 1e-10)
    
    # 透射率谱（dB 刻度）
    transmission_magnitude_dB = 20 * np.log10(np.maximum(transmission_magnitude, 1e-10))
    
    # 参考信号幅度谱（dB 刻度）
    ref_magnitude_dB = 20 * np.log10(np.maximum(ref_magnitude, 1e-10))
    
    # 样品信号幅度谱（dB 刻度）
    sam_magnitude_dB = 20 * np.log10(np.maximum(sam_magnitude, 1e-10))
    
    # ========== 相位谱计算 ==========
    # 参考信号相位
    ref_phase = np.angle(E_ref)
    
    # 样品信号相位
    sam_phase = np.angle(E_sam)
    
    # 相位差（样品相对于参考）
    phase_diff = np.unwrap(sam_phase - ref_phase)
    
    # ========== 光学参数计算 ==========
    c = 0.29979  # 光速 (mm/ps)
    d = thickness_mm
    omega = 2 * np.pi * f
    
    # 折射率
    n_result = 1 - (phase_diff * c) / (omega * d)
    
    # 吸收系数
    n_safe = np.maximum(n_result, 1e-5)
    transmission_factor = (n_safe + 1)**2 / (4 * n_safe)
    alpha = -(2 / d) * np.log(np.maximum(transmission_magnitude * transmission_factor, 1e-10))
    
    return {
        'freq': f,
        'ref_magnitude': ref_magnitude,
        'ref_magnitude_dB': ref_magnitude_dB,
        'sam_magnitude': sam_magnitude,
        'sam_magnitude_dB': sam_magnitude_dB,
        'transmission_magnitude': transmission_magnitude,
        'transmission_magnitude_dB': transmission_magnitude_dB,
        'ref_phase': ref_phase,
        'sam_phase': sam_phase,
        'phase_diff': phase_diff,
        'n': n_result,
        'alpha': alpha,
        'time': time,
        'ref_signal': ref_signal,
        'sam_signal': sam_signal
    }

# 侧边栏配置
st.sidebar.header("⚙️ 参数设置")

# 文件上传区域
st.sidebar.subheader("📁 数据文件上传")
ref_file = st.sidebar.file_uploader("上传参考信号文件 (Reference)", type=['txt', 'csv', 'dat'])
sam_file = st.sidebar.file_uploader("上传样品信号文件 (Sample)", type=['txt', 'csv', 'dat'])

# 参数输入
thickness = st.sidebar.number_input(
    "样品厚度 (mm)",
    min_value=0.01,
    max_value=100.0,
    value=0.5,
    step=0.1
)

freq_min = st.sidebar.number_input(
    "最小频率 (THz)",
    min_value=0.0,
    max_value=5.0,
    value=0.2,
    step=0.1
)

freq_max = st.sidebar.number_input(
    "最大频率 (THz)",
    min_value=0.0,
    max_value=10.0,
    value=2.5,
    step=0.1
)

# 主要内容区域
if ref_file is not None and sam_file is not None:
    # 读取数据
    time_ref, ref = load_thz_data(ref_file)
    time_sam, sam = load_thz_data(sam_file)
    
    if ref is not None and sam is not None:
        # 确保时间轴一致
        if len(time_ref) != len(time_sam):
            st.warning("⚠️ 参考信号和样品信号的数据点数不同，已自动对齐到较短的长度")
            min_len = min(len(time_ref), len(time_sam))
            time_ref = time_ref[:min_len]
            ref = ref[:min_len]
            time_sam = time_sam[:min_len]
            sam = sam[:min_len]
        
        time = time_ref
        
        # 处理数据
        with st.spinner("正在处理数据..."):
            results = process_thz_tds(time, ref, sam, thickness, freq_min, freq_max)
        
        st.success("✅ 数据处理完成！")
        
        # 数据统计信息
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("频率范围", f"{freq_min:.2f}-{freq_max:.2f} THz")
        with col2:
            st.metric("样品厚度", f"{thickness:.3f} mm")
        with col3:
            st.metric("数据点数", len(results['freq']))
        with col4:
            st.metric("频率分辨率", f"{(freq_max-freq_min)/len(results['freq']):.4f} THz")
        
        # ========== 核心图表：幅频特性 ==========
        st.subheader("📈 样品幅频特性曲线（核心结果）")
        
        fig_main, axes_main = plt.subplots(2, 2, figsize=(14, 10))
        
        # 1. 样品幅频特性（线性刻度）
        axes_main[0, 0].plot(results['freq'], results['sam_magnitude'], 
                             color='darkblue', linewidth=2.5, label='Sample Magnitude')
        axes_main[0, 0].fill_between(results['freq'], results['sam_magnitude'], alpha=0.3, color='blue')
        axes_main[0, 0].set_title('样品幅频特性 - 线性刻度', fontsize=12, fontweight='bold')
        axes_main[0, 0].set_xlabel('频率 (THz)')
        axes_main[0, 0].set_ylabel('幅度 (a.u.)')
        axes_main[0, 0].grid(True, alpha=0.3)
        axes_main[0, 0].legend()
        
        # 2. 样品幅频特性（dB 刻度）
        axes_main[0, 1].plot(results['freq'], results['sam_magnitude_dB'], 
                             color='darkgreen', linewidth=2.5, label='Sample Magnitude (dB)')
        axes_main[0, 1].fill_between(results['freq'], results['sam_magnitude_dB'], alpha=0.3, color='green')
        axes_main[0, 1].set_title('样品幅频特性 - dB 刻度', fontsize=12, fontweight='bold')
        axes_main[0, 1].set_xlabel('频率 (THz)')
        axes_main[0, 1].set_ylabel('幅度 (dB)')
        axes_main[0, 1].grid(True, alpha=0.3)
        axes_main[0, 1].legend()
        
        # 3. 透射率谱（线性刻度）
        axes_main[1, 0].plot(results['freq'], results['transmission_magnitude'], 
                             color='darkred', linewidth=2.5, label='Transmission (Linear)')
        axes_main[1, 0].fill_between(results['freq'], results['transmission_magnitude'], alpha=0.3, color='red')
        axes_main[1, 0].set_title('透射率谱 - 线性刻度', fontsize=12, fontweight='bold')
        axes_main[1, 0].set_xlabel('频率 (THz)')
        axes_main[1, 0].set_ylabel('透射率 (a.u.)')
        axes_main[1, 0].grid(True, alpha=0.3)
        axes_main[1, 0].legend()
        
        # 4. 透射率谱（dB 刻度）
        axes_main[1, 1].plot(results['freq'], results['transmission_magnitude_dB'], 
                             color='darkviolet', linewidth=2.5, label='Transmission (dB)')
        axes_main[1, 1].fill_between(results['freq'], results['transmission_magnitude_dB'], alpha=0.3, color='violet')
        axes_main[1, 1].set_title('透射率谱 - dB 刻度', fontsize=12, fontweight='bold')
        axes_main[1, 1].set_xlabel('频率 (THz)')
        axes_main[1, 1].set_ylabel('透射率 (dB)')
        axes_main[1, 1].grid(True, alpha=0.3)
        axes_main[1, 1].legend()
        
        plt.tight_layout()
        st.pyplot(fig_main)
        
        # ========== 附加图表 ==========
        st.subheader("📊 参考信号与相位谱")
        
        fig_extra, axes_extra = plt.subplots(1, 2, figsize=(14, 5))
        
        # 参考信号幅频特性对比
        axes_extra[0].plot(results['freq'], results['ref_magnitude'], 
                          color='orange', linewidth=2, label='Reference', linestyle='--')
        axes_extra[0].plot(results['freq'], results['sam_magnitude'], 
                          color='blue', linewidth=2, label='Sample')
        axes_extra[0].set_title('参考信号 vs 样品信号幅频特性', fontsize=12, fontweight='bold')
        axes_extra[0].set_xlabel('频率 (THz)')
        axes_extra[0].set_ylabel('幅度 (a.u.)')
        axes_extra[0].grid(True, alpha=0.3)
        axes_extra[0].legend()
        
        # 相位差
        axes_extra[1].plot(results['freq'], np.degrees(results['phase_diff']), 
                          color='purple', linewidth=2)
        axes_extra[1].set_title('相位差 (样品 - 参考)', fontsize=12, fontweight='bold')
        axes_extra[1].set_xlabel('频率 (THz)')
        axes_extra[1].set_ylabel('相位差 (°)')
        axes_extra[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        st.pyplot(fig_extra)
        
        # ========== 时域信号 ==========
        st.subheader("⏱️ 时域信号对比")
        
        fig_time, ax_time = plt.subplots(figsize=(14, 5))
        ax_time.plot(results['time'], results['ref_signal'], label='Reference', linewidth=1.5, alpha=0.8)
        ax_time.plot(results['time'], results['sam_signal'], label='Sample', linewidth=1.5, alpha=0.8)
        ax_time.set_title('时域信号对比', fontsize=12, fontweight='bold')
        ax_time.set_xlabel('时间 (ps)')
        ax_time.set_ylabel('电场强度 (a.u.)')
        ax_time.legend()
        ax_time.grid(True, alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig_time)
        
        # ========== 数据表格 ==========
        st.subheader("📋 数值数据")
        
        tab1, tab2, tab3 = st.tabs(["幅频特性", "相位与光学参数", "完整数据"])
        
        with tab1:
            df_amplitude = pd.DataFrame({
                '频率 (THz)': results['freq'],
                '参考幅度': results['ref_magnitude'],
                '参考幅度 (dB)': results['ref_magnitude_dB'],
                '样品幅度': results['sam_magnitude'],
                '样品幅度 (dB)': results['sam_magnitude_dB'],
                '透射率': results['transmission_magnitude'],
                '透射率 (dB)': results['transmission_magnitude_dB']
            })
            st.dataframe(df_amplitude, use_container_width=True)
        
        with tab2:
            df_phase = pd.DataFrame({
                '频率 (THz)': results['freq'],
                '相位差 (°)': np.degrees(results['phase_diff']),
                '折射率 n': results['n'],
                '吸收系数 α (mm⁻¹)': results['alpha']
            })
            st.dataframe(df_phase, use_container_width=True)
        
        with tab3:
            df_all = pd.DataFrame({
                '频率 (THz)': results['freq'],
                '参考幅度': results['ref_magnitude'],
                '参考幅度 (dB)': results['ref_magnitude_dB'],
                '样品幅度': results['sam_magnitude'],
                '样品幅度 (dB)': results['sam_magnitude_dB'],
                '透射率': results['transmission_magnitude'],
                '透射率 (dB)': results['transmission_magnitude_dB'],
                '相位差 (°)': np.degrees(results['phase_diff']),
                '折射率 n': results['n'],
                '吸收系数 α (mm⁻¹)': results['alpha']
            })
            st.dataframe(df_all, use_container_width=True)
        
        # ========== 下载功能 ==========
        st.subheader("💾 下载结果")
        
        col_down1, col_down2, col_down3 = st.columns(3)
        
        with col_down1:
            # 下载完整数据 CSV
            csv_buffer = io.StringIO()
            df_all.to_csv(csv_buffer, index=False)
            csv_data = csv_buffer.getvalue()
            
            st.download_button(
                label="📥 完整数据 (CSV)",
                data=csv_data,
                file_name="thz_amplitude_frequency_complete.csv",
                mime="text/csv"
            )
        
        with col_down2:
            # 下载幅频特性数据
            csv_buffer_amp = io.StringIO()
            df_amplitude.to_csv(csv_buffer_amp, index=False)
            csv_data_amp = csv_buffer_amp.getvalue()
            
            st.download_button(
                label="📥 幅频特性 (CSV)",
                data=csv_data_amp,
                file_name="thz_amplitude_frequency.csv",
                mime="text/csv"
            )
        
        with col_down3:
            # 下载图表
            img_buffer = io.BytesIO()
            fig_main.savefig(img_buffer, format='png', dpi=150, bbox_inches='tight')
            img_buffer.seek(0)
            
            st.download_button(
                label="🖼️ 幅频图表 (PNG)",
                data=img_buffer,
                file_name="thz_amplitude_frequency_curves.png",
                mime="image/png"
            )
    else:
        st.error("❌ 无法读取文件，请检查文件格式是否正确。")
else:
    st.info("👈 请在左侧上传参考信号和样品信号文件开始分析。")
    
    st.subheader("📝 使用说明")
    st.markdown("""
    ### 功能介绍
    本工具用于提取太赫兹样品的**幅频特性曲线**，包括：
    - **样品幅频特性**：样品信号的幅度随频率的变化
    - **透射率谱**：样品相对于参考信号的透过能力
    - **相位谱**：样品与参考信号的相位差
    - **光学参数**：折射率和吸收系数
    
    ### 数据文件格式
    支持 `.txt`、`.csv`、`.dat` 等文本格式，要求：
    - **第一列**：时间 (ps)
    - **第二列**：电场强度 (a.u.)
    - **分隔符**：空格、制表符或逗号
    
    ### 示例文件内容
    ```
    0.0 0.001
    0.098 0.005
    0.195 0.012
    0.293 0.025
    ```
    
    ### 参数说明
    - **样品厚度**：实际样品的物理厚度（单位：mm）
    - **频率范围**：分析的有效频率范围（单位：THz）
    """)
