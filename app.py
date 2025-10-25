import streamlit as st
import onnxruntime as ort
import cv2
import numpy as np
import requests
import os
from datetime import datetime

# Streamlit 頁面配置
st.set_page_config(page_title="🌊 AquaGuard HK", page_icon="🌊", layout="wide")

# 模型配置
MODEL_URL = "https://drive.google.com/file/d/1WMfcCYWy1gPKvWBJTbrFC76NYGzsPaKA/view?usp=sharing"
MODEL_PATH = "model.onnx"
COEFFICIENTS = np.array([61.34, 61.57, 62.48, 65.53, 67.76, 73.91, 77.63, 85.64, 93.29, 99.40, 114.32])
INTERCEPT = -60.90
CLASSES = ["0-0.5", "0.5-1", "1-2.5", "2.5-5", "5-10", "10-15", "15-21", "21-29", "29-37", "37-45", "45-55"]
WATER_QUALITY_RANGES = [
    (0, 2.5, "🟢 清澈水質", "極佳，適合飲用、游泳、生態保護"),
    (2.5, 10, "🟡 輕度混濁", "良好，持續監測"),
    (10, 25, "🟠 中度混濁", "污染警戒，報告當局"),
    (25, 55, "🔴 嚴重混濁", "緊急清理，生態危機")
]

# 下載模型（僅首次）
if not os.path.exists(MODEL_PATH):
    with st.spinner("🔄 下載模型（僅首次，約 1 分鐘）..."):
        response = requests.get(MODEL_URL)
        with open(MODEL_PATH, 'wb') as f:
            f.write(response.content)

# 載入模型
try:
    session = ort.InferenceSession(MODEL_PATH)
    input_name = session.get_inputs()[0].name
    st.success("✅ 模型載入成功！")
except Exception as e:
    st.error(f"❌ 模型載入失敗：{e}")
    st.stop()

# 歷史記錄（記憶體）
if 'history' not in st.session_state:
    st.session_state.history = []

# Streamlit UI
st.title("🌊 AquaGuard HK - 水質分析")
st.markdown("**上傳水質照片，AI 即時分析濁度！** 支持 SDG14 海洋保護")

# 上傳與地點選擇
col1, col2 = st.columns([2, 1])
with col1:
    uploaded_file = st.file_uploader("📸 選擇照片（JPG/PNG，<200MB）", type=["jpg", "png", "jpeg"])
with col2:
    location = st.selectbox("📍 地點", ["維多利亞港", "西貢", "大澳", "屯門", "其他"], index=3)

# 分析邏輯
def analyze_image(image):
    img = cv2.imdecode(np.frombuffer(image.read(), np.uint8), 1)
    img = cv2.resize(img, (320, 320))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_normalized = img_rgb.astype(np.float32) / 255.0
    img_input = np.transpose(img_normalized, (2, 0, 1))[np.newaxis, ...]

    outputs = session.run(None, {input_name: img_input})
    raw_probs = outputs[0][0]
    
    if len(raw_probs) != 11:
        raise ValueError(f"預期 11 類別，實際得到 {len(raw_probs)}")
    
    if np.max(raw_probs) > 1.0:
        exp_probs = np.exp(raw_probs - np.max(raw_probs))
        probs = exp_probs / np.sum(exp_probs)
    else:
        probs = raw_probs
    
    probs = probs / np.sum(probs)  # 正規化
    fnu = float(INTERCEPT + np.dot(probs, COEFFICIENTS))
    
    top_idx = np.argmax(probs)
    top_class = CLASSES[top_idx]
    top_conf = probs[top_idx]
    
    quality_emoji = "❓"
    quality_desc = "無法確定"
    for low, high, emoji, desc in WATER_QUALITY_RANGES:
        if low <= fnu < high:
            quality_emoji, quality_desc = emoji, desc
            break
    
    return {
        'fnu': fnu,
        'probs': probs.tolist(),
        'top_class': top_class,
        'top_conf': top_conf,
        'quality_emoji': quality_emoji,
        'quality_desc': quality_desc
    }

# 分析與報告
if uploaded_file:
    with st.spinner("🔄 分析中..."):
        try:
            result = analyze_image(uploaded_file)
            data_record = {
                'date': datetime.now().strftime('%Y/%m/%d'),
                'location': location,
                'fnu': result['fnu'],
                'quality': result['quality_emoji']
            }
            st.session_state.history.append(data_record)
            
            st.success("✅ 分析完成！")
            st.markdown(f"""
            ### 🌊 水質報告
            - **檔案**：{uploaded_file.name}
            - **濁度**：{result['fnu']:.2f} FNU
            - **品質**：{result['quality_emoji']} {result['quality_desc']}
            - **地點**：{location}
            - **日期**：{datetime.now().strftime('%Y/%m/%d')}
            - **最高信心**：{result['top_class']} ({result['top_conf']:.1%})
            - **SDG14 提示**：您的貢獻保護香港海洋生態！
            """)
            
            with st.expander("📊 信心分數詳情"):
                for i, cls in enumerate(CLASSES):
                    bar_length = int(result['probs'][i] * 30)
                    bar = "█" * bar_length
                    st.write(f"{cls:>7}: {result['probs'][i]:.3f} {bar}")
        except Exception as e:
            st.error(f"❌ 分析失敗：{e}")

# 歷史記錄
st.subheader("📋 歷史記錄")
if st.session_state.history:
    for record in st.session_state.history:
        st.markdown(f"- {record['date']}, {record['location']}, FNU {record['fnu']:.2f}, {record['quality']}")
else:
    st.info("尚未有分析記錄，上傳照片開始吧！")