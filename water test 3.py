import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext
import onnxruntime as ort
import cv2
import numpy as np
from pathlib import Path
import threading
from datetime import datetime

# ✅ 您的模型路徑
MODEL_PATH = r"C:\Users\tonyt\Downloads\Web\Website Standalone\model.onnx"

# 濁度類別（11 個區間）
CLASSES = [
    "0-0.5", "0.5-1", "1-2.5", "2.5-5", "5-10", 
    "10-15", "15-21", "21-29", "29-37", "37-45", "45-55"
]

# PeerJ 論文精確係數
COEFFICIENTS = np.array([61.34, 61.57, 62.48, 65.53, 67.76, 73.91, 77.63, 85.64, 93.29, 99.40, 114.32])
INTERCEPT = -60.90

# 水質標準
WATER_QUALITY_RANGES = [
    (0, 2.5, "🟢 清澈水質", "極佳，適合飲用、游泳、生態保護"),
    (2.5, 10, "🟡 輕度混濁", "良好，持續監測"),
    (10, 25, "🟠 中度混濁", "污染警戒，報告當局"),
    (25, 55, "🔴 嚴重混濁", "緊急清理，生態危機")
]

class FixedONNXWaterAnalyzer:
    def __init__(self, root):
        self.root = root
        self.root.title("🌊 Turbidivision 水質分析器 - 修復版")
        self.root.geometry("800x700")
        
        self.session = None
        self.input_name = None
        self.load_model()
        self.setup_ui()
        self.analysis_history = []
    
    def load_model(self):
        """載入並診斷模型"""
        try:
            print(f"🔍 載入模型：{MODEL_PATH}")
            self.session = ort.InferenceSession(MODEL_PATH)
            self.input_name = self.session.get_inputs()[0].name
            
            # 診斷輸出格式
            outputs = self.session.get_outputs()
            print(f"✅ ONNX 模型載入成功！")
            print(f"   輸入：{self.input_name}")
            print(f"   輸出數量：{len(outputs)}")
            for i, output in enumerate(outputs):
                print(f"   輸出 {i}: {output.name} 形狀={output.shape}")
            
        except Exception as e:
            messagebox.showerror("錯誤", f"模型載入失敗：{str(e)}")
            self.root.quit()
    
    def preprocess_image(self, image_path):
        """圖像預處理（適應多種格式）"""
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError("無法載入圖像")
        
        # 調整尺寸（320x320）
        img = cv2.resize(img, (320, 320))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_normalized = img_rgb.astype(np.float32) / 255.0
        
        # NCHW 格式 [1, 3, 320, 320]
        img_input = np.transpose(img_normalized, (2, 0, 1))[np.newaxis, ...]
        return img_input
    
    def analyze_image(self, image_path):
        """核心分析（修復版）"""
        # 預處理
        img_input = self.preprocess_image(image_path)
        
        # ONNX 推理
        outputs = self.session.run(None, {self.input_name: img_input})
        
        # ✅ 自動適應輸出格式
        if len(outputs) == 1:
            # 單一輸出 [1, 11]
            raw_probs = outputs[0][0]
        elif len(outputs) == 2:
            # 雙輸出 [logits, probs]
            raw_probs = outputs[1][0] if outputs[1].shape[1] == 11 else outputs[0][0]
        else:
            # 多輸出，取第一個 11 維輸出
            for output in outputs:
                if output.shape[1] == 11:
                    raw_probs = output[0]
                    break
            else:
                raise ValueError("無法解析模型輸出")
        
        print(f"🔍 原始輸出形狀：{raw_probs.shape}")
        
        # 確保 11 個類別
        if len(raw_probs) != 11:
            raise ValueError(f"預期 11 類別，實際得到 {len(raw_probs)}")
        
        # Softmax 轉換（若為 logits）
        if np.max(raw_probs) > 1.0:
            exp_probs = np.exp(raw_probs - np.max(raw_probs))
            probs = exp_probs / np.sum(exp_probs)
        else:
            probs = raw_probs
        
        # 驗證機率總和
        print(f"🔍 機率總和：{np.sum(probs):.3f}")
        probs = probs / np.sum(probs)  # 正規化
        
        # 計算 FNU
        fnu = float(INTERCEPT + np.dot(probs, COEFFICIENTS))
        
        # 最高信心
        top_idx = np.argmax(probs)
        top_class = CLASSES[top_idx]
        top_conf = probs[top_idx]
        
        # 水質等級
        quality_emoji = "❓"
        quality_desc = "無法確定"
        for low, high, emoji, desc in WATER_QUALITY_RANGES:
            if low <= fnu < high:
                quality_emoji = emoji
                quality_desc = desc
                break
        
        return {
            'fnu': fnu,
            'probs': probs,
            'top_class': top_class,
            'top_conf': top_conf,
            'quality_emoji': quality_emoji,
            'quality_desc': quality_desc,
            'filename': Path(image_path).name
        }
    
    def setup_ui(self):
        """GUI 介面"""
        # 標題
        title = tk.Label(self.root, text="🌊 Turbidivision 水質分析器", 
                        font=("Arial", 24, "bold"), fg="#2c3e50")
        title.pack(pady=30)
        
        # 分析按鈕
        analyze_btn = tk.Button(self.root, text="📸 上傳照片分析水質", 
                               command=self.start_analysis,
                               font=("Arial", 16, "bold"),
                               bg="#3498db", fg="white",
                               width=30, height=2,
                               relief="flat", cursor="hand2")
        analyze_btn.pack(pady=20)
        
        # 結果區域
        result_frame = tk.LabelFrame(self.root, text="📊 分析結果", font=("Arial", 12, "bold"))
        result_frame.pack(fill="both", expand=True, padx=20, pady=15)
        
        self.result_text = scrolledtext.ScrolledText(result_frame, 
                                                   height=20, 
                                                   font=("Consolas", 11),
                                                   wrap=tk.WORD)
        self.result_text.pack(fill="both", expand=True, padx=10, pady=10)
        
        # 歡迎訊息
        welcome = """
歡迎使用 Turbidivision ONNX 水質分析器！

✅ 模型已載入成功
✅ 支援 JPG/PNG 照片
✅ 即時 FNU 濁度分析
✅ 專業水質等級分類

操作：點擊上方按鈕 → 選擇照片 → 立即獲得報告
        """
        self.result_text.insert(tk.END, welcome)
    
    def start_analysis(self):
        """開始分析"""
        file_path = filedialog.askopenfilename(
            title="選擇水質照片",
            filetypes=[("圖像檔案", "*.jpg *.jpeg *.png *.bmp")]
        )
        
        if not file_path:
            return
        
        # 背景執行緒
        thread = threading.Thread(target=self._analyze_thread, args=(file_path,))
        thread.daemon = True
        thread.start()
    
    def _analyze_thread(self, image_path):
        """分析執行緒"""
        try:
            result = self.analyze_image(image_path)
            
            # 生成報告
            now = datetime.now().strftime("%H:%M:%S")
            report = f"""
{'='*60}
🎯 水質分析報告
{'='*60}
📸 檔案：{result['filename']}
⏰ 時間：{now}

🌊 預測濁度：{result['fnu']:.2f} FNU

{result['quality_emoji']} {result['quality_desc']}

🔍 最高信心：{result['top_class']} ({result['top_conf']:.1%})

📊 信心分數詳情：
"""
            
            for i, cls in enumerate(CLASSES):
                bar_length = int(result['probs'][i] * 30)
                bar = "█" * bar_length
                report += f"  {cls:>7}: {result['probs'][i]:5.3f} {bar}\n"
            
            report += f"\n{'='*60}"
            
            # 更新 GUI
            self.root.after(0, lambda r=report: self.show_result(r))
            
        except Exception as e:
            error_msg = f"分析失敗：{str(e)}"
            print(error_msg)
            self.root.after(0, lambda: messagebox.showerror("錯誤", error_msg))
    
    def show_result(self, report):
        """顯示結果"""
        self.result_text.insert(tk.END, report + "\n\n")
        self.result_text.see(tk.END)
        
        # 彈出摘要
        lines = report.split('\n')
        summary = [
            f"✅ {lines[3].strip()}",
            f"🌊 {lines[6].strip()}",
            f"{lines[9].strip()}"
        ]
        messagebox.showinfo("✅ 分析完成", '\n'.join(summary))

def main():
    root = tk.Tk()
    app = FixedONNXWaterAnalyzer(root)
    root.mainloop()

if __name__ == "__main__":
    main()