"""
机器学习项目一 - Gradio Web 界面
================================
功能：上传图片进行人脸签到检测

用法：python web_app.py
"""

import os
import pickle
import numpy as np
import cv2
import datetime
import gradio as gr
from ultralytics import YOLO
import face_recognition
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
from PIL import Image
import subprocess
import sys

# ===== 配置区域 =====
YOLO_MODEL_PATH = "runs/detect/runs/face/exp12/weights/best.pt"
FACE_DB_PATH = "face_db/encodings.pkl"
CONFIDENCE = 0.5
TOLERANCE = 0.5
OUTPUT_DIR = "attendance_log"


def load_models():
    """加载 YOLO 模型和人脸特征库"""
    yolo_model = YOLO(YOLO_MODEL_PATH)
    with open(FACE_DB_PATH, "rb") as f:
        face_db = pickle.load(f)
    known_names = []
    known_encodings = []
    for name, encs in face_db.items():
        for enc in encs:
            known_names.append(name)
            known_encodings.append(enc)
    return yolo_model, known_names, known_encodings, face_db


def detect_and_recognize(image, yolo_model, known_names, known_encodings):
    """对图片进行检测和识别"""
    if isinstance(image, str):
        frame = cv2.imread(image)
    else:
        frame = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    if frame is None:
        return None, {}

    results = yolo_model(frame, conf=CONFIDENCE, verbose=False)
    boxes = results[0].boxes
    attendance = {}

    for box in boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        face_crop = frame[max(0, y1):min(frame.shape[0], y2), max(0, x1):min(frame.shape[1], x2)]
        name = "Unknown"

        if face_crop.size > 0:
            rgb_crop = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
            encs = face_recognition.face_encodings(rgb_crop)
            if encs:
                dists = face_recognition.face_distance(known_encodings, encs[0])
                if len(dists) > 0:
                    best_idx = np.argmin(dists)
                    if dists[best_idx] < TOLERANCE:
                        name = known_names[best_idx]

        if name != "Unknown" and name not in attendance:
            now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            attendance[name] = now

        color = (0, 200, 0) if name != "Unknown" else (0, 0, 220)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{name} {conf:.2f}"
        cv2.putText(frame, label, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    total = len(attendance)
    cv2.putText(frame, f"Detected: {len(boxes)} faces | Checked in: {total}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    result_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return result_frame, attendance


def save_attendance_log(attendance, name_prefix="web"):
    """保存签到记录到 CSV"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    date_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"attendance_{name_prefix}_{date_str}.csv"
    filepath = os.path.join(OUTPUT_DIR, filename)
    records = [{"序号": i + 1, "姓名": name, "签到时间": time}
               for i, (name, time) in enumerate(attendance.items())]
    df = pd.DataFrame(records)
    df.to_csv(filepath, index=False, encoding="utf-8-sig")
    return filepath, df


def load_all_attendance():
    """加载所有签到记录（自动去重）"""
    if not os.path.exists(OUTPUT_DIR):
        return pd.DataFrame()
    csv_files = [f for f in os.listdir(OUTPUT_DIR) if f.endswith('.csv') and 'stats' not in f.lower()]
    if not csv_files:
        return pd.DataFrame()
    dfs = []
    for f in csv_files:
        try:
            df = pd.read_csv(os.path.join(OUTPUT_DIR, f), encoding="utf-8-sig")
            dfs.append(df)
        except:
            continue
    if not dfs:
        return pd.DataFrame()
    result = pd.concat(dfs, ignore_index=True)
    # 去重：根据姓名和签到时间去除完全重复的记录
    result = result.drop_duplicates(subset=['姓名', '签到时间'], keep='first')
    result = result.sort_values('签到时间', ascending=False)
    return result


def get_stats():
    """获取统计数据"""
    df = load_all_attendance()
    if df.empty:
        return None, None
    df['签到时间'] = pd.to_datetime(df['签到时间'], errors='coerce')
    df = df.dropna(subset=['签到时间'])
    if df.empty:
        return None, None
    person_stats = df.groupby('姓名').agg(
        次数=('序号', 'count'),
        首次签到=('签到时间', 'min'),
        最近签到=('签到时间', 'max')
    ).reset_index().sort_values('次数', ascending=False)
    return df, person_stats


# 全局模型
_global_models = None


def get_models():
    global _global_models
    if _global_models is None:
        _global_models = load_models()
    return _global_models


def reset_models():
    global _global_models
    _global_models = None


def register_new_face(image, name):
    """注册新用户人脸"""
    try:
        if image is None:
            return "请先拍摄照片", ""
        if not name or not name.strip():
            return "请输入姓名", ""
        name = name.strip()

        if isinstance(image, str):
            frame = cv2.imread(image)
        else:
            frame = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        if frame is None:
            return "无法读取图片", ""

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_locations = face_recognition.face_locations(rgb_frame, model="hog")

        if not face_locations:
            return "未检测到人脸，请确保正对摄像头、光线充足", ""

        encs = face_recognition.face_encodings(rgb_frame, face_locations)
        if not encs:
            return "人脸特征提取失败", ""

        new_encoding = encs[0]

        if os.path.exists(FACE_DB_PATH):
            with open(FACE_DB_PATH, "rb") as f:
                face_db = pickle.load(f)
        else:
            face_db = {}

        if name in face_db:
            face_db[name].append(new_encoding)
            count = len(face_db[name])
            msg = f"已为「{name}」添加新人脸（当前 {count} 张）"
        else:
            face_db[name] = [new_encoding]
            msg = f"「{name}」注册成功！"

        with open(FACE_DB_PATH, "wb") as f:
            pickle.dump(face_db, f)

        person_dir = os.path.join("face_db", name)
        os.makedirs(person_dir, exist_ok=True)
        idx = len(os.listdir(person_dir)) + 1
        img_path = os.path.join(person_dir, f"{idx:03d}.jpg")
        cv2.imwrite(img_path, frame)

        reset_models()
        return msg, img_path

    except Exception as e:
        return f"注册失败：{str(e)}", ""


def process_image(image):
    """处理上传的图片"""
    yolo_model, known_names, known_encodings, face_db = get_models()
    if image is None:
        return None, "请上传图片", None

    result_frame, attendance = detect_and_recognize(image, yolo_model, known_names, known_encodings)
    if result_frame is None:
        return None, "无法读取图片", None

    if attendance:
        info_text = f"签到成功 {len(attendance)} 人：\n"
        for i, (name, time) in enumerate(attendance.items(), 1):
            info_text += f"  {i}. {name} - {time}\n"
    else:
        info_text = "未检测到已注册人脸"

    csv_path = None
    if attendance:
        csv_path, _ = save_attendance_log(attendance, name_prefix="web")

    # 签到成功后清空图片，让下一个人可以立即签到
    if attendance:
        result_frame = None

    return result_frame, info_text, csv_path


def process_batch(images):
    """批量处理"""
    yolo_model, known_names, known_encodings, face_db = get_models()
    if not images:
        return None, "请上传图片", None

    all_attendance = {}
    result_frames = []

    for image in images:
        result_frame, attendance = detect_and_recognize(image, yolo_model, known_names, known_encodings)
        if result_frame is not None:
            result_frames.append(result_frame)
            for name, time in attendance.items():
                if name not in all_attendance:
                    all_attendance[name] = time

    if not result_frames:
        return None, "无法处理图片", None

    if all_attendance:
        info_text = f"批量签到完成，共 {len(all_attendance)} 人：\n"
        for i, (name, time) in enumerate(all_attendance.items(), 1):
            info_text += f"  {i}. {name} - {time}\n"
    else:
        info_text = "未检测到已注册人脸"

    csv_path = None
    if all_attendance:
        csv_path, _ = save_attendance_log(all_attendance, name_prefix="batch")

    return result_frames[0], info_text, csv_path


def get_all_records():
    """获取所有签到记录"""
    df = load_all_attendance()
    if df.empty:
        return "暂无签到记录"
    text = f"签到记录（共 {len(df)} 条）：\n"
    for _, row in df.head(30).iterrows():
        text += f"  {row['姓名']} - {row['签到时间']}\n"
    return text


def get_visualization():
    """生成可视化"""
    df, person_stats = get_stats()

    time_buf = None
    rate_buf = None

    if df is not None and not df.empty:
        plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
        plt.rcParams['axes.unicode_minus'] = False
        df = df.copy()
        df['小时'] = pd.to_datetime(df['签到时间'], errors='coerce').dt.hour
        hour_counts = df.groupby('小时').size()

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(hour_counts.index, hour_counts.values, color='steelblue')
        ax.set_xlabel('小时')
        ax.set_ylabel('签到人数')
        ax.set_title('签到时间分布（按小时）')
        ax.set_xticks(range(0, 24))
        plt.tight_layout()
        time_buf = io.BytesIO()
        plt.savefig(time_buf, format='png', dpi=100)
        plt.close()
        time_buf.seek(0)
        time_buf = Image.open(time_buf)

    if person_stats is not None and not person_stats.empty:
        plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
        plt.rcParams['axes.unicode_minus'] = False
        fig, ax = plt.subplots(figsize=(10, 6))
        names = person_stats['姓名'].tolist()[:15]
        counts = person_stats['次数'].tolist()[:15]
        colors = plt.cm.Blues(np.linspace(0.4, 1, len(names)))
        bars = ax.barh(names[::-1], counts[::-1], color=colors[::-1])
        ax.set_xlabel('签到次数')
        ax.set_title('各人员签到次数统计（前15名）')
        for bar, count in zip(bars, counts[::-1]):
            ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2, str(count), va='center')
        plt.tight_layout()
        rate_buf = io.BytesIO()
        plt.savefig(rate_buf, format='png', dpi=100)
        plt.close()
        rate_buf.seek(0)
        rate_buf = Image.open(rate_buf)

    return time_buf, rate_buf, person_stats if person_stats is not None else pd.DataFrame()


def export_csv_fn():
    """导出CSV"""
    df = load_all_attendance()
    if df.empty:
        return None
    export_path = os.path.join(OUTPUT_DIR, f"all_attendance_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
    df.to_csv(export_path, index=False, encoding="utf-8-sig")
    return export_path


def clear_all():
    """清除所有输入输出"""
    return None, "", None


def launch_realtime_attendance():
    """启动实时签到窗口"""
    try:
        subprocess.Popen([sys.executable, "scripts/attendance_system.py"],
                        creationflags=subprocess.CREATE_NEW_CONSOLE)
        return "实时签到窗口已启动！请查看弹出的黑色窗口。按 'q' 退出。"
    except Exception as e:
        return f"启动失败：{str(e)}"


# ===== 创建美化的 Gradio 界面 =====
def create_web_app():
    # 自定义CSS样式
    custom_css = """
    /* 全局样式 */
    .main-header {
        text-align: center;
        padding: 20px 0;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        border-radius: 12px;
        margin-bottom: 20px;
    }
    .main-header h1 {
        color: white !important;
        font-size: 2.5em !important;
        margin: 0 !important;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
    }
    .main-header p {
        color: rgba(255,255,255,0.9) !important;
        font-size: 1.1em !important;
        margin: 10px 0 0 0 !important;
    }
    .feature-card {
        background: #f8fafc;
        border-radius: 10px;
        padding: 15px;
        border-left: 4px solid #667eea;
    }
    .tab-title {
        font-weight: 600;
        font-size: 1.1em;
    }
    .status-success {
        color: #10b981 !important;
        font-weight: 600;
    }
    .status-info {
        color: #3b82f6 !important;
    }
    .footer {
        text-align: center;
        padding: 20px;
        color: #6b7280;
        font-size: 0.9em;
        border-top: 1px solid #e5e7eb;
        margin-top: 30px;
    }
    .gradio-container {
        max-width: 1200px !important;
        margin: auto;
    }
    /* 按钮样式优化 */
    .primary-btn {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%) !important;
        border: none !important;
        transition: transform 0.2s !important;
    }
    .primary-btn:hover {
        transform: scale(1.02) !important;
    }
    """

    with gr.Blocks(
        title="人脸签到系统",
        theme=gr.themes.Soft(
            primary_hue="indigo",
            secondary_hue="purple",
            font=["Microsoft YaHei", "Segoe UI", "sans-serif"],
        ),
        css=custom_css
    ) as app:

        # 顶部标题栏
        gr.HTML("""
        <div class="main-header">
            <h1>👤 人脸签到系统</h1>
            <p>基于 YOLOv11 + face_recognition 的智能签到平台</p>
        </div>
        """)

        with gr.Tabs():
            # ===== Tab1: 快速签到 =====
            with gr.Tab("📸 快速签到"):
                gr.HTML("""
                <div class="feature-card">
                    <strong>💡 使用说明：</strong>上传图片进行签到，签到成功后自动清空，可立即进行下一个人签到
                </div>
                """)

                with gr.Row():
                    with gr.Column(scale=1, min_width=300):
                        image_input = gr.Image(type="numpy", label="上传图片", sources=["upload"])
                        gr.HTML("<div style='text-align:center; margin-top:10px;'>")
                        with gr.Row():
                            submit_btn = gr.Button("🔍 开始签到", variant="primary", size="lg")
                            clear_btn = gr.Button("🗑️ 清除", size="lg")
                        gr.HTML("</div>")

                    with gr.Column(scale=1, min_width=300):
                        image_output = gr.Image(label="检测结果", type="numpy")
                        text_output = gr.Textbox(label="签到结果", lines=4, show_label=True)
                        csv_output = gr.File(label="下载记录")

                submit_btn.click(
                    fn=process_image,
                    inputs=[image_input],
                    outputs=[image_output, text_output, csv_output]
                )

                clear_btn.click(
                    fn=clear_all,
                    inputs=[],
                    outputs=[image_input, image_output, text_output, csv_output]
                )

            # ===== Tab2: 批量签到 =====
            with gr.Tab("📁 批量签到"):
                gr.HTML("""
                <div class="feature-card">
                    <strong>💡 使用说明：</strong>上传多张图片进行批量签到，适合集体签到场景
                </div>
                """)

                with gr.Row():
                    with gr.Column(scale=1, min_width=300):
                        batch_input = gr.File(file_count="multiple", file_types=["image"], label="选择图片（支持多选）")
                        batch_btn = gr.Button("📋 批量签到", variant="primary", size="lg")

                    with gr.Column(scale=1, min_width=300):
                        batch_output = gr.Image(label="结果预览", type="numpy")
                        batch_text = gr.Textbox(label="签到结果", lines=4)
                        batch_csv = gr.File(label="下载记录")

                batch_btn.click(
                    fn=process_batch,
                    inputs=[batch_input],
                    outputs=[batch_output, batch_text, batch_csv]
                )

            # ===== Tab3: 现场注册 =====
            with gr.Tab("📷 现场注册"):
                gr.HTML("""
                <div class="feature-card">
                    <strong>💡 使用说明：</strong>使用摄像头拍照即时注册新人脸，请确保光线充足、正对摄像头
                </div>
                """)

                with gr.Row():
                    with gr.Column(scale=1, min_width=300):
                        reg_image_input = gr.Image(
                            type="numpy",
                            label="摄像头拍照",
                            sources=["webcam"]
                        )
                        reg_name_input = gr.Textbox(label="输入姓名", placeholder="请输入要注册的人员姓名", show_label=True)
                        gr.HTML("<div style='text-align:center; margin-top:10px;'>")
                        reg_btn = gr.Button("✅ 立即注册", variant="primary", size="lg")
                        gr.HTML("</div>")

                    with gr.Column(scale=1, min_width=300):
                        reg_msg_output = gr.Textbox(label="注册结果", lines=3, show_label=True)
                        reg_img_output = gr.Textbox(label="保存路径", lines=2, show_label=True)

                reg_btn.click(
                    fn=register_new_face,
                    inputs=[reg_image_input, reg_name_input],
                    outputs=[reg_msg_output, reg_img_output]
                )

            # ===== Tab4: 上传图片注册 =====
            with gr.Tab("📤 上传注册"):
                gr.HTML("""
                <div class="feature-card">
                    <strong>💡 使用说明：</strong>上传已有照片注册新人脸，支持 JPG/PNG 格式
                </div>
                """)

                with gr.Row():
                    with gr.Column(scale=1, min_width=300):
                        upload_reg_image = gr.Image(
                            type="numpy",
                            label="上传人脸图片",
                            sources=["upload"]
                        )
                        upload_reg_name = gr.Textbox(label="输入姓名", placeholder="请输入要注册的人员姓名", show_label=True)
                        gr.HTML("<div style='text-align:center; margin-top:10px;'>")
                        upload_reg_btn = gr.Button("✅ 立即注册", variant="primary", size="lg")
                        gr.HTML("</div>")

                    with gr.Column(scale=1, min_width=300):
                        upload_reg_msg = gr.Textbox(label="注册结果", lines=3, show_label=True)
                        upload_reg_path = gr.Textbox(label="保存路径", lines=2, show_label=True)

                upload_reg_btn.click(
                    fn=register_new_face,
                    inputs=[upload_reg_image, upload_reg_name],
                    outputs=[upload_reg_msg, upload_reg_path]
                )

            # ===== Tab5: 签到记录 =====
            with gr.Tab("📊 签到记录"):
                gr.HTML("""
                <div class="feature-card">
                    <strong>💡 使用说明：</strong>查看所有签到记录，支持导出CSV格式
                </div>
                """)


                gr.HTML("<div style='margin: 15px 0;'></div>")
                records_display = gr.Textbox(label="签到明细", lines=20, show_label=True, show_copy_button=True)

                gr.HTML("<div style='margin: 10px 0;'></div>")
                with gr.Row():
                    export_btn = gr.Button("📥 导出全部记录", variant="secondary", size="sm")
                    refresh_btn = gr.Button("🔄 刷新记录", variant="secondary", size="sm")

                gr.HTML("<div style='margin: 10px 0;'></div>")
                export_btn.click(fn=export_csv_fn, inputs=[], outputs=[gr.File(label="导出文件")])
                refresh_btn.click(fn=get_all_records, inputs=[], outputs=[records_display])

            # ===== Tab6: 数据可视化 =====
            with gr.Tab("📈 数据可视化"):
                gr.HTML("""
                <div class="feature-card">
                    <strong>💡 使用说明：</strong>查看签到数据统计图表，包括时间分布和人员签到次数
                </div>
                """)

                with gr.Row():
                    time_plot_output = gr.Image(label="📅 签到时间分布（按小时）")
                    rate_plot_output = gr.Image(label="👥 签到次数统计（前15名）")

                gr.HTML("<div style='margin: 15px 0;'></div>")

                with gr.Row():
                    stats_table = gr.DataFrame(label="📋 人员签到明细")

                def refresh_viz():
                    time_buf, rate_buf, stats_df = get_visualization()
                    if stats_df is None or stats_df.empty:
                        stats_df = pd.DataFrame()
                    return time_buf, rate_buf, stats_df

                gr.HTML("<div style='margin: 15px 0;'></div>")
                with gr.Row():
                    viz_export_btn = gr.Button("📥 导出统计数据", variant="secondary", size="sm")
                    viz_refresh_btn = gr.Button("🔄 刷新图表", variant="secondary", size="sm")

                gr.HTML("<div style='margin: 10px 0;'></div>")
                viz_export_btn.click(fn=export_stats_csv_fn, inputs=[], outputs=[gr.File(label="导出文件")])
                viz_refresh_btn.click(fn=refresh_viz, inputs=[], outputs=[time_plot_output, rate_plot_output, stats_table])

            # ===== Tab7: 实时签到 =====
            with gr.Tab("🎥 实时签到"):
                gr.HTML("""
                <div class="feature-card">
                    <strong>💡 使用说明：</strong>启动独立的实时签到窗口，显示摄像头画面并实时检测人脸，按 'q' 退出
                </div>
                """)

                with gr.Row():
                    gr.HTML("<div style='width:100%; text-align:center;'>")
                    realtime_btn = gr.Button("🚀 启动实时签到", variant="primary", size="lg")
                    gr.HTML("</div>")

                realtime_msg = gr.Textbox(label="运行状态", lines=3, show_label=True)

                realtime_btn.click(
                    fn=launch_realtime_attendance,
                    inputs=[],
                    outputs=[realtime_msg]
                )

        gr.HTML("""
        <div class="footer">
            <p>🤖 人脸签到系统 · 基于 YOLOv11 + face_recognition</p>
            <p style="font-size:0.8em; color:#9ca3af;">
                YOLO模型: runs/detect/runs/face/exp12/weights/best.pt ·
                人脸库: face_db/encodings.pkl ·
                置信度: 0.5 · 容忍度: 0.5
            </p>
        </div>
        """)

    return app


def export_stats_csv_fn():
    """导出统计CSV"""
    _, _, stats_df = get_visualization()
    if stats_df is None or stats_df.empty:
        return None
    stats_df = stats_df.copy()
    if '首次签到' in stats_df.columns:
        stats_df['首次签到'] = stats_df['首次签到'].astype(str)
    if '最近签到' in stats_df.columns:
        stats_df['最近签到'] = stats_df['最近签到'].astype(str)
    export_path = os.path.join(OUTPUT_DIR, "attendance_stats_summary.csv")
    stats_df.to_csv(export_path, index=False, encoding="utf-8-sig")
    return export_path


if __name__ == "__main__":
    print("=" * 60)
    print("  🤖 机器学习项目一 - Gradio 人脸签到系统")
    print("  🌐 访问 http://localhost:7865")
    print("=" * 60)

    app = create_web_app()
    app.launch(server_name="0.0.0.0", server_port=7865)
