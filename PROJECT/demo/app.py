"""D04 - Demo Gradio phát hiện đuối nước bằng SSD300 (người viết: Danh).

Upload 1 ảnh hồ bơi -> mô hình vẽ khung Drowning (đỏ) / Swimming (xanh) kèm điểm tin cậy.
Tab Video: upload 1 video -> chạy mô hình trên từng khung hình, trả về video đã vẽ khung (cần thư viện av).
Checkpoint mặc định là best.pt của fold 2 trong RQ1 (val mAP@0.5:0.95 cao nhất trên Development,
không dùng tập Test để chọn). Xem demo/README.md.

Mỗi lần mở app, toàn bộ quá trình chạy được lưu vào demo/runs/ssd300_demo_<thời gian>/
(log, ảnh vào/ra, khung dự đoán, latency). Thêm --wandb offline/online để ghi cả lên W&B.

Chạy từ thư mục PROJECT:
    python demo/app.py
    python demo/app.py --wandb offline
    python demo/app.py --checkpoint <đường dẫn best.pt khác> --device cpu
"""
import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

# in được tiếng Việt trên PowerShell/cmd của Windows (mặc định cp1252 sẽ báo UnicodeEncodeError)
for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8")
    except Exception:
        pass

# để import được src/ khi chạy "python demo/app.py" từ thư mục PROJECT
PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from src.models.interface import CLASS_NAMES  # noqa: E402
from src.models.ssd300 import IMAGE_SIZE, build_ssd300  # noqa: E402
from src.training.checkpoint import load_checkpoint  # noqa: E402

DEFAULT_CHECKPOINT = PROJECT_DIR / "experiments/ssd300/rq1/ssd300_rq1_f2_s42_20261125-085445/best.pt"
COLORS = {0: (230, 30, 30), 1: (30, 120, 230)}      # Drowning đỏ, Swimming xanh
RUNS_DIR = PROJECT_DIR / "demo/runs"                 # mỗi lần mở app tạo 1 thư mục con ở đây
WANDB_PROJECT = "pool-drowning-detection"            # cùng project W&B với các run RQ1
CSV_COLUMNS = ["no", "time", "input_name", "width", "height", "threshold", "num_boxes", "num_drowning",
               "num_swimming", "max_score", "latency_ms", "input_file", "result_file"]
VIDEO_CSV_COLUMNS = ["no", "time", "input_name", "width", "height", "fps", "threshold", "frame_step",
                     "num_frames", "frames_with_drowning", "mean_latency_ms", "result_file"]
FRAME_CSV_COLUMNS = ["frame", "time_s", "num_drowning", "num_swimming", "max_score", "latency_ms"]

# 3 ảnh ví dụ lấy từ tập val của fold 2 (Development), không lấy ảnh Test
EXAMPLE_FILES = [
    "17_mp4-0024_jpg.rf.dcf08f38e2c8f215ddf741ff081ad045.jpg",
    "13_mp4-0010_jpg.rf.da3f1f104ad516223cc9249ab3cf9797.jpg",
    "13_mp4-0004_jpg.rf.e821000c50920a1fb9eed0347c6b5c3f.jpg",
]

WARNING_TEXT = ("Đây là demo của đồ án môn học, mô hình còn nhầm lớp và bỏ sót người "
                "(`mAP@0.5:0.95` khoảng 0.30). Không dùng thay cho nhân viên cứu hộ hay hệ thống giám sát thật.")


def short_path(path):
    """Đường dẫn tương đối so với PROJECT (gọn hơn, và tránh ký tự tiếng Việt khi ghi lên W&B)."""
    try:
        return Path(path).resolve().relative_to(PROJECT_DIR).as_posix()
    except ValueError:
        return str(path)


def load_model(checkpoint_path, device):
    """Dựng SSD300 rỗng rồi nạp trọng số từ best.pt (không cần tải lại weights COCO)."""
    model = build_ssd300({"pretrained": None})
    ckpt = load_checkpoint(checkpoint_path, model=model, map_location=device)
    model.to(device)
    model.eval()
    print(f"Đã nạp {checkpoint_path} (epoch {ckpt.get('epoch')}, val mAP@0.5:0.95 = {ckpt.get('best_metric')})")
    return model, ckpt


def image_to_tensor(image):
    """Giống transform val của dataset: resize 300x300 (bilinear), đưa về [0, 1], không normalize."""
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
    x = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
    x = x.view(IMAGE_SIZE, IMAGE_SIZE, 3).permute(2, 0, 1).float() / 255.0
    return x


def get_font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:            # Pillow cũ không có tham số size
        return ImageFont.load_default()


def draw_boxes(image, boxes, labels, scores):
    """Vẽ khung và nhãn lên bản sao của ảnh."""
    out = image.copy()
    draw = ImageDraw.Draw(out)
    line = max(2, out.width // 250)
    font = get_font(max(12, out.width // 40))
    for box, label, score in zip(boxes, labels, scores):
        x1, y1, x2, y2 = box
        color = COLORS[label]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line)
        text = f"{CLASS_NAMES[label]} {score:.2f}"
        tx1, ty1, tx2, ty2 = draw.textbbox((x1, y1), text, font=font)
        ty = y1 - (ty2 - ty1) - 4 if y1 - (ty2 - ty1) - 4 > 0 else y1   # chữ nằm trên khung, sát mép thì vào trong
        draw.rectangle([x1, ty, x1 + (tx2 - tx1) + 6, ty + (ty2 - ty1) + 4], fill=color)
        draw.text((x1 + 3, ty), text, fill=(255, 255, 255), font=font)
    return out


class DemoLogger:
    """Lưu lại toàn bộ quá trình chạy demo vào demo/runs/<run_name>/ (và W&B nếu bật).

    run_info.json        : checkpoint, máy, thời gian bắt đầu/kết thúc, tổng kết
    demo_log.txt         : nhật ký dạng chữ, mỗi sự kiện 1 dòng
    predictions_log.csv  : mỗi lần bấm Phát hiện là 1 dòng (ngưỡng, số khung, latency...)
    images/              : ảnh đầu vào và ảnh kết quả của từng lần
    detections/          : danh sách khung của từng lần (json)
    videos_log.csv       : mỗi video là 1 dòng (số khung hình, số khung hình có Drowning...)
    videos/              : video kết quả và bảng từng khung hình của mỗi video
    """

    def __init__(self, run_dir, info, wandb_mode="disabled"):
        self.run_dir = Path(run_dir)
        (self.run_dir / "images").mkdir(parents=True, exist_ok=True)
        (self.run_dir / "detections").mkdir(parents=True, exist_ok=True)
        (self.run_dir / "videos").mkdir(parents=True, exist_ok=True)
        self.info = info
        self.count = 0
        self.video_count = 0
        self.video_csv_path = self.run_dir / "videos_log.csv"
        with open(self.video_csv_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(VIDEO_CSV_COLUMNS)
        self.latencies = []
        self.n_drown_total = 0
        self.n_swim_total = 0
        self.csv_path = self.run_dir / "predictions_log.csv"
        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(CSV_COLUMNS)

        self.wandb_run = None
        if wandb_mode != "disabled":
            try:
                import wandb
                self.wandb_run = wandb.init(project=WANDB_PROJECT, name=self.run_dir.name, job_type="demo",
                                            group="ssd300_demo", tags=["ssd300", "demo"], config=info,
                                            dir=str(self.run_dir), mode=wandb_mode)
                self.info["wandb_url"] = getattr(self.wandb_run, "url", None)
            except Exception as e:      # chưa cài wandb, chưa login... thì vẫn lưu file local bình thường
                self.log(f"Không bật được W&B ({e!r}), chỉ lưu file local")
        self.save_info()
        self.log(f"Bắt đầu demo, checkpoint {info['checkpoint']}, device {info['device']}")

    def log(self, text):
        line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {text}"
        print(line)
        with open(self.run_dir / "demo_log.txt", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def save_info(self):
        (self.run_dir / "run_info.json").write_text(json.dumps(self.info, indent=2, ensure_ascii=False),
                                                    encoding="utf-8")

    def save_prediction(self, input_name, image, result_image, threshold, rows, latency_ms):
        self.count += 1
        no = f"{self.count:04d}"
        input_file = f"images/{no}_input.jpg"
        result_file = f"images/{no}_result.jpg"
        image.save(self.run_dir / input_file, quality=90)
        result_image.save(self.run_dir / result_file, quality=90)

        detections = [{"label": r[0], "score": r[1], "box_xyxy": r[2:]} for r in rows]
        (self.run_dir / "detections" / f"{no}.json").write_text(
            json.dumps({"input": input_name, "threshold": threshold, "detections": detections},
                       indent=2, ensure_ascii=False), encoding="utf-8")

        n_drown = sum(1 for r in rows if r[0] == "Drowning")
        n_swim = len(rows) - n_drown
        max_score = max([r[1] for r in rows], default=0.0)
        row = [no, f"{datetime.now():%Y-%m-%d %H:%M:%S}", input_name, image.width, image.height, threshold,
               len(rows), n_drown, n_swim, max_score, round(latency_ms, 1), input_file, result_file]
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(row)

        self.latencies.append(latency_ms)
        self.n_drown_total += n_drown
        self.n_swim_total += n_swim
        self.log(f"#{no} {input_name} | ngưỡng {threshold:.2f} | {len(rows)} khung "
                 f"({n_drown} Drowning, {n_swim} Swimming) | {latency_ms:.1f} ms")

        if self.wandb_run is not None:
            import wandb
            self.wandb_run.log({"prediction_no": self.count, "threshold": threshold, "num_boxes": len(rows),
                                "num_drowning": n_drown, "num_swimming": n_swim, "max_score": max_score,
                                "latency_ms": latency_ms,
                                "result_image": wandb.Image(result_image, caption=f"#{no} {input_name}")})

    def next_video_path(self):
        """Đường dẫn để ghi video kết quả tiếp theo."""
        self.video_count += 1
        return self.run_dir / "videos" / f"{self.video_count:04d}_result.mp4"

    def save_video(self, input_name, width, height, fps, threshold, frame_step, frame_rows, result_path):
        no = f"{self.video_count:04d}"
        with open(self.run_dir / "videos" / f"{no}_frames.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(FRAME_CSV_COLUMNS)
            writer.writerows(frame_rows)

        n_frames = len(frame_rows)
        n_drown_frames = sum(1 for r in frame_rows if r[2] > 0)
        latencies = [r[5] for r in frame_rows]
        mean_latency = round(sum(latencies) / len(latencies), 1) if latencies else 0.0
        result_file = f"videos/{no}_result.mp4"
        row = [no, f"{datetime.now():%Y-%m-%d %H:%M:%S}", input_name, width, height, round(fps, 2), threshold,
               frame_step, n_frames, n_drown_frames, mean_latency, result_file]
        with open(self.video_csv_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(row)
        self.log(f"Video #{no} {input_name} | ngưỡng {threshold:.2f} | {n_frames} khung hình, "
                 f"{n_drown_frames} khung hình có Drowning | {mean_latency:.1f} ms/khung hình")

        if self.wandb_run is not None:
            import wandb
            self.wandb_run.log({"video_no": self.video_count, "video_num_frames": n_frames,
                                "video_frames_with_drowning": n_drown_frames,
                                "video_mean_latency_ms": mean_latency,
                                "result_video": wandb.Video(str(result_path), caption=f"#{no} {input_name}")})

    def finish(self):
        self.info["finished"] = datetime.now().isoformat(timespec="seconds")
        self.info["num_predictions"] = self.count
        self.info["num_videos"] = self.video_count
        self.info["total_drowning_boxes"] = self.n_drown_total
        self.info["total_swimming_boxes"] = self.n_swim_total
        if self.latencies:
            self.info["mean_latency_ms"] = round(sum(self.latencies) / len(self.latencies), 1)
        self.save_info()
        self.log(f"Kết thúc demo: {self.count} lần dự đoán, lưu tại {self.run_dir}")
        if self.wandb_run is not None:
            self.wandb_run.summary.update({k: v for k, v in self.info.items() if isinstance(v, (int, float))})
            # lưu thêm bảng CSV lên W&B
            import wandb
            with open(self.csv_path, encoding="utf-8") as f:
                data = list(csv.reader(f))
            self.wandb_run.log({"predictions_table": wandb.Table(columns=data[0], data=data[1:])})
            self.wandb_run.finish()


def detect(model, device, image, score_threshold):
    """Chạy mô hình trên 1 ảnh PIL. Trả về boxes (theo kích thước ảnh gốc), labels, scores, latency (ms)."""
    w, h = image.size
    x = image_to_tensor(image).to(device)

    t0 = time.perf_counter()
    with torch.no_grad():
        pred = model.predict([x], score_threshold=score_threshold)[0]
    if device == "cuda":
        torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - t0) * 1000

    # box trả về theo ảnh 300x300 -> nhân về kích thước ảnh upload (ảnh nào cũng được, không chỉ 640)
    scale = torch.tensor([w / IMAGE_SIZE, h / IMAGE_SIZE, w / IMAGE_SIZE, h / IMAGE_SIZE])
    boxes = (pred["boxes"].cpu() * scale).tolist()
    labels = pred["labels"].cpu().tolist()
    scores = pred["scores"].cpu().tolist()
    return boxes, labels, scores, latency_ms


def make_predict_fn(model, device, logger=None):
    def predict(image_path, score_threshold):
        if image_path is None:
            return None, [], "Chưa có ảnh. Hãy upload 1 ảnh hồ bơi."
        image = Image.open(image_path).convert("RGB")
        boxes, labels, scores, latency_ms = detect(model, device, image, score_threshold)

        result_image = draw_boxes(image, boxes, labels, scores)
        rows = []
        for box, label, score in zip(boxes, labels, scores):
            rows.append([CLASS_NAMES[label], round(score, 3)] + [round(v) for v in box])

        n_drown = labels.count(0)
        n_swim = labels.count(1)
        summary = f"Phát hiện {len(labels)} người: {n_drown} Drowning, {n_swim} Swimming (ngưỡng {score_threshold:.2f})."
        if n_drown > 0:
            summary = "CẢNH BÁO: có người nghi đuối nước. " + summary

        if logger is not None:
            try:
                logger.save_prediction(Path(image_path).name, image, result_image, score_threshold, rows, latency_ms)
            except Exception as e:      # lỗi khi lưu log không được làm hỏng kết quả hiển thị
                print("Lỗi khi lưu log:", e)
        return result_image, rows, summary

    return predict


def make_video_fn(model, device, logger):
    """Chạy mô hình trên từng khung hình của video, ghi ra video mới đã vẽ khung (mp4, H.264)."""
    import gradio as gr

    def predict_video(video_path, score_threshold, frame_step, progress=gr.Progress()):
        if video_path is None:
            return None, [], "Chưa có video. Hãy upload 1 video hồ bơi."
        try:
            import av
        except ImportError:
            return None, [], "Chưa cài thư viện av. Chạy: pip install av"

        frame_step = int(frame_step)
        input_container = av.open(video_path)
        in_stream = input_container.streams.video[0]
        fps = float(in_stream.average_rate or 25)
        total = in_stream.frames or 0          # có video không ghi số khung hình thì = 0
        # chỉ xử lý 1 trong mỗi frame_step khung hình -> video ra có fps nhỏ hơn tương ứng
        out_fps = max(1, round(fps / frame_step))

        result_path = logger.next_video_path()
        output_container = av.open(str(result_path), mode="w")
        out_stream = None

        frame_rows = []        # mỗi khung hình đã xử lý: frame, giây, số Drowning, số Swimming, score cao nhất, ms
        drown_seconds = []     # các giây có Drowning (để ghi vào tóm tắt)
        for i, frame in enumerate(input_container.decode(video=0)):
            if i % frame_step != 0:
                continue
            image = frame.to_image().convert("RGB")
            if out_stream is None:
                # H.264 + yuv420p thì trình duyệt mới phát được, cần chiều rộng/cao là số chẵn
                out_w, out_h = image.width // 2 * 2, image.height // 2 * 2
                out_stream = output_container.add_stream("libx264", rate=out_fps)
                out_stream.width, out_stream.height = out_w, out_h
                out_stream.pix_fmt = "yuv420p"

            boxes, labels, scores, latency_ms = detect(model, device, image, score_threshold)
            result_image = draw_boxes(image, boxes, labels, scores)
            if result_image.size != (out_w, out_h):
                result_image = result_image.crop((0, 0, out_w, out_h))
            for packet in out_stream.encode(av.VideoFrame.from_image(result_image)):
                output_container.mux(packet)

            second = round(i / fps, 2)
            n_drown = labels.count(0)
            frame_rows.append([i, second, n_drown, labels.count(1), round(max(scores, default=0.0), 3),
                               round(latency_ms, 1)])
            if n_drown > 0 and int(second) not in drown_seconds:
                drown_seconds.append(int(second))
            if total:
                progress(min(1.0, (i + 1) / total), desc="Đang xử lý video")

        if out_stream is not None:
            for packet in out_stream.encode():     # ghi nốt các khung hình còn trong bộ đệm
                output_container.mux(packet)
        output_container.close()
        input_container.close()

        if not frame_rows:
            return None, [], "Không đọc được khung hình nào trong video."

        try:
            logger.save_video(Path(video_path).name, image.width, image.height, fps, score_threshold, frame_step,
                              frame_rows, result_path)
        except Exception as e:          # lỗi khi lưu log không được làm hỏng kết quả hiển thị
            print("Lỗi khi lưu log video:", e)

        n_drown_frames = sum(1 for r in frame_rows if r[2] > 0)
        summary = (f"Đã xử lý {len(frame_rows)} khung hình (lấy 1/{frame_step} khung hình, ngưỡng {score_threshold:.2f}). "
                   f"{n_drown_frames} khung hình có Drowning.")
        if drown_seconds:
            summary = ("CẢNH BÁO: có người nghi đuối nước ở giây " + ", ".join(str(s) for s in drown_seconds[:20])
                       + (" ..." if len(drown_seconds) > 20 else "") + ". " + summary)
        # bảng chỉ hiện các khung hình có Drowning cho gọn
        table = [[r[1], r[2], r[3], r[4]] for r in frame_rows if r[2] > 0]
        return str(result_path), table, summary

    return predict_video


def main():
    p = argparse.ArgumentParser(description="D04 - Demo Gradio SSD300")
    p.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true", help="tạo link công khai tạm thời (dùng trên Kaggle/Colab)")
    p.add_argument("--wandb", default="disabled", choices=["disabled", "offline", "online"],
                   help="ghi thêm lên W&B (mặc định tắt, file local luôn được lưu)")
    p.add_argument("--runs-dir", default=str(RUNS_DIR), help="thư mục lưu log các lần chạy demo")
    args = p.parse_args()

    import gradio as gr

    # Trên GTX 1650 (torch 2.14 + CUDA 13), cuDNN báo lỗi CUDNN_STATUS_EXECUTION_FAILED sau khoảng 250 lần
    # dự đoán liên tiếp (hay gặp khi chạy video) làm app bị sập. Tắt cuDNN thì hết lỗi, tốc độ gần như không đổi.
    torch.backends.cudnn.enabled = False

    model, ckpt = load_model(args.checkpoint, args.device)
    run_dir = Path(args.runs_dir) / f"ssd300_demo_{datetime.now():%Y%m%d-%H%M%S}"
    info = {"run_name": run_dir.name, "started": datetime.now().isoformat(timespec="seconds"),
            "checkpoint": short_path(args.checkpoint), "checkpoint_experiment_id": ckpt.get("experiment_id"),
            "checkpoint_epoch": ckpt.get("epoch"), "checkpoint_val_map50_95": ckpt.get("best_metric"),
            "device": args.device,
            "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else "cpu",
            "torch_version": torch.__version__, "gradio_version": gr.__version__,
            "image_size": IMAGE_SIZE, "default_threshold": 0.25, "wandb_mode": args.wandb}
    logger = DemoLogger(run_dir, info, wandb_mode=args.wandb)
    predict = make_predict_fn(model, args.device, logger)
    predict_video = make_video_fn(model, args.device, logger)

    image_dir = PROJECT_DIR / "data/raw/images"
    examples = [[str(image_dir / f), 0.25] for f in EXAMPLE_FILES if (image_dir / f).exists()]

    with gr.Blocks(title="SSD300 Drowning Detection") as demo:
        gr.Markdown("# Demo phát hiện đuối nước - SSD300\n"
                    "Upload ảnh hoặc video hồ bơi. Khung **đỏ** = Drowning, khung **xanh** = Swimming.\n\n"
                    f"> {WARNING_TEXT}")
        with gr.Tab("Ảnh"):
            with gr.Row():
                with gr.Column():
                    inp = gr.Image(type="filepath", label="Ảnh đầu vào")   # filepath để ghi được tên ảnh vào log
                    thr = gr.Slider(0.05, 0.95, value=0.25, step=0.05, label="Ngưỡng điểm tin cậy (score threshold)")
                    btn = gr.Button("Phát hiện", variant="primary")
                with gr.Column():
                    out_img = gr.Image(type="pil", label="Kết quả")
                    out_text = gr.Textbox(label="Tóm tắt")
            out_table = gr.Dataframe(headers=["Lớp", "Score", "x1", "y1", "x2", "y2"], label="Danh sách khung")

            btn.click(predict, inputs=[inp, thr], outputs=[out_img, out_table, out_text])
            thr.release(predict, inputs=[inp, thr], outputs=[out_img, out_table, out_text])
            if examples:
                gr.Examples(examples=examples, inputs=[inp, thr], label="Ảnh ví dụ (tập val fold 2)")

        with gr.Tab("Video"):
            with gr.Row():
                with gr.Column():
                    v_inp = gr.Video(label="Video đầu vào")
                    v_thr = gr.Slider(0.05, 0.95, value=0.25, step=0.05, label="Ngưỡng điểm tin cậy (score threshold)")
                    v_step = gr.Slider(1, 10, value=1, step=1,
                                       label="Lấy 1 trong mỗi N khung hình (N lớn thì chạy nhanh hơn)")
                    v_btn = gr.Button("Phát hiện trên video", variant="primary")
                with gr.Column():
                    v_out = gr.Video(label="Kết quả")
                    v_text = gr.Textbox(label="Tóm tắt")
            v_table = gr.Dataframe(headers=["Giây", "Số Drowning", "Số Swimming", "Score cao nhất"],
                                   label="Các khung hình có Drowning")
            v_btn.click(predict_video, inputs=[v_inp, v_thr, v_step], outputs=[v_out, v_table, v_text])

    try:
        # allowed_paths: cho phép Gradio trả về video kết quả nằm trong thư mục log
        demo.launch(server_port=args.port, share=args.share, allowed_paths=[str(run_dir)])
    finally:                        # bấm Ctrl+C để tắt -> vẫn ghi tổng kết và đóng run W&B
        logger.finish()


if __name__ == "__main__":
    main()
