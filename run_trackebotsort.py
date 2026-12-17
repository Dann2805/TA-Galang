import cv2
import time
import numpy as np
from collections import deque, Counter
from ultralytics import YOLO

DET_MODEL_PATH = "yolo11m.pt"
CLS_MODEL_PATH = r"runs\classify\runs_cafe_cls\exp_aktivitas_kafe\weights\best.pt"
PILIHAN_TRACKER = "custom_botsort.yaml"
VIDEO_PATH = "cafe3.mp4"

DAFTAR_AKTIVITAS = ["diam", "makan", "minum", "telepon", "menulis_laptop", "membaca"]

WARNA_AKTIVITAS = {
    "diam": (200, 200, 200),
    "makan": (0, 255, 0),
    "minum": (255, 200, 0),
    "telepon": (0, 140, 255),
    "menulis_laptop": (255, 0, 255),
    "membaca": (0, 255, 255),
}

DET_CONF = 0.35
DET_IOU = 0.55
MIN_BOX_HEIGHT = 40
MIN_STABLE_FRAMES = 15

CLS_INTERVAL_FRAMES = 5
CLS_CONF_THRESHOLD = 0.55
CLS_BUFFER_SIZE = 12

queue_pts = []
dwell_pts = []
drawing_mode = "queue"


def select_roi(event, x, y, flags, param):
    global queue_pts, dwell_pts, drawing_mode
    if event == cv2.EVENT_LBUTTONDOWN:
        if drawing_mode == "queue":
            queue_pts.append([x, y])
        elif drawing_mode == "dwell":
            dwell_pts.append([x, y])


def draw_hud_label(img, text, pos, text_color=(0, 255, 0), bg_color=(0, 0, 0), scale=0.65, thickness=2):
    x, y = pos
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    cv2.rectangle(img, (x - 4, y - th - 6), (x + tw + 4, y + 4), bg_color, -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, text_color, thickness)


def main():
    global drawing_mode, queue_pts, dwell_pts

    det_model = YOLO(DET_MODEL_PATH)
    cls_model = YOLO(CLS_MODEL_PATH)
    cls_names = cls_model.names  # Pakai nama kelas asli dari model yang terlatih

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"[ERROR] Gagal membuka video: {VIDEO_PATH}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 30.0

    ret, first_frame = cap.read()
    if not ret:
        print("[ERROR] Gagal membaca frame pertama video.")
        return

    cv2.namedWindow("Setup Zona Interaktif")
    cv2.setMouseCallback("Setup Zona Interaktif", select_roi)

    while True:
        temp_frame = first_frame.copy()
        if len(queue_pts) > 0:
            cv2.polylines(temp_frame, [np.array(queue_pts, np.int32)], isClosed=False, color=(255, 0, 0), thickness=2)
        if len(dwell_pts) > 0:
            cv2.polylines(temp_frame, [np.array(dwell_pts, np.int32)], isClosed=False, color=(255, 0, 255), thickness=2)

        draw_hud_label(
            temp_frame,
            f"Mode: Zona {drawing_mode.upper()} ('d' ganti, 'r' reset, ENTER mulai)",
            (20, 40), text_color=(0, 255, 255), scale=0.55, thickness=2
        )
        cv2.imshow("Setup Zona Interaktif", temp_frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("d"):
            drawing_mode = "dwell"
        elif key == ord("r"):
            queue_pts.clear()
            dwell_pts.clear()
            drawing_mode = "queue"
        elif key in (13, 32):
            if len(queue_pts) >= 3 or len(dwell_pts) >= 3:
                break

    cv2.destroyWindow("Setup Zona Interaktif")

    queue_zone_poly = np.array(queue_pts, np.int32) if len(queue_pts) >= 3 else np.array([], np.int32)
    dwell_zone_poly = np.array(dwell_pts, np.int32) if len(dwell_pts) >= 3 else np.array([], np.int32)

    id_unik = set()
    queue_timers = {}
    dwell_timers = {}
    frame_history = {}
    activity_timers = {}
    activity_buffer = {}
    current_activity = {}

    default_act = "diam" if "diam" in DAFTAR_AKTIVITAS else DAFTAR_AKTIVITAS[0]
    frame_idx = 0

    try:
        while cap.isOpened():
            waktu_mulai = time.time()
            success, frame = cap.read()
            if not success:
                break

            frame_idx += 1
            h_img, w_img, _ = frame.shape

            results = det_model.track(
                frame, persist=True, tracker=PILIHAN_TRACKER,
                conf=DET_CONF, iou=DET_IOU, classes=[0], verbose=False
            )

            if results[0].boxes is not None and results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                track_ids = results[0].boxes.id.int().cpu().tolist()

                for box, track_id in zip(boxes, track_ids):
                    x1, y1, x2, y2 = map(int, box)

                    # Abaikan box kecil atau yang terlalu mepet batas bawah layar
                    if (y2 - y1) < MIN_BOX_HEIGHT or y2 > (h_img - 35):
                        continue

                    frame_history[track_id] = frame_history.get(track_id, 0) + 1
                    if frame_history[track_id] <= MIN_STABLE_FRAMES:
                        continue

                    id_unik.add(track_id)
                    foot_point = (int((x1 + x2) / 2), int(y2))

                    in_queue = len(queue_zone_poly) >= 3 and cv2.pointPolygonTest(queue_zone_poly, foot_point, False) >= 0
                    in_dwell = len(dwell_zone_poly) >= 3 and cv2.pointPolygonTest(dwell_zone_poly, foot_point, False) >= 0

                    if track_id not in queue_timers:
                        queue_timers[track_id] = 0.0
                    if track_id not in dwell_timers:
                        dwell_timers[track_id] = 0.0
                    if track_id not in activity_timers:
                        activity_timers[track_id] = {act: 0.0 for act in DAFTAR_AKTIVITAS}
                        activity_buffer[track_id] = deque(maxlen=CLS_BUFFER_SIZE)
                        current_activity[track_id] = default_act

                    if in_queue:
                        queue_timers[track_id] += (1.0 / fps)
                    if in_dwell:
                        dwell_timers[track_id] += (1.0 / fps)

                    if frame_idx % CLS_INTERVAL_FRAMES == 0:
                        bw, bh = x2 - x1, y2 - y1
                        cx1 = max(0, x1 - int(bw * 0.06))
                        cy1 = max(0, y1 - int(bh * 0.06))
                        cx2 = min(w_img, x2 + int(bw * 0.06))
                        cy2 = min(h_img, y2 + int(bh * 0.12))

                        crop = frame[cy1:cy2, cx1:cx2]
                        if crop.size > 0:
                            cls_res = cls_model(crop, imgsz=224, verbose=False)
                            top1_idx = int(cls_res[0].probs.top1)
                            top1_conf = float(cls_res[0].probs.top1conf)
                            pred_label = cls_names.get(top1_idx, default_act)

                            if top1_conf >= CLS_CONF_THRESHOLD and pred_label in activity_timers[track_id]:
                                activity_buffer[track_id].append(pred_label)
                            else:
                                activity_buffer[track_id].append(default_act)

                            if activity_buffer[track_id]:
                                current_activity[track_id] = Counter(activity_buffer[track_id]).most_common(1)[0][0]

                    act_now = current_activity[track_id]
                    activity_timers[track_id][act_now] += (1.0 / fps)

                    box_color = WARNA_AKTIVITAS.get(act_now, (0, 255, 0)) if (in_queue or in_dwell) else (0, 0, 255)
                    text_color = (0, 255, 255) if (in_queue or in_dwell) else (255, 255, 255)

                    cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

                    q_time = queue_timers[track_id]
                    d_time = dwell_timers[track_id]
                    label = f"ID:{track_id} | {act_now} | Q:{q_time:.1f}s D:{d_time:.1f}s"

                    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
                    top_y = max(14, y1 - 6)
                    cv2.rectangle(frame, (x1, top_y - th - 4), (x1 + tw + 4, top_y + 2), (0, 0, 0), -1)
                    cv2.putText(frame, label, (x1 + 2, top_y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, text_color, 1)

            if len(queue_zone_poly) >= 3:
                cv2.polylines(frame, [queue_zone_poly], isClosed=True, color=(255, 0, 0), thickness=2)
            if len(dwell_zone_poly) >= 3:
                cv2.polylines(frame, [dwell_zone_poly], isClosed=True, color=(255, 0, 255), thickness=2)

            system_fps = 1.0 / max(1e-5, (time.time() - waktu_mulai))
            draw_hud_label(frame, f"System FPS: {system_fps:.1f}", (20, 40), text_color=(0, 255, 0))
            draw_hud_label(frame, f"Total Pengunjung Unik: {len(id_unik)}", (20, 78), text_color=(0, 200, 255))

            cv2.imshow("Analisis Kafe - Rapih", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()

        print("\n=== LAPORAN AKHIR ANALITIK KAFE ===")
        print(f"Total Unique ID Valid: {len(id_unik)}")
        for tid in sorted(id_unik):
            q_val = queue_timers.get(tid, 0.0)
            d_val = dwell_timers.get(tid, 0.0)
            acts = activity_timers.get(tid, {})
            rincian_act = ", ".join([f"{k}: {v:.1f}s" for k, v in acts.items() if v >= 0.5])
            print(f"ID {tid} -> Queue: {q_val:.1f}s | Dwell: {d_val:.1f}s | Aktivitas: {rincian_act if rincian_act else '-'}")


if __name__ == "__main__":
    main()