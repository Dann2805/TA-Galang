import time
import cv2
import numpy as np
from boxmot import OcSort
from ultralytics import YOLO


def main():
    model = YOLO("yolo11m.pt")
    tracker = OcSort(
        det_thresh=0.3,
        max_age=120,
        min_hits=3,
        iou_threshold=0.2,
        per_class=False,
    )

    cap = cv2.VideoCapture("cafe3.mp4")
    if not cap.isOpened():
        raise RuntimeError("Gagal membuka video CCTVTEST.mp4")

    id_unik = set()
    waktu_masuk_ms = {}
    durasi_terakhir_detik = {}

    print("Mulai analitik OC-SORT... (Tekan 'q' untuk berhenti)")

    try:
        while cap.isOpened():
            waktu_mulai = time.perf_counter()
            success, frame = cap.read()
            if not success:
                break

            pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            if pos_ms <= 0:
                pos_ms = time.perf_counter() * 1000.0

            results = model.predict(frame, conf=0.3, classes=[0], verbose=False)
            dets = results[0].boxes.data.cpu().numpy()
            if len(dets) == 0:
                dets = np.empty((0, 6), dtype=np.float32)

            tracks = tracker.update(dets, frame)
            if tracks is None or len(tracks) == 0:
                tracks = np.empty((0, 7), dtype=np.float32)

            for track in tracks:
                x1, y1, x2, y2 = int(track[0]), int(track[1]), int(track[2]), int(track[3])
                track_id = int(track[4])

                id_unik.add(track_id)
                if track_id not in waktu_masuk_ms:
                    waktu_masuk_ms[track_id] = pos_ms

                durasi_detik = max(0.0, (pos_ms - waktu_masuk_ms[track_id]) / 1000.0)
                durasi_terakhir_detik[track_id] = durasi_detik

                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                label = f"ID: {track_id} | {durasi_detik:.1f}s"
                cv2.putText(
                    frame,
                    label,
                    (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                )

            waktu_proses = time.perf_counter() - waktu_mulai
            fps = 1.0 / waktu_proses if waktu_proses > 0 else 0.0

            cv2.putText(frame, f"FPS: {fps:.1f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"Total Pengunjung: {len(id_unik)}",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
            )

            cv2.imshow("Analitik - OC-SORT", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()

        print("\n=== LAPORAN OC-SORT ===")
        for tid, durasi in sorted(durasi_terakhir_detik.items()):
            print(f"ID {tid}: {durasi:.1f} detik")
        print(f"Total Counting: {len(id_unik)}")


if __name__ == "__main__":
    main()