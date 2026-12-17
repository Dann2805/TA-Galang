import cv2
import time
import numpy as np
from ultralytics import YOLO
from boxmot import DeepOcSort

def main():
    model = YOLO("yolo11m.pt")
    
    # Inisialisasi Deep OC-SORT dengan pengenalan visual (ReID) dan GPU
    tracker = DeepOcSort(
        reid_weights='osnet_x0_25_msmt17.pt', 
        device='0', 
        max_age=120, 
        det_thresh=0.3, 
        per_class=False
    )
    
    cap = cv2.VideoCapture("CCTVTEST.mp4")
    
    # Wadah Analitik
    id_unik = set()
    waktu_masuk_id = {}
    waktu_keluar_id = {}

    print("Mulai analitik Deep OC-SORT... (Tekan 'q' untuk berhenti)")

    try:
        while cap.isOpened():
            waktu_mulai = time.time()
            success, frame = cap.read()
            if not success:
                break

            # Deteksi YOLO
            results = model.predict(frame, conf=0.3, classes=[0], verbose=False)
            dets = results[0].boxes.data.cpu().numpy()
            if len(dets) == 0:
                dets = np.empty((0, 6))

            # Update Tracker BoxMOT
            tracks = tracker.update(dets, frame)

            # Proses Analitik per Individu
            for track in tracks:
                x1, y1, x2, y2, track_id = int(track[0]), int(track[1]), int(track[2]), int(track[3]), int(track[4])
                
                id_unik.add(track_id)
                
                if track_id not in waktu_masuk_id:
                    waktu_masuk_id[track_id] = time.time()
                
                # Kalkulasi Dwell Time
                durasi_detik = time.time() - waktu_masuk_id[track_id]
                waktu_keluar_id[track_id] = durasi_detik
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                label = f"ID: {track_id} | {durasi_detik:.1f}s"
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            # Hitung FPS
            waktu_proses = time.time() - waktu_mulai
            fps = 1.0 / waktu_proses if waktu_proses > 0 else 0

            cv2.putText(frame, f"FPS: {fps:.1f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(frame, f"Total Pengunjung: {len(id_unik)}", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            cv2.imshow("Analitik - Deep OC-SORT", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
                
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
        
        # Cetak rekap Dwell Time ke terminal
        print("\n=== LAPORAN DEEP OC-SORT ===")
        for tid, durasi in waktu_keluar_id.items():
            print(f"ID {tid}: {durasi:.1f} detik")
        print(f"Total Counting: {len(id_unik)}")

if __name__ == "__main__":
    main()