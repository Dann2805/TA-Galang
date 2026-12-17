from ultralytics import YOLO

def main():
    # 1. Deklarasikan modelnya terlebih dahulu di sini
    model = YOLO("yolo11n.pt") 

    # 2. Memulai proses training (Perhatikan huruf 'r' di depan tanda kutip data)
    results = model.train(
        data=r"C:\Users\Galang\Documents\Tugas Akhir Galang\retail.v5i.yolov11\data.yaml",
        epochs=50,
        imgsz=640,
        batch=8,
        worker=2,
        device="0",
        project="Eksperimen_Training",
        name="YOLO11_Custom_Retail"
    )
    print("Training Selesai! Model terbaik disimpan di: Eksperimen_Training/YOLO11_Custom_Retail/weights/best.pt")

if __name__ == '__main__':
    main()