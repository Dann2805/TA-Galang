from ultralytics import YOLO

def main():
    model = YOLO("yolo11n-cls.pt")  # Otomatis terunduh saat pertama kali dijalankan
    model.train(
        data="dataset_kafe_cls",
        epochs=30,
        imgsz=224,
        batch=32,
        project="runs_cafe_cls",
        name="exp_aktivitas_kafe"
    )

if __name__ == "__main__":
    main()