from ultralytics import YOLO

model = YOLO('D:\\bone-fracture-ml\\runs\\detect\\train2\\weights\\best.pt')

image_path = r'C:\Users\UTKARSH CHAUBEY\OneDrive\Desktop\Final project\fracture (1).png'

results = model.predict(
    source=image_path,
    save=True,
    conf=0.25,
    show=True
)

for r in results:
    boxes = r.boxes
    if len(boxes) == 0:
        print("\n YES - NO FRACTURE DETECTED - Bone appears normal")
    else:
        print(f"\n NO - FRACTURE DETECTED - Found {len(boxes)} fracture(s)")
        for box in boxes:
            conf = float(box.conf[0])
            xyxy = box.xyxy[0].tolist()
            print(f"   Confidence : {conf:.1%}")
            print(f"   Location   : x1={xyxy[0]:.0f}, y1={xyxy[1]:.0f}, x2={xyxy[2]:.0f}, y2={xyxy[3]:.0f}")

print("\nAnnotated image saved to: runs/detect/predict/")

