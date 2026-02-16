import cv2
import numpy as np
from ultralytics import YOLO

# =============================
# CONFIG
# =============================
MODEL = YOLO("yolov8n.pt")
VIDEO_SOURCE = 0

RADIUS = 55
TIME_WEIGHT = 1.8
SAVE_KEY = ord('s')


# =============================
# INIT
# =============================
cap = cv2.VideoCapture(VIDEO_SOURCE)

ret, frame = cap.read()
if not ret:
    raise RuntimeError("Erro camera")

h, w = frame.shape[:2]
heatmap = np.zeros((h, w), dtype=np.float32)


# =============================
# LOOP
# =============================
while True:

    ret, frame = cap.read()
    if not ret:
        break

    results = MODEL.predict(frame, classes=[0], conf=0.4, verbose=False)
    boxes = results[0].boxes

    people_count = 0

    if boxes is not None:

        people_count = len(boxes.xyxy)

        for box in boxes.xyxy:

            x1, y1, x2, y2 = map(int, box)
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            # ===== Acúmulo seguro (evita erro na borda)
            y1b = max(0, cy - RADIUS)
            y2b = min(h, cy + RADIUS)
            x1b = max(0, cx - RADIUS)
            x2b = min(w, cx + RADIUS)

            heatmap[y1b:y2b, x1b:x2b] += TIME_WEIGHT

            cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)

    # =============================
    # HEATMAP VISUAL
    # =============================
    blurred = cv2.GaussianBlur(heatmap, (51,51), 0)

    norm = cv2.normalize(blurred, None, 0, 255, cv2.NORM_MINMAX)
    heat_uint8 = norm.astype(np.uint8)

    heat_color = cv2.applyColorMap(heat_uint8, cv2.COLORMAP_TURBO)

    overlay = cv2.addWeighted(frame, 0.65, heat_color, 0.5, 0)

    cv2.putText(
        overlay,
        f"People: {people_count}",
        (15,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (255,255,255),
        3
    )

    cv2.imshow("Retail Heatmap Analytics", overlay)

    key = cv2.waitKey(1)

    # =============================
    # SALVAR FOTO DO AMBIENTE + HEATMAP
    # =============================
    if key == SAVE_KEY:

        base = frame.copy()
        heat_color = cv2.applyColorMap(heat_uint8, cv2.COLORMAP_TURBO)
        final_map = cv2.addWeighted(base, 0.65, heat_color, 0.5, 0)

        cv2.imwrite("HEATMAP_REPORT.png", final_map)

        print("Mapa salvo -> HEATMAP_REPORT.png")

    if key == 27:
        break


cap.release()
cv2.destroyAllWindows()
