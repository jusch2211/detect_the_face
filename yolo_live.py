import cv2
from ultralytics import YOLO

# YOLO-Modell laden
model = YOLO("face_yolov8n.pt") # Spezielles Modell: Erkennt nur Gesichter

# Webcam öffnen
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    height, width = frame.shape[:2]

    # Zwei vertikale Linien (1/3 und 2/3) - gepunktet
    x1 = width // 3
    x2 = 2 * width // 3
    for y in range(0, height, 15):
        cv2.line(frame, (x1, y), (x1, min(y+7, height)), (255, 255, 0), 1)
        cv2.line(frame, (x2, y), (x2, min(y+7, height)), (255, 255, 0), 1)

    # Zwei horizontale Linien (1/3 und 2/3) - gepunktet
    y1 = height // 3
    y2 = 2 * height // 3
    for x in range(0, width, 15):
        cv2.line(frame, (x, y1), (min(x+7, width), y1), (255, 255, 0), 1)
        cv2.line(frame, (x, y2), (min(x+7, width), y2), (255, 255, 0), 1)

    # YOLO-Inferenz
    results = model.predict(frame, conf=0.5)

    # Bounding Boxes und Mittelpunkt einzeichnen
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            # Rechteck zeichnen
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            # Mittelpunkt berechnen
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            # Punkt im Mittelpunkt zeichnen
            cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)
            # Koordinaten anzeigen
            coord_text = f"({cx}, {cy})"
            cv2.putText(frame, coord_text, (cx + 5, cy - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

    # Bild anzeigen (Popup)
    cv2.imshow("Gesichterkennung (Live)", frame)

    # Warte auf Tastendruck – mit ESC (27) beenden
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()