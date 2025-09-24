import cv2
import glob
import os
from ultralytics import YOLO

# YOLO-Modell laden
# model = YOLO("yolov8n.pt")   # Allgemeines Modell: Erkennt vielzuviel!
model = YOLO("face_yolov8n.pt") # Spezielles Modell: Erkennt nur Gesichter

# Eingabeordner
input_folder = "testpics"

# Webcam-Frame aufnehmen
cap = cv2.VideoCapture(0)

# Alle Bilder im Ordner durchgehen
for file in glob.glob(os.path.join(input_folder, "*.*")):
    img = cv2.imread(file)
    #ret, img = cap.read()
    #cap.release()

    # YOLO-Inferenz
    results = model.predict(img, conf=0.5)

    # Bounding Boxes einzeichnen
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # Bild anzeigen (Popup)
    cv2.imshow("Gesichterkennung", img)
    print(f"Zeige: {os.path.basename(file)}")

    # Warte auf Tastendruck – mit ESC (27) beenden
    key = cv2.waitKey(0)
    if key == 27:  # ESC drücken zum Abbrechen
        break

cv2.destroyAllWindows()
