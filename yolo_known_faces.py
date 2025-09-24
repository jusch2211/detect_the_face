import cv2
import os
import numpy as np
from ultralytics import YOLO
from deepface import DeepFace

# 1. YOLO-Face Modell laden
model = YOLO("face_yolov8n.pt")

# 2. Embeddings-Datenbank aufbauen
known_embeddings = []
known_names = []

for person_name in os.listdir("known_faces"):
    person_dir = os.path.join("known_faces", person_name)
    if not os.path.isdir(person_dir):
        continue

    for filename in os.listdir(person_dir):
        filepath = os.path.join(person_dir, filename)

        try:
            rep = DeepFace.represent(img_path=filepath, model_name="ArcFace", enforce_detection=False)
            if len(rep) > 0:
                embedding = np.array(rep[0]["embedding"])
                known_embeddings.append(embedding)
                known_names.append(person_name)
                print(f"[INFO] {person_name} hinzugefügt: {filename}")
        except Exception as e:
            print(f"[WARN] Konnte {filename} nicht verarbeiten: {e}")

def find_match(face_embedding, threshold=0.6):
    """Vergleicht ein Embedding mit der Datenbank und gibt den Namen zurück"""
    if len(known_embeddings) == 0:
        return "Unbekannt"

    sims = [np.dot(face_embedding, emb) / (np.linalg.norm(face_embedding) * np.linalg.norm(emb))
            for emb in known_embeddings]
    idx = int(np.argmax(sims))
    if sims[idx] > threshold:
        return known_names[idx]
    return "Unbekannt"

# 3. Webcam starten
cap = cv2.VideoCapture(0)  # 0 = Standardkamera

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 4. YOLO Inferenz
    results = model.predict(frame, conf=0.5, verbose=False)

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            face_img = frame[y1:y2, x1:x2]

            # Gesichtsembedding berechnen
            try:
                rep = DeepFace.represent(face_img, model_name="ArcFace", enforce_detection=False)
                if len(rep) > 0:
                    face_embedding = np.array(rep[0]["embedding"])
                    name = find_match(face_embedding)
                else:
                    name = "Unbekannt"
            except:
                name = "Unbekannt"

            # Bounding Box + Name zeichnen
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, name, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # 5. Ergebnis anzeigen
    cv2.imshow("YOLO + DeepFace Live", frame)

    # Beenden mit Taste "q"
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
