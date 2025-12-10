import cv2
import numpy as np
import time
import serial
ser = serial.Serial("COM7", 9600, timeout=1)


prototxt = "MobileNetSSD_deploy.prototxt"
model = "MobileNetSSD_deploy.caffemodel"

CLASSES = ["background", "aeroplane", "bicycle", "bird", "boat",
           "bottle", "bus", "car", "cat", "chair", "cow", "diningtable",
           "dog", "horse", "motorbike", "person", "pottedplant",
           "sheep", "sofa", "train", "tvmonitor"]

net = cv2.dnn.readNetFromCaffe(prototxt, model)

cap = cv2.VideoCapture(0)

vehicle_count = 0
tarif = 5
line_position = 200  # ligne virtuelle horizontale pour compter
cooldown = 2  # secondes
last_count_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    (h, w) = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)),
                                 0.007843, (300, 300), 127.5)
    net.setInput(blob)
    detections = net.forward()

    current_time = time.time()
    vehicle_detected = False

    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > 0.5:
            idx = int(detections[0, 0, i, 1])
            if CLASSES[idx] == "car":
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (startX, startY, endX, endY) = box.astype("int")
                centerY = (startY + endY) // 2

                # Si la voiture traverse la ligne virtuelle et cooldown dépassé
                if centerY > line_position - 5 and centerY < line_position + 5:
                    if current_time - last_count_time > cooldown:
                        vehicle_count += 1
                        total_amount = vehicle_count * tarif
                        print(f"[VEHICULE] Voiture détectée, Tarif={tarif} EUR")
                        print(f"[TOTAL] Nombre: {vehicle_count}, Montant total: {total_amount:.2f} EUR")
                        last_count_time = current_time

                cv2.rectangle(frame, (startX, startY), (endX, endY),
                              (0, 255, 0), 2)
                cv2.putText(frame, "Voiture", (startX, startY-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0),2)

    # ligne virtuelle
    cv2.line(frame, (0, line_position), (w, line_position), (0,0,255), 2)

    cv2.imshow("Caméra", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
ser.close()