"""Funzioni condivise da addestramento, test e validazione.

Tutte le finestre sono nel formato (x1, y1, x2, y2, punteggio) in pixel dell'immagine originale.
"""
import os

import cv2
import joblib
import numpy as np

CARTELLA = os.path.dirname(os.path.abspath(__file__))
FINESTRA = (64, 128)  # larghezza, altezza usate in addestramento
PEDONE = 1            # classe "pedone" nelle annotazioni


def percorso(*parti):
    return os.path.join(CARTELLA, *parti)


def read_values_from_txt(txt_file):
    with open(txt_file, 'r') as file:
        return [line.strip() for line in file if line.strip()]


def read_annotations(annotation_path, classe=PEDONE):
    """Legge i riquadri "classe x1 y1 x2 y2"; classe=None li restituisce tutti."""
    boxes = []
    with open(annotation_path, 'r', encoding='utf-8', errors='ignore') as file:
        for line in file.read().replace('\0', '').splitlines():
            parts = line.split()
            if len(parts) < 5:  # la prima riga contiene solo il numero di riquadri
                continue
            try:
                label, x1, y1, x2, y2 = map(int, parts[:5])
            except ValueError:
                print(f'Riga ignorata: {line}')
                continue
            if x1 < x2 and y1 < y2 and classe in (None, label):
                boxes.append((x1, y1, x2, y2))
    return boxes


def carica_modello(path):
    """Il file contiene un GridSearchCV: serve solo il classificatore migliore."""
    model = joblib.load(path)
    return getattr(model, 'best_estimator_', model)


def iou(box1, box2):
    width = min(box1[2], box2[2]) - max(box1[0], box2[0])
    height = min(box1[3], box2[3]) - max(box1[1], box2[1])
    if width <= 0 or height <= 0:
        return 0.0
    intersection = width * height
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    return intersection / (area1 + area2 - intersection)


def non_max_suppression(detections, threshold):
    """Tiene la finestra col punteggio più alto fra quelle che si sovrappongono."""
    remaining = sorted(detections, key=lambda d: d[4], reverse=True)
    picked = []
    while remaining:
        current = remaining.pop(0)
        picked.append(current)
        remaining = [d for d in remaining if iou(current, d) < threshold]
    return picked


def detect_pedestrians_svm(model, image, scales=(2, 1, 0.75, 0.5, 0.35), step=4, min_score=0.9, overlap=0.1):
    hog = cv2.HOGDescriptor()
    win_w, win_h = FINESTRA
    detections = []
    for scale in scales:
        scaled = cv2.resize(image, None, fx=scale, fy=scale)
        for y in range(0, scaled.shape[0] - win_h + 1, step):
            # Una riga di finestre per volta: stesso risultato, molte meno chiamate al modello
            xs = range(0, scaled.shape[1] - win_w + 1, step)
            if not xs:
                break
            features = np.array([hog.compute(scaled[y:y + win_h, x:x + win_w]).ravel() for x in xs])
            for x, score in zip(xs, model.decision_function(features)):
                if score >= min_score:
                    # Riporta la finestra alle dimensioni originali: si divide per la scala
                    detections.append((x / scale, y / scale, (x + win_w) / scale, (y + win_h) / scale, float(score)))
    return non_max_suppression(detections, overlap)


def detect_pedestrians_opencv(image, overlap=0.3):
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    rects, weights = hog.detectMultiScale(image, winStride=(4, 4), padding=(8, 8), scale=1.05)
    detections = [(x, y, x + w, y + h, float(score)) for (x, y, w, h), score in zip(rects, np.ravel(weights))]
    return non_max_suppression(detections, overlap)


def conta_corrispondenze(ground_truth, predicted, soglia=0.5):
    """Restituisce (TP, FP, FN); ogni pedone annotato si può abbinare una volta sola."""
    free = list(ground_truth)
    true_positive = 0
    for box in sorted(predicted, key=lambda d: d[4], reverse=True):
        best = max(free, key=lambda gt: iou(box, gt), default=None)
        if best is not None and iou(box, best) > soglia:
            free.remove(best)
            true_positive += 1
    return true_positive, len(predicted) - true_positive, len(free)


def metriche(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1
