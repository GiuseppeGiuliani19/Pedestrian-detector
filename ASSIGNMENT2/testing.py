"""Mostra i pedoni trovati in un'immagine.

Verde: SVM addestrato - Rosso: rilevatore di OpenCV - Blu: annotazioni.
"""
import argparse
import os
import random

import cv2

from comune import (carica_modello, detect_pedestrians_opencv, detect_pedestrians_svm, percorso,
                    read_annotations)


def select_random_image(image_directory):
    images = [f for f in os.listdir(image_directory) if f.lower().endswith(('.jpg', '.png'))]
    if not images:
        raise SystemExit(f'Nessuna immagine in {image_directory}')
    return os.path.join(image_directory, random.choice(images))


def draw_detections_combined(image, svm_boxes, opencv_boxes, annotated_boxes):
    result = image.copy()
    for boxes, color in ((annotated_boxes, (255, 0, 0)), (opencv_boxes, (0, 0, 255)), (svm_boxes, (0, 255, 0))):
        for x1, y1, x2, y2 in (box[:4] for box in boxes):
            cv2.rectangle(result, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('immagine', nargs='?', help='immagine da analizzare (predefinita: una a caso da Images)')
    parser.add_argument('--modello', default=percorso('svm_model.joblib'))
    parser.add_argument('--salva', help='salva il risultato in questo file invece di aprire una finestra')
    args = parser.parse_args()

    image_path = args.immagine or select_random_image(percorso('Images'))
    image = cv2.imread(image_path)
    if image is None:
        raise SystemExit(f'Immagine non leggibile: {image_path}')
    annotation_path = percorso('Annotations', f'{os.path.basename(image_path)}.txt')
    annotated = read_annotations(annotation_path) if os.path.isfile(annotation_path) else []
    svm = detect_pedestrians_svm(carica_modello(args.modello), image)
    opencv = detect_pedestrians_opencv(image)
    print(f'SVM: {len(svm)}  OpenCV: {len(opencv)}  annotati: {len(annotated)}')

    result = draw_detections_combined(image, svm, opencv, annotated)
    if args.salva:
        cv2.imwrite(args.salva, result)
    else:
        cv2.imshow('Combined Detections', result)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
