"""Precisione, recall e F1 sulle immagini di validazione, per uno o più modelli."""
import argparse
import os

import cv2

from comune import (carica_modello, conta_corrispondenze, detect_pedestrians_svm, metriche, percorso,
                    read_annotations, read_values_from_txt)


def valuta(model, image_names, images_folder, annotation_folder):
    total = [0, 0, 0]
    evaluated = 0
    for name in image_names:
        image = cv2.imread(os.path.join(images_folder, f'{name}.jpg'))
        annotation_path = os.path.join(annotation_folder, f'{name}.jpg.txt')
        if image is None or not os.path.isfile(annotation_path):
            print(f'Saltata: {name}')
            continue
        counts = conta_corrispondenze(read_annotations(annotation_path), detect_pedestrians_svm(model, image))
        total = [a + b for a, b in zip(total, counts)]
        evaluated += 1
    return evaluated, metriche(*total)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('modelli', nargs='*', default=[percorso('svm_model.joblib')])
    parser.add_argument('--limite', type=int, default=20, help='numero di immagini (0 = tutte)')
    args = parser.parse_args()

    names = read_values_from_txt(percorso('split_positive', 'val_assignment.txt'))
    if args.limite:
        names = names[:args.limite]
    for path in args.modelli:
        evaluated, (precision, recall, f1) = valuta(
            carica_modello(path), names, percorso('Images'), percorso('Annotations'))
        print(f'{os.path.basename(path)}: {evaluated} immagini  '
              f'precisione {precision:.3f}  recall {recall:.3f}  F1 {f1:.3f}')


if __name__ == '__main__':
    main()
