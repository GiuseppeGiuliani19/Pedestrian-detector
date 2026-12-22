"""Estrae le caratteristiche HOG e addestra il classificatore SVM."""
import os
import random

import cv2
import numpy as np
from joblib import dump
from sklearn.metrics import classification_report
from sklearn.model_selection import GridSearchCV
from sklearn.svm import LinearSVC

from comune import FINESTRA, percorso, read_annotations, read_values_from_txt

RITAGLI_PER_IMMAGINE = 140


def datiPositivi(annotation_folder, images_folder, desired_size, values):
    values = set(values)
    hog = cv2.HOGDescriptor()
    features = []
    for image_name in sorted(os.listdir(images_folder)):
        annotation_path = os.path.join(annotation_folder, f'{image_name}.txt')
        if os.path.splitext(image_name)[0] not in values or not os.path.isfile(annotation_path):
            continue
        image = cv2.imread(os.path.join(images_folder, image_name))
        if image is None:
            print(f'Immagine non leggibile: {image_name}')
            continue
        for x1, y1, x2, y2 in read_annotations(annotation_path):
            region = image[max(y1, 0):y2, max(x1, 0):x2]
            if region.size and 1.0 < (y2 - y1) / (x2 - x1) < 3.5:
                features.append(hog.compute(cv2.resize(region, desired_size)).ravel())
    return features


def datiNegativi(negative_images_folder, seed=0):
    rng = random.Random(seed)  # stessi ritagli a ogni esecuzione
    hog = cv2.HOGDescriptor()
    win_w, win_h = FINESTRA
    features = []
    for file in sorted(os.listdir(negative_images_folder)):
        if not file.lower().endswith(('.jpg', '.png')):
            continue
        image = cv2.imread(os.path.join(negative_images_folder, file))
        if image is None or image.shape[0] < win_h or image.shape[1] < win_w:
            print(f'Immagine troppo piccola o non leggibile: {file}')
            continue
        height, width = image.shape[:2]
        for _ in range(RITAGLI_PER_IMMAGINE):
            x = rng.randint(0, width - win_w)
            y = rng.randint(0, height - win_h)
            features.append(hog.compute(image[y:y + win_h, x:x + win_w]).ravel())
    return features


def prepara_dati(split, negative_folder):
    values = read_values_from_txt(percorso('split_positive', f'{split}_assignment.txt'))
    positive = datiPositivi(percorso('Annotations'), percorso('Images'), FINESTRA, values)
    negative = datiNegativi(percorso('negative', negative_folder))
    if not positive or not negative:
        raise SystemExit(f'Nessun dato per "{split}": controlla le cartelle Images, Annotations e negative.')
    print(f'{split}: {len(positive)} positivi, {len(negative)} negativi')
    return np.vstack((positive, negative)), np.hstack((np.ones(len(positive)), np.zeros(len(negative))))


def train_svm(X_train, y_train):
    # I negativi sono molti più dei positivi: F1 è più onesta dell'accuratezza
    clf = GridSearchCV(LinearSVC(), {'C': [0.1, 1, 10, 100]}, cv=3, scoring='f1')
    return clf.fit(X_train, y_train)


def main():
    X_train, y_train = prepara_dati('train', 'train_neg')
    X_test, y_test = prepara_dati('test', 'test_neg')
    classifier = train_svm(X_train, y_train)
    dump(classifier, percorso('svm_model.joblib'))
    print('Modello salvato. Parametri migliori:', classifier.best_params_)
    print(classification_report(y_test, classifier.predict(X_test), target_names=['sfondo', 'pedone']))


if __name__ == '__main__':
    main()
