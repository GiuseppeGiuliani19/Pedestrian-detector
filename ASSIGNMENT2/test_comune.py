import os
import tempfile
import unittest

import numpy as np

import comune


class ModelloFinto:
    """Riconosce solo la finestra che contiene il quadrato bianco al centro."""
    def __init__(self, reference):
        self.reference = reference

    def decision_function(self, features):
        return 1 - np.abs(features - self.reference).max(axis=1) * 10


class ComuneTest(unittest.TestCase):
    def test_iou(self):
        self.assertEqual(comune.iou((0, 0, 10, 10), (0, 0, 10, 10)), 1)
        self.assertEqual(comune.iou((0, 0, 10, 10), (20, 20, 30, 30)), 0)
        self.assertAlmostEqual(comune.iou((0, 0, 10, 10), (5, 0, 15, 10)), 1 / 3)

    def test_non_max_suppression(self):
        kept = comune.non_max_suppression([(0, 0, 10, 10, 1), (1, 0, 11, 10, 3), (50, 50, 60, 60, 2)], 0.5)
        self.assertEqual([box[4] for box in kept], [3, 2])

    def test_metriche(self):
        truth = [(0, 0, 10, 10), (100, 100, 110, 110)]
        found = [(0, 0, 10, 10, 2), (0, 0, 10, 9, 1), (50, 50, 60, 60, 1)]
        self.assertEqual(comune.conta_corrispondenze(truth, found), (1, 2, 1))
        self.assertAlmostEqual(comune.metriche(1, 2, 1)[1], 0.5)
        self.assertEqual(comune.metriche(0, 0, 0), (0, 0, 0))

    def test_annotazioni(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'a.txt')
            with open(path, 'w') as file:
                file.write('3\n1 5 6 20 40\n2 0 0 9 9\n1 9 9 3 3\n')
            self.assertEqual(comune.read_annotations(path), [(5, 6, 20, 40)])
            self.assertEqual(len(comune.read_annotations(path, classe=None)), 2)

    def test_posizione_e_dimensione_alle_diverse_scale(self):
        import cv2
        window = np.zeros((128, 64, 3), np.uint8)
        cv2.rectangle(window, (20, 20), (44, 108), (255, 255, 255), -1)
        model = ModelloFinto(cv2.HOGDescriptor().compute(window).ravel())
        # Un pedone largo il doppio si trova a scala 0.5 e il riquadro deve essere 128x256
        image = np.zeros((400, 300, 3), np.uint8)
        image[80:336, 40:168] = cv2.resize(window, (128, 256), interpolation=cv2.INTER_NEAREST)
        found = comune.detect_pedestrians_svm(model, image, scales=[0.5])
        self.assertEqual(found[0][:4], (40, 80, 168, 336))


if __name__ == '__main__':
    unittest.main()
