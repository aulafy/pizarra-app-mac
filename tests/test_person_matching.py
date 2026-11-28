"""Regresiones del emparejamiento uno a uno de la evaluación de personas."""
import unittest

import numpy as np
from eval_person_models import match


class PersonMatching(unittest.TestCase):
    def test_duplicate_detections_do_not_count_twice(self):
        gt = np.array([[0, 0, 10, 10], [20, 0, 30, 10]], float)
        pred = np.array([[0, 0, 10, 10], [0, 0, 10, 10], [40, 0, 50, 10]], float)
        self.assertEqual(match(gt, pred), 1)

    def test_find_maximum_matching_when_one_box_covers_two_people(self):
        gt = np.array([[0, 0, 10, 10], [20, 0, 30, 10]], float)
        pred = np.array([[0, 0, 30, 10], [0, 0, 10, 10]], float)
        self.assertEqual(match(gt, pred), 2)

    def test_empty(self):
        self.assertEqual(match(np.empty((0, 4)), np.ones((1, 4))), 0)


if __name__ == '__main__':
    unittest.main()
