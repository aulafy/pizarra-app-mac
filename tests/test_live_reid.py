import unittest
from analytics.live_reid import select


def candidate(src=1, dst=2, sim=.95, cost=.1, same=False):
    return dict(src=src, dst=dst, similarity=sim, cost=cost, same_raw=same)


class VisualLinks(unittest.TestCase):
    def test_return_requires_strong_visual_support(self):
        self.assertEqual(select([candidate(sim=.84)]), [])
        self.assertEqual(len(select([candidate()])), 1)

    def test_raw_continuity_still_needs_appearance(self):
        self.assertEqual(select([candidate(sim=.35, same=True)]), [])
        self.assertEqual(len(select([candidate(sim=.84, same=True)])), 1)

    def test_ambiguous_either_direction(self):
        for other in (candidate(src=3), candidate(dst=3)):
            self.assertEqual(select([candidate(), other]), [])

    def test_appearance_alone_insufficient(self):
        self.assertEqual(select([candidate(cost=.42)]), [])
