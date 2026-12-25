import unittest
from scripts.v7.smoke import run


class ExchangeSmoke(unittest.TestCase):
    def test_swapped_supervision_and_teacher_calls(self):
        run()
