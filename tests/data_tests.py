#!/usr/bin/env python
"""
Test code for data retrieval
"""


import unittest

import scipy.constants as cnst
from ase.data import vdw_radii as vdw_radii_ase

from soprano.data import nmr_gamma, nmr_quadrupole, nmr_spin, vdw_radius


class TestData(unittest.TestCase):
    def test_vdw(self):
        self.assertEqual(vdw_radius("C", "csd"), 1.77)
        self.assertEqual(vdw_radius("C", "jmol"), 1.95)
        self.assertEqual(vdw_radius("C", "ase"), vdw_radii_ase[6])

    def test_gamma(self):
        self.assertEqual(nmr_gamma("H"), 267522128.0)
        self.assertEqual(nmr_gamma("H", 2), 41066279.1)
        # recommended magnetic moments (in nuclear magnetons) and spins, IAEA INDC(NDS)-0915
        for el, iso, mu, spin in (("Li", 8, 1.65350, 2), ("Mo", 95, -0.9097, 2.5), ("Hf", 179, -0.6389, 4.5)):
            gamma = mu / spin * cnst.physical_constants["nuclear magneton"][0] / cnst.hbar
            self.assertAlmostEqual(nmr_gamma(el, iso) / gamma, 1.0, places=2)

    def test_spin(self):
        self.assertEqual(nmr_spin("H"), 0.5)
        self.assertEqual(nmr_spin("H", 2), 1)

    def test_quadrupole(self):
        self.assertEqual(nmr_quadrupole("H"), 0)
        self.assertEqual(nmr_quadrupole("H", 2), 2.86)


if __name__ == "__main__":
    unittest.main()
