#!/usr/bin/env python3
"""tools/monofonic/make_cosmo_ics.py: deck reading and the joined HDF5 layout.

Uses small synthetic files in monofonIC's layout; monofonIC itself is not run.
Exit 77 (ctest SKIP) when numpy/h5py are unavailable.
"""
from pathlib import Path
import sys
import tempfile
import unittest

try:
    import numpy as np
    import h5py
except ImportError as error:
    print('SKIP: monofonIC converter tests require numpy and h5py: ' + str(error))
    sys.exit(77)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools' / 'monofonic'))
import make_cosmo_ics as tool  # noqa: E402

DECKS = (
    'cosmo_cube', 'cosmo_cube/cube_effective_multiphase_tng_like_v01', 'cosmo_cube/cube_mhd_ref_v01',
    'chui_part2/cosmo_cube_part2', 'chui_part3/cosmo_cube_part3', 'chui_final/cosmo_cube_final',
    'chui_final/cosmo_cube_wss09_experimental_final')


class MonofonicIcTest(unittest.TestCase):
    def test_gas_decks_state_the_start_epoch(self):
        for name in DECKS:
            deck = tool.read_deck(ROOT / 'configs' / (name + '.param.txt'))
            self.assertEqual(deck['a_begin'], 0.04, name)
            config = tool.monofonic_config(deck, 16, 1, gas_fields=True)
            self.assertIn('ZeroRadiation = true', config)
            self.assertIn('BoxLength = %r' % (deck['box_mpc'] * deck['hubble_param']), config)

    def test_joined_file_lattice_units_and_masses(self):
        deck = tool.read_deck(ROOT / 'configs' / 'cosmo_cube.param.txt')
        n = 4
        i, j, k = np.meshgrid(*[np.arange(n)] * 3, indexing='ij')
        with tempfile.TemporaryDirectory() as directory:
            dm_path, gas_path, out_path = (Path(directory) / name for name in ('dm.h5', 'gas.h5', 'ic.h5'))
            with h5py.File(gas_path, 'w') as gas:
                gas['BA_delta'] = 0.01 * (i - 1.5)
                gas['BA_vx'], gas['BA_vy'], gas['BA_vz'] = i * 1.0, j * 1.0, k * 1.0
            box_mpc_h = deck['box_mpc'] * deck['hubble_param']
            with h5py.File(dm_path, 'w') as dm:
                dm['PartType1/Coordinates'] = np.stack([i, j, k], -1).reshape(-1, 3) * box_mpc_h / n
                dm['PartType1/Velocities'] = np.ones((n**3, 3))
            tool.combine(deck, dm_path, gas_path, out_path, 12.0)
            with h5py.File(out_path, 'r') as out:
                box = out['Header'].attrs['BoxSize']
                gas, dm = out['PartType0'], out['PartType1']
                position = gas['Coordinates'][()]
                spacing = box / n
                self.assertAlmostEqual(box, 1000.0 * deck['box_mpc'])
                # x changes fastest, one cell centre on every lattice site.
                np.testing.assert_allclose(position[1] - position[0], [spacing, 0, 0])
                site = np.rint(position / spacing - 0.5).astype(int)
                self.assertEqual(len(np.unique(site, axis=0)), n**3)
                # Each field value lands on its own cell, in GADGET velocity units.
                scale = box_mpc_h / np.sqrt(deck['a_begin'])
                np.testing.assert_allclose(gas['Velocities'][()], site * scale)
                np.testing.assert_allclose(gas['Density'][()] * spacing**3, gas['Masses'][()])
                # Unperturbed particles sit on the cell centres.
                np.testing.assert_allclose(np.sort(dm['Coordinates'][()], axis=0),
                                           np.sort(position, axis=0))
                ratio = gas['Masses'][()].sum() / dm['Masses'][()].sum()
                self.assertAlmostEqual(ratio, deck['omega_baryon'] /
                                       (deck['omega_matter'] - deck['omega_baryon']))
                self.assertAlmostEqual(gas['InternalEnergy'][0], 0.121786, places=5)


if __name__ == '__main__':
    unittest.main()
