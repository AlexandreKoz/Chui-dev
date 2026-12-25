#!/usr/bin/env python3
"""tools/monofonic/make_cosmo_ics.py: deck reading and the joined HDF5 layout.

Uses small synthetic files in monofonIC's layout; monofonIC itself is not run.
Exit 77 (ctest SKIP) when numpy/h5py are unavailable.
"""
from pathlib import Path
import os
import subprocess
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
                # monofonIC writes two particle lattices: PartType1 on the grid points
                # of the gas fields and PartType0 half a cell away from them.
                lattice = np.stack([i, j, k], -1).reshape(-1, 3) * box_mpc_h / n
                dm['PartType1/Coordinates'] = lattice
                dm['PartType1/Velocities'] = np.ones((n**3, 3))
                dm['PartType0/Coordinates'] = lattice + 0.5 * box_mpc_h / n
                dm['PartType0/Velocities'] = np.full((n**3, 3), 2.0)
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
                # An unperturbed particle must not sit on a gas cell centre, or gravity
                # sees a pair at zero separation. It sits on a cell corner.
                corner = dm['Coordinates'][()] / spacing
                np.testing.assert_allclose(corner, np.rint(corner), atol=1e-9)
                np.testing.assert_allclose(dm['Velocities'][()], 2.0)
                ratio = gas['Masses'][()].sum() / dm['Masses'][()].sum()
                self.assertAlmostEqual(ratio, deck['omega_baryon'] /
                                       (deck['omega_matter'] - deck['omega_baryon']))
                self.assertAlmostEqual(gas['InternalEnergy'][0], 0.121786, places=5)

    @unittest.skipUnless(os.environ.get('CHUI_MONOFONIC'),
                         'set CHUI_MONOFONIC and CHUI_MONOFONIC_SOURCE to run monofonIC itself')
    def test_gas_and_dark_matter_fields_have_no_relative_shift(self):
        n = 32
        with tempfile.TemporaryDirectory() as directory:
            subprocess.run([sys.executable, str(ROOT / 'tools' / 'monofonic' / 'make_cosmo_ics.py'),
                            '--monofonic', os.environ['CHUI_MONOFONIC'],
                            '--monofonic-source', os.environ['CHUI_MONOFONIC_SOURCE'],
                            '--deck', str(ROOT / 'configs' / 'cosmo_cube.param.txt'),
                            '--work-dir', directory, '--grid', str(n)], check=True, capture_output=True)
            with h5py.File(Path(directory) / 'cosmo_cube_ics.hdf5', 'r') as out:
                spacing = out['Header'].attrs['BoxSize'] / n
                gas_v = out['PartType0/Velocities'][()].reshape(n, n, n, 3)  # indexed [z, y, x]
                position = out['PartType1/Coordinates'][()]
                dm_v = out['PartType1/Velocities'][()]
                ids = out['PartType1/ParticleIDs'][()]
            self.assertEqual(len(ids), n**3)
        # Particles are stored by monofonIC with x changing slowest; put them on their sites.
        dm = dm_v.reshape(n, n, n, 3)  # indexed [x, y, z]
        displacement = position.reshape(n, n, n, 3) - (np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing='ij'), -1) + 1) * spacing
        box = n * spacing
        displacement -= box * np.rint(displacement / box)
        self.assertLess(np.abs(displacement).max(), 3 * spacing)
        k = np.fft.fftfreq(n) * n
        kx, ky, kz = np.meshgrid(k, k, k, indexing='ij')
        radius = np.sqrt(kx**2 + ky**2 + kz**2)
        band = (radius > 4) & (radius < 12)

        def correlation(shift):
            """Gas velocity read `shift` cells beyond each cell, against the particles."""
            total, gas_power, dm_power = 0.0, 0.0, 0.0
            for c in range(3):
                gas = np.fft.fftn(gas_v[..., c].transpose(2, 1, 0)) * np.exp(2j * np.pi * (kx + ky + kz) * shift / n)
                particle = np.fft.fftn(dm[..., c])
                total += (particle[band] * np.conj(gas[band])).sum().real
                gas_power += (np.abs(gas[band])**2).sum()
                dm_power += (np.abs(particle[band])**2).sum()
            return total / np.sqrt(gas_power * dm_power)

        # Particle site i is at (i + 1) * spacing and gas cell i at (i + 1/2) * spacing.
        values = {shift: correlation(shift) for shift in (0.25, 0.5, 0.75)}
        self.assertGreater(values[0.5], 0.95, values)
        self.assertGreater(values[0.5], values[0.25], values)
        self.assertGreater(values[0.5], values[0.75], values)


if __name__ == '__main__':
    unittest.main()
