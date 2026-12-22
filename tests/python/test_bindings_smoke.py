from __future__ import annotations

import unittest

import cosmosim


class BindingsSmokeTest(unittest.TestCase):
    def test_import_and_state_views(self) -> None:
        frozen = cosmosim.load_frozen_config_from_string("schema_version = 1\n\n[mode]\nmode = zoom_in\n")
        config = frozen.config
        self.assertEqual(config.schema_version, 1)

        state = cosmosim.make_uniform_dark_matter_state(8, 2.5, 10.0)
        self.assertEqual(state.particle_count, 8)

        ids = state.particle_id()
        self.assertEqual(ids.shape, (8,))
        self.assertFalse(ids.flags.writeable)
        self.assertEqual(int(ids[0]), 1)

        mass = state.mass_code()
        self.assertAlmostEqual(float(mass.sum()), 20.0)

        health = cosmosim.DiagnosticsEngine(config).compute_run_health(state)
        self.assertEqual(health.particle_count, 8)
        self.assertTrue(health.unique_particle_ids_ok)
        self.assertEqual(health.non_finite_particles, 0)


if __name__ == "__main__":
    unittest.main()
