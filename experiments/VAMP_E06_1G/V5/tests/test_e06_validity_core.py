"""Analytical regression tests; no benchmark scenario, file or LLM access."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from e06_validity_core import (
    HazardProfile, ValidityFilter, transition, terminal_action, risk,
    immediate_lookup_value,
)


def profile(local, shared=0):
    return {"default": HazardProfile(tuple(local), shared)}


def single(local, shared=0):
    return ValidityFilter([[profile(local, shared)]], [1.0])


class ValidityTests(unittest.TestCase):
    def test_transition_normalised(self):
        for shared in (0, 0.2, 1):
            m = transition((0.1, 0.2, 0.3), shared)
            np.testing.assert_allclose(m.sum(axis=1), 1)
            self.assertTrue(np.all(m >= 0))

    def test_no_spontaneous_recovery(self):
        m = transition((0.1, 0.2, 0.3), 0.2)
        for s in range(8):
            for d in range(8):
                if s & d != s:
                    self.assertEqual(m[s, d], 0)

    def test_heterogeneous_local_rates(self):
        f = single((0.1, 0.3, 0.0), 0.2)
        f.predict()
        np.testing.assert_allclose(list(f.marginals().values()), [.28,.44,.2])

    def test_independent_survival(self):
        f = single((0.1,0.2))
        for _ in range(4):
            f.predict()
        np.testing.assert_allclose(list(f.marginals().values()), [1-.9**4,1-.8**4])

    def test_events_explicit(self):
        f = ValidityFilter([[{
            "default": HazardProfile((0.1,0.1),0),
            "signal": HazardProfile((0.1,0.1),.5)
        }]], [1])
        f.predict(["signal"])
        np.testing.assert_allclose(list(f.marginals().values()), [.55,.55])

    def test_unknown_event_not_silently_accepted(self):
        f = single((.1,.2))
        with self.assertRaises(ValueError):
            f.predict(["hidden_shock"])
        self.assertEqual(list(f.marginals().values()), [0,0])

    def test_exact_correlated_observation(self):
        f = single((0,0),.3)
        f.predict()
        self.assertAlmostEqual(f.observe(0,0,1),.3)
        self.assertAlmostEqual(f.marginals()[0,1],1)

    def test_exact_observation_independent(self):
        f = single((.1,.3))
        f.predict()
        f.observe(0,0,1)
        self.assertAlmostEqual(f.marginals()[0,1],.3)

    def test_heterogeneous_confirmation_history(self):
        f = single((0,0),.2)
        f.predict()
        f.authoritative_lookup(0,0,1)
        self.assertEqual(f.marginals(), {(0,0):0,(0,1):1})
        f.predict()
        self.assertAlmostEqual(f.marginals()[0,0],.2)
        self.assertAlmostEqual(f.marginals()[0,1],1)

    def test_observation_not_refresh(self):
        f = single((.2,))
        f.predict()
        f.observe(0,0,1)
        self.assertEqual(f.marginals()[0,0],1)

    def test_noisy_observation(self):
        f = single((.2,))
        f.predict()
        e = f.observe(0,0,1,sensitivity=.8,specificity=.9)
        self.assertAlmostEqual(e,.24)
        self.assertAlmostEqual(f.marginals()[0,0],.16/.24)

    def test_model_uncertainty(self):
        f = ValidityFilter([[profile((.1,))],[profile((.4,))]], [.5,.5])
        f.predict()
        self.assertAlmostEqual(f.model_variance()[0,0],.0225)
        f.observe(0,0,1)
        np.testing.assert_allclose(f.weights,[.2,.8])

    def test_cross_group_information_via_model(self):
        f = ValidityFilter([
            [profile((.1,)),profile((.1,))],
            [profile((.4,)),profile((.4,))]
        ], [.5,.5])
        f.predict()
        f.observe(0,0,1)
        self.assertAlmostEqual(f.marginals()[1,0],.34)

    def test_zero_hypothesis_likelihood(self):
        f = ValidityFilter([[profile((0,))],[profile((.4,))]], [.5,.5])
        f.predict()
        f.authoritative_lookup(0,0,1)
        np.testing.assert_allclose(f.weights,[0,1])
        self.assertAlmostEqual(f.marginals()[0,0],0)

    def test_impossible_observation_state_unchanged(self):
        f = single((0,))
        f.predict()
        with self.assertRaises(ValueError):
            f.observe(0,0,1)
        self.assertEqual(f.marginals()[0,0],0)

    def test_clone_isolation(self):
        f = single((.2,))
        f.predict()
        branch = f.clone()
        branch.authoritative_lookup(0,0,1)
        self.assertAlmostEqual(f.marginals()[0,0],.2)
        self.assertEqual(branch.marginals()[0,0],0)

    def test_total_probability(self):
        f = single((.1,.3),.2)
        f.predict()
        before = f.marginals()[0,1]
        expected = 0
        for y in (0,1):
            branch = f.clone()
            mass = branch.observe(0,0,y)
            expected += mass*branch.marginals()[0,1]
        self.assertAlmostEqual(expected,before)

    def test_terminal_threshold(self):
        self.assertEqual(terminal_action(.15,20,3),"REUSE")
        self.assertEqual(terminal_action(.151,20,3),"ABSTAIN")
        with self.assertRaises(ValueError):
            terminal_action(-.1,20,3)

    def test_single_lookup_value(self):
        f = single((.2,))
        f.predict()
        task = {(0,0):(20,3)}
        self.assertEqual(risk(f,task),3)
        self.assertAlmostEqual(immediate_lookup_value(f,(0,0),task),2)
        self.assertAlmostEqual(f.marginals()[0,0],.2)

    def test_joint_lookup_information_value(self):
        f = single((0,0),.2)
        f.predict()
        task = {(0,0):(20,3),(0,1):(20,3)}
        # After a lookup the other item is known, but not refreshed.
        # It incurs abstention cost 3 only when the common shock occurred.
        self.assertAlmostEqual(immediate_lookup_value(f,(0,0),task),4.4)

    def test_zero_hazard_zero_information(self):
        f = single((0,))
        f.predict()
        self.assertAlmostEqual(immediate_lookup_value(f,(0,0),{(0,0):(20,3)}),-1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
