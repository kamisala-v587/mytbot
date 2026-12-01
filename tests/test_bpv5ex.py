"""CPU checks for the BPV5EX 32-D layout, split Q-Former, and segment masks."""

from __future__ import annotations

import unittest

import torch

from lerobot.policies.BPV5EX.action32 import WIDTH, pack, spec_for
from lerobot.policies.BPV5EX.qformer import SplitDemoQFormer
from lerobot.policies.BPV5EX.segments import query_segment_mask, user_segment_mask


class Action32Test(unittest.TestCase):
    def test_agibot_fills_joints_gripper_waist_head(self):
        spec = spec_for("agibot", "a2d")
        self.assertEqual(spec.filled, 20)
        self.assertEqual(spec.names()[:2], ("actions.joint.position", "actions.effector.position"))
        values = {field.key: torch.arange(field.dim).float() for field in spec.action}
        packed, mask = pack(values, spec.action)
        self.assertEqual(tuple(packed.shape), (WIDTH,))
        self.assertEqual(int(mask.sum()), 20)
        self.assertTrue(torch.equal(packed[:14], values["actions.joint.position"]))
        self.assertTrue(torch.all(packed[20:] == 0))

    def test_each_pretrain_source_fits(self):
        cases = [
            ("droid", "Franka", 8),
            ("molmoact", "franka", 7),
            ("interndata", "Franka", 8),
            ("interndata", "Genie-1", 16),
            ("interndata", "ARX Lift-2", 14),
            ("interndata", "AgileX Split Aloha", 14),
        ]
        for source, robot, filled in cases:
            spec = spec_for(source, robot)
            self.assertEqual(spec.filled, filled, source)
            values = {field.key: torch.ones(2, field.dim) for field in spec.action}
            packed, mask = pack(values, spec.action)
            self.assertEqual(tuple(packed.shape), (2, WIDTH))
            self.assertTrue(torch.equal(mask[:, :filled], torch.ones(2, filled, dtype=torch.bool)))
            self.assertTrue(torch.equal(mask[:, filled:], torch.zeros(2, WIDTH - filled, dtype=torch.bool)))

    def test_state_field_count_matches_action(self):
        spec = spec_for("interndata", "Genie-1")
        self.assertEqual(
            [field.dim for field in spec.state],
            [field.dim for field in spec.action],
        )


class SegmentMaskTest(unittest.TestCase):
    def test_observation_reads_demo_and_query_is_absent(self):
        mask = user_segment_mask({"system": 2, "demo": 3, "obs": 2, "proprio": 2, "action": 2})
        # obs starts at 5. It can read demo (2..4) and not future obs token 6 from token 5.
        self.assertTrue(bool(mask[5, 2]))
        self.assertFalse(bool(mask[5, 6]))
        # demo token 2 cannot read observation token 5
        self.assertFalse(bool(mask[2, 5]))
        # action reads demo and not a future action
        self.assertTrue(bool(mask[9, 2]))
        self.assertFalse(bool(mask[9, 10]))
        # system does not read the demonstration
        self.assertFalse(bool(mask[0, 2]))

    def test_query_segment_sees_z_and_not_an_outside_observation(self):
        mask = query_segment_mask({"demo": 2, "query": 3})
        self.assertEqual(tuple(mask.shape), (5, 5))
        # query slot 0 (index 2) reads both Z tokens and the other query slots
        self.assertTrue(bool(mask[2, 0] and mask[2, 1] and mask[2, 4]))
        # Z does not read a query slot
        self.assertFalse(bool(mask[0, 2]))


class SplitQFormerTest(unittest.TestCase):
    def test_missing_wrist_changes_output_and_shape(self):
        torch.manual_seed(0)
        model = SplitDemoQFormer(visual_dim=8, dim=16, out_dim=12, heads=4, ff_mult=2, per_slot=1, num_z=4, spatial_tokens=2)
        feats = torch.randn(2, 3, 3, 2, 8)
        time = torch.linspace(0, 1, 3)[None].expand(2, -1)
        valid = torch.ones(2, 3, 3, dtype=torch.bool)
        full = model(feats, time, valid)
        dropped = valid.clone()
        dropped[:, :, 1:] = False
        partial = model(feats, time, dropped)
        self.assertEqual(tuple(full.shape), (2, 4, 12))
        self.assertFalse(torch.allclose(full, partial))


if __name__ == "__main__":
    unittest.main()
