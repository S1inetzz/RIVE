"""Run with python main.py test. No optimizer step is executed."""
import json
from pathlib import Path
import os
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from stages import Policy, compute, mock, read_stage
from generate_classification import PART, TASK, write
from splits import classification_split
from forward_kinematics import fk
from planner import proprio
from kinematics import fk as numpy_fk


class TrainingTests(unittest.TestCase):
    def test_geometry(self):
        q = np.random.default_rng(3).normal(size=(4, 14))
        np.testing.assert_allclose(fk(torch.tensor(q)).numpy(), numpy_fk(q)[0], atol=1e-6)
        self.assertEqual(proprio(q).shape, (4, 38))

    def test_invalid_data(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.npz"
            stage = mock(1)
            stage["actions"][0, 0, 0] = np.nan
            np.savez(path, **stage)
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                read_stage(path)
            np.savez(path, actions=np.zeros((1, 1)))
            with self.assertRaisesRegex(ValueError, "expected"):
                read_stage(path)

    def test_gradient_paths(self):
        torch.manual_seed(12)
        net = Policy()
        batch = {k: torch.as_tensor(v).float() for k, v in mock(1).items()}
        unit = torch.ones(14)
        loss, _, _ = compute(net, batch, (unit * 0, unit, -unit, unit))
        gradients = torch.autograd.grad(loss, (
            net.p.action[-1].weight, net.p.blocks[0].route.weight,
            net.p.done[-1].weight, net.outcome[-1].weight))
        for grad in gradients:
            self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)

    def test_export_contract(self):
        model = Policy()
        state = model.state_dict()
        exported = {k: v for k, v in state.items()
                    if not k.startswith(("p.phys.", "p.future."))}
        model.load_executor(exported)
        del exported["p.initial"]
        with self.assertRaises(RuntimeError):
            model.load_executor(exported)

    def test_split(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            folder = base / "training"
            folder.mkdir()
            (folder / "groups.json").write_text("[[[31001, 0, 2]]]")
            def scene(root, card, index, x):
                p = root / str(card) / PART / "0"
                p.mkdir(parents=True, exist_ok=True)
                items = [{"default_pos": [x, 0, 0]}, {"default_pos": [0.3, 0, 0]}]
                (p / f"{TASK}_{index}.json").write_text(json.dumps({"Rigid": {"a": items}}))
            scene(folder, 0, 0, 0.001)
            for c in range(4):
                for i in range(8):
                    scene(base / "layouts/jc", c, i, 0.0011 if i == 5 else 0.1)
            with patch.dict(os.environ, RIVE_TRAIN_LAYOUTS=str(folder)):
                self.assertEqual(classification_split(base), {})
                records = base / "classification/records"
                records.mkdir(parents=True)
                np.savez(records / "sample.npz", layout=[31001, 0, 2])
                result = classification_split(base)
                self.assertEqual(result[0, 5], "seen")
                self.assertEqual(result[0, 0], "unseen")
                np.savez(records / "sample.npz", layout=[2, 0, 2])
                with self.assertRaisesRegex(ValueError, "Unmatched"):
                    classification_split(base)
            with self.assertRaises(FileExistsError):
                write(base, folder)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(argv=["test_training"], verbosity=2)
