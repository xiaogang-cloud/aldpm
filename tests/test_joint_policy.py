from __future__ import annotations

import unittest

import torch

from env.simulation_env import SimulationConfig, SimulationEnv
from models.policy import Actor, Critic
from models.state_encoder import StateEncoder, StateEncoderConfig
from utils.tensor_utils import build_state_tensor
from train import (
    build_balanced_pressure_oracle_state,
    categorical_mutual_information,
    catalog_model_oracle_scores,
)


class JointPolicyTest(unittest.TestCase):
    def test_balanced_oracle_pressure_spans_range_without_mutating_state(self):
        original_pressure = torch.full((5, 3, 1), 0.4)
        candidates = torch.tensor([[
            [0.54, 0.67], [0.52, 0.54], [0.46, 0.46],
            [0.33, 0.38], [0.20, 0.34], [0.07, 0.30],
        ]]).expand(5, -1, -1)
        state = {"pressure": original_pressure, "model_candidates": candidates}
        oracle_state = build_balanced_pressure_oracle_state(state)
        self.assertGreater(torch.unique(oracle_state["pressure"]).numel(), 1)
        self.assertGreaterEqual(oracle_state["pressure"].min().item(), 0.05)
        self.assertLessEqual(oracle_state["pressure"].max().item(), 0.95)
        self.assertTrue(torch.equal(state["pressure"], original_pressure))

    def test_catalog_oracle_changes_model_across_pressure(self):
        candidates = torch.tensor([[
            [0.54, 0.67], [0.52, 0.54], [0.46, 0.46],
            [0.33, 0.38], [0.20, 0.34], [0.07, 0.30],
        ]])
        low_state = {
            "model_candidates": candidates,
            "pressure": torch.full((1, 3, 1), 0.05),
        }
        high_state = {
            "model_candidates": candidates,
            "pressure": torch.full((1, 3, 1), 0.95),
        }
        low_best = catalog_model_oracle_scores(low_state).argmax(dim=-1).item()
        high_best = catalog_model_oracle_scores(high_state).argmax(dim=-1).item()
        self.assertNotEqual(low_best, high_best)
        self.assertLess(low_best, high_best)

    def test_state_conditioned_policy_has_higher_mutual_information(self):
        fixed = torch.tensor([[0.5, 0.5], [0.5, 0.5]])
        conditioned = torch.tensor([[0.99, 0.01], [0.01, 0.99]])
        self.assertAlmostEqual(
            categorical_mutual_information(fixed).item(), 0.0, places=6
        )
        self.assertGreater(
            categorical_mutual_information(conditioned).item(), 0.5
        )

    def test_joint_action_shape_decode_and_gradients(self):
        env = SimulationEnv(SimulationConfig(
            num_nodes=3, num_models=10, profile="homogeneous", seed=3
        ))
        state = build_state_tensor(env.reset(), torch.device("cpu"))
        encoder = StateEncoder(StateEncoderConfig(
            num_nodes=3, num_models=10, model_feature_dim=2,
            history_length=8, hidden_dim=32, embed_dim=32, num_heads=4,
        ))
        actor = Actor(32, 3, 10)
        critic = Critic(32)
        node_emb, model_emb, global_emb = encoder(state)
        logits = actor(node_emb, model_emb, global_emb)
        self.assertEqual(logits.shape, (1, 30))
        node, model = actor.decode_action(torch.tensor([29]))
        self.assertEqual((node.item(), model.item()), (2, 9))
        node_probs, model_probs = actor.marginal_probabilities(logits)
        self.assertEqual(node_probs.shape, (1, 3))
        self.assertEqual(model_probs.shape, (1, 10))
        self.assertAlmostEqual(node_probs.sum().item(), 1.0, places=6)
        self.assertAlmostEqual(model_probs.sum().item(), 1.0, places=6)
        loss = -logits[:, 0].mean() + critic(global_emb).square().mean()
        loss.backward()
        self.assertIsNotNone(encoder.model_encoder.net[0].weight.grad)
        self.assertGreater(encoder.model_encoder.net[0].weight.grad.abs().sum().item(), 0.0)
        conditional_grad = actor.conditional_model_head[-1].weight.grad
        self.assertIsNotNone(conditional_grad)
        self.assertGreater(conditional_grad.abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
