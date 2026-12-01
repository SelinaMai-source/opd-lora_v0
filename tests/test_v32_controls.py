import json
import unittest
from collections import Counter
from unittest.mock import patch

import torch

from baselines.basic_baselines.opsd.method import token_divergence
from core.replay_budget import allocate_v31
from methods.opsd import ce_plus_opsd
from scripts.export_v31_results import METRICS
from scripts.export_v32_results import paired
from scripts.v31_matrix import EVAL_PROTOCOL, FIXED_PROTOCOL
from scripts.v32_matrix import DEST, FIXED_U
from tests.test_v31_controls import get_method, stage_case


class V32Controls(unittest.TestCase):
    def test_fixed_u_preserves_common_physical_budget(self):
        for history in (1, 3):
            records = []
            for policy in ("fixed_random", "fixed_pgdr", "fixed_compat_uniform"):
                method = get_method(policy)
                method.protocol["version"] = "v3.2"
                stage, fit = stage_case(method, history)
                with patch.object(method, "_select_true_prototype_related",
                                  wraps=method._select_true_prototype_related) as ranked:
                    mixed = method._mix_current_and_replay(stage, fit)
                    if policy == "fixed_compat_uniform":
                        ranked.assert_not_called()
                log = method._last_replay_log
                self.assertEqual(len(mixed),56)
                self.assertEqual(log["n_replay_actual"],11)
                self.assertEqual(log["replay_repeated"],max(0,11-10*history))
                records.append(tuple(log[x] for x in ("memory_plan_sha256","current_plan_sha256","replay_insertion_positions")))
            self.assertTrue(all(r == records[0] for r in records))

    def test_matched_random_budget_equals_zero_replacement(self):
        for count in (1, 2):
            runs=[]
            for policy in ("perturb","matched_random"):
                m=get_method(policy)
                stage, fit=stage_case(m,count)
                runs.append(len(m._mix_current_and_replay(stage,fit)))
            self.assertEqual(runs,[55,55] if count==1 else [56,56])
        self.assertEqual(allocate_v31(fit_count=45,history_count=0,policy="fixed_compat_uniform",rho=.2),(45,0,0,0))

    def test_registered_scope_and_cross_protocol_pairing(self):
        manifest=json.loads((DEST/"manifest.json").read_text())
        self.assertEqual(Counter(r["stage"] for r in manifest),{1:10,2:12})
        common=dict(stream="instrdialog", seed=456, metrics_status="complete", evaluation_protocol_id=EVAL_PROTOCOL,
                    **{m:1 for m in METRICS})
        rows,_=paired([dict(common,run_id="P",method_id="pgdr_rho20_fixed56_ce_opsd",training_protocol_id=FIXED_PROTOCOL),
                       dict(common,run_id="U",method_id=FIXED_U,training_protocol_id="incompatible")])
        selected=next(r for r in rows if (r["contrast"],r["stream"],r["seed"])==("fixed56_P_minus_U","instrdialog",456))
        self.assertEqual(selected["status"],"incomplete")

    def test_opsd_objective_and_detached_teacher(self):
        policy=torch.tensor([[1.,-1.],[-1.,1.]],requires_grad=True)
        teacher=torch.tensor([[-.5,.5],[.2,-.2]],requires_grad=True)
        ce=policy.square().mean()
        divergence=token_divergence(teacher.detach(),policy,kind="jsd",beta=.5)
        goal=ce_plus_opsd(ce,divergence,.2)
        self.assertAlmostEqual(goal.item(),ce.item()+.2*divergence.item(),places=6)
        gradient,=torch.autograd.grad(divergence,policy)
        self.assertGreater(gradient.abs().sum().item(),0)
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertIsNone(teacher.grad)
        self.assertEqual(ce_plus_opsd(ce,None,0).item(),ce.item())
