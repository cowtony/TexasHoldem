from http.server import ThreadingHTTPServer
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from urllib.request import Request, urlopen

from poker_ai.engine.multi_holdem import MultiPlayerHoldemEnv
from poker_ai.features.multi_state_encoder import encode_multi_observation
from poker_ai.models.din_poker_net import DINPokerNet
from poker_ai.serving.web_arena import ArenaSession, make_arena_handler
from poker_ai.training.ppo_unified import compute_seat_gae, train_unified_din


class UnifiedPPOAndServingTest(unittest.TestCase):
    def test_compute_seat_gae_bootstraps_multi_street(self):
        env = MultiPlayerHoldemEnv(num_players=2, seed=7)
        enc = encode_multi_observation(env.reset(button=0, player_ids=(0, 0)))
        steps = [
            (enc, 1, -0.5, 0.2),  # street 0
            (enc, 3, -0.7, 0.6),  # street 1 (terminal)
        ]
        out = compute_seat_gae(steps, terminal_ret_bb=10.0, gamma=0.99, lam=0.95)
        self.assertEqual(len(out), 2)
        # Terminal return = 10.0 / 10.0 = 1.0 -> delta_1 = 1.0 - 0.6 = 0.4
        self.assertAlmostEqual(out[1][9], 0.4, places=5)
        self.assertAlmostEqual(out[1][10], 1.0, places=5)
        # Step 0 delta_0 = 0 + 0.99*0.6 - 0.2 = 0.394; gae_0 = 0.394 + 0.99*0.95*0.4 = 0.7702
        self.assertAlmostEqual(out[0][9], 0.394 + 0.99 * 0.95 * 0.4, places=5)

    def test_train_unified_din_2p_to_6p_and_checkpoint(self):
        with TemporaryDirectory() as td:
            ckpt = Path(td) / "unified_din.pt"
            model, metrics = train_unified_din(
                total_hands=120,
                hands_per_step=60,
                workers=2,
                emb_dim=8,
                hidden_dim=32,
                checkpoint_path=ckpt,
                seed=19,
                eval_every=1,
                eval_hands=40,
                verbose=False,
            )
            self.assertTrue(ckpt.exists())
            self.assertIn("audit_2p", metrics)
            self.assertIn("audit_6p", metrics)
            self.assertIn("audit_10p", metrics)
            restored, meta = DINPokerNet.load_checkpoint(ckpt)
            self.assertEqual(meta["trainer"], "ppo_unified_v2_10max")
            self.assertIn(2, meta["table_sizes"])
            self.assertIn(6, meta["table_sizes"])
            self.assertIn(10, meta["table_sizes"])
            for np in (2, 6, 10):
                env = MultiPlayerHoldemEnv(num_players=np, seed=np)
                enc = encode_multi_observation(env.reset(button=0, player_ids=(0,) * np))
                act, probs, _ = restored.select_action(enc, deterministic=True)
                self.assertTrue(enc.legal_mask[act])
                self.assertAlmostEqual(sum(probs), 1.0, places=5)

            # Resume from saved checkpoint: should accumulate hands or keep baseline safely without crashing.
            _, metrics2 = train_unified_din(
                total_hands=60,
                hands_per_step=60,
                workers=1,
                checkpoint_path=ckpt,
                resume_from=ckpt,
                seed=19,
                eval_every=1,
                eval_hands=40,
                verbose=False,
            )
            self.assertGreaterEqual(metrics2["score"], metrics["score"] - 1e-6)

    def test_web_arena_switches_between_2p_and_10p(self):
        with TemporaryDirectory() as td:
            session = ArenaSession(player_name="uni_test", profiles_dir=Path(td), num_players=2, seed=9)
            server = ThreadingHTTPServer(("127.0.0.1", 0), make_arena_handler(session))
            port = server.server_address[1]
            th = threading.Thread(target=server.serve_forever, daemon=True)
            th.start()
            try:
                with urlopen(f"http://127.0.0.1:{port}/api/state") as resp:
                    st2 = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(st2["num_players"], 2)
                self.assertEqual(len(st2["seats"]), 2)

                req = Request(
                    f"http://127.0.0.1:{port}/api/set_players",
                    data=json.dumps({"num_players": 10}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(req) as resp:
                    st10 = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(st10["num_players"], 10)
                self.assertEqual(len(st10["seats"]), 10)
                if not st10["done"]:
                    for s in st10["seats"][1:]:
                        self.assertTrue(all(c.get("hidden") for c in s["cards"]))
            finally:
                server.shutdown()
                server.server_close()
