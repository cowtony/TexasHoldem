from http.server import ThreadingHTTPServer
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from urllib.request import Request, urlopen

from poker_ai.serving.web_arena import ArenaSession, make_arena_handler


class WebArenaTest(unittest.TestCase):
    def test_arena_2p_to_10p_zero_leakage_and_raw_logging(self):
        with TemporaryDirectory() as td:
            session = ArenaSession(player_name="arena_test", profiles_dir=Path(td), num_players=10, seed=11)
            server = ThreadingHTTPServer(("127.0.0.1", 0), make_arena_handler(session))
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with urlopen(f"http://127.0.0.1:{port}/") as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertIn("2-10P UNIFIED DIN ARENA", resp.read().decode("utf-8"))

                with urlopen(f"http://127.0.0.1:{port}/api/state") as resp:
                    st = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(st["num_players"], 10)
                self.assertEqual(len(st["seats"]), 10)
                self.assertIn("hero_features", st)
                self.assertIn("profile", st)
                self.assertIn("embeddings", st)
                if not st["done"] and st["custom_bet"] is not None:
                    cb = st["custom_bet"]
                    self.assertGreaterEqual(cb["max_add"], cb["min_add"])
                    req_cb = Request(
                        f"http://127.0.0.1:{port}/api/action",
                        data=json.dumps({"custom_bet": cb["min_add"]}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urlopen(req_cb) as resp:
                        st = json.loads(resp.read().decode("utf-8"))
                gen_row = next(r for r in st["embeddings"]["human_sims"] if r["key"] == "generalized")
                self.assertAlmostEqual(gen_row["cosine"], 1.0, places=3)
                if not st["done"]:
                    for s in st["seats"][1:]:
                        self.assertTrue(all(c.get("hidden") for c in s["cards"]))

                for _ in range(2):
                    while not st["done"]:
                        act = st["legal_actions"][0]["id"]
                        req = Request(
                            f"http://127.0.0.1:{port}/api/action",
                            data=json.dumps({"action": act}).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with urlopen(req) as resp:
                            st = json.loads(resp.read().decode("utf-8"))
                    req_next = Request(
                        f"http://127.0.0.1:{port}/api/new_hand",
                        data=b"{}",
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urlopen(req_next) as resp:
                        st = json.loads(resp.read().decode("utf-8"))

                # Switch dynamically to 2P Heads-Up and 6P
                for target_n in (2, 6):
                    req_sw = Request(
                        f"http://127.0.0.1:{port}/api/set_players",
                        data=json.dumps({"num_players": target_n}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urlopen(req_sw) as resp:
                        sw = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(sw["num_players"], target_n)
                    self.assertEqual(len(sw["seats"]), target_n)

                self.assertGreaterEqual(sw["meta"]["recorded_hands"], 2)
                log_file = Path(td) / "arena_test_raw_hands.jsonl"
                self.assertTrue(log_file.exists())

                req_adapt = Request(f"http://127.0.0.1:{port}/api/adapt", data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
                with urlopen(req_adapt) as resp:
                    st_ad = json.loads(resp.read().decode("utf-8"))
                self.assertIn("embeddings", st_ad)
                req_rst = Request(f"http://127.0.0.1:{port}/api/reset_profile", data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
                with urlopen(req_rst) as resp:
                    st_rst = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(st_rst["profile"]["hands"], 0)
            finally:
                server.shutdown()
                server.server_close()
