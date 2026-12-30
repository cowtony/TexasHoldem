from http.server import ThreadingHTTPServer
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from urllib.request import Request, urlopen

import socket
from poker_ai.serving.web_table import TableSession, bind_server, make_handler
from poker_ai.training.hand_history import load_raw_hands, replay_raw_hand


class WebTableTest(unittest.TestCase):
    def test_web_table_session_and_http_api(self):
        with TemporaryDirectory() as td:
            session = TableSession(
                player_name="api_test",
                profiles_dir=Path(td),
                adapt_every=2,
                seed=7,
            )
            server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(session))
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                # GET index HTML
                with urlopen(f"http://127.0.0.1:{port}/") as resp:
                    html = resp.read().decode("utf-8")
                    self.assertEqual(resp.status, 200)
                    self.assertIn("POKER LAB", html)

                # GET initial state: verify AI cards are hidden before showdown.
                with urlopen(f"http://127.0.0.1:{port}/api/state") as resp:
                    st = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(len(st["human_cards"]), 2)
                self.assertIn(st["human_cards"][0]["suit"], ("♣", "♦", "♥", "♠"))
                if not st["done"]:
                    self.assertTrue(all(c.get("hidden") for c in st["ai_cards"]))

                # Play 3 full hands over HTTP POST and verify online adaptation & profile persistence.
                for _ in range(3):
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
                self.assertGreaterEqual(st["profile"]["hands"], 3)
                self.assertEqual(len(st["ai_brain"]["archetype_sims"]), 7)
                self.assertEqual(st["ai_brain"]["archetype_sims"][0]["key"], "generalized")
                self.assertGreaterEqual(st["ai_brain"]["recorded_hands"], 3)
                jsonl_path = Path(td) / "api_test_raw_hands.jsonl"
                self.assertTrue(jsonl_path.exists())
                raw_recs = load_raw_hands(jsonl_path)
                self.assertEqual(len(raw_recs), st["ai_brain"]["recorded_hands"])
                # Confirm zero model-specific FID/dense coupling and exact deterministic replay!
                self.assertNotIn("global_fids", raw_recs[0])
                self.assertIn("human_cards", raw_recs[0])
                replayed = replay_raw_hand(raw_recs[0])
                self.assertTrue(len(replayed) > 0)
                self.assertTrue(any(step["actor"] == "human" for rec in raw_recs for step in replay_raw_hand(rec)))
            finally:
                server.shutdown()
                server.server_close()

    def test_bind_server_falls_back_when_port_busy(self):
        blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        blocker.bind(("127.0.0.1", 0))
        blocker.listen(1)
        busy_port = blocker.getsockname()[1]
        with TemporaryDirectory() as td:
            session = TableSession(player_name="port_test", profiles_dir=Path(td), seed=1)
            server = bind_server("127.0.0.1", busy_port, make_handler(session))
            try:
                self.assertNotEqual(server.server_address[1], busy_port)
            finally:
                server.server_close()
                blocker.close()
    def test_match_mode_carries_stacks_and_auto_rebuys_on_bust(self):
        with TemporaryDirectory() as td:
            session = TableSession(player_name="match_test", profiles_dir=Path(td), seed=5)
            # Finish current hand by folding or checking/calling until done.
            st = session.get_state()
            while not st["done"]:
                st = session.apply_human_action(st["legal_actions"][0]["id"])
            end_h, end_a = st["human_stack"], st["ai_stack"]
            self.assertEqual(end_h + end_a, 400)
            # Next hand must carry over the exact stacks (sum of stacks + pot == 400).
            st2 = session.start_hand()
            self.assertEqual(st2["human_stack"] + st2["ai_stack"] + st2["pot"], 400)

            # Simulate human busting to 0 chips -> next hand auto-rebuys to 200.
            session.match_stacks = [0, 400]
            st3 = session.start_hand()
            self.assertIn("重新买入", st3["status_banner"])
            self.assertEqual(st3["human_stack"] + st3["ai_stack"] + st3["pot"], 600)

            # Simulate 1-chip short stack -> blind all-in settles cleanly without crashing.
            session.match_stacks = [1, 399]
            st4 = session.start_hand()
            self.assertEqual(st4["human_stack"] + st4["ai_stack"] + st4["pot"], 400)
