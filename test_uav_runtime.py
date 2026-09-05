import json
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from uav_dashboard import create_dashboard_server
from uav_runtime import (
    AtomicConfigStore,
    FlightControls,
    LatestItemQueue,
    RuntimeMetrics,
)


class RuntimeConfigTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.path = Path(self.temporary.name) / "flight.json"
        self.store = AtomicConfigStore(self.path)

    def tearDown(self):
        self.temporary.cleanup()

    def test_update_and_reload(self):
        controls, revision = self.store.update(
            {"dense_min_score": 0.41}, expected_revision=0
        )
        self.assertEqual(revision, 1)
        self.assertEqual(controls.dense_min_score, 0.41)
        reloaded = AtomicConfigStore(self.path)
        self.assertEqual(reloaded.snapshot()[0].dense_min_score, 0.41)

    def test_rejects_invalid_cross_field_thresholds(self):
        with self.assertRaisesRegex(ValueError, "cannot exceed"):
            self.store.update(
                {
                    "dense_min_score": 0.2,
                    "sparse_trigger_min_score": 0.3,
                }
            )

    def test_invalid_external_edit_keeps_last_good_snapshot(self):
        self.store.update({"dense_min_score": 0.4})
        self.path.write_text("{", encoding="utf-8")
        controls, revision = self.store.snapshot()
        self.assertEqual(controls.dense_min_score, 0.4)
        self.assertEqual(revision, 1)
        self.assertIsNotNone(self.store.document()["reload_error"])
        self.store.update({"dense_min_score": 0.42}, expected_revision=1)
        self.assertIsNone(self.store.document()["reload_error"])

    def test_integer_controls_are_strict(self):
        with self.assertRaisesRegex(ValueError, "must be an integer"):
            self.store.update({"sparse_max_dim": 320.5})


class QueueTests(unittest.TestCase):
    def test_latest_item_replaces_stale_item(self):
        dropped = []
        queue = LatestItemQueue(lambda: dropped.append(True))
        queue.put("old")
        queue.put("new")
        self.assertEqual(queue.get(), "new")
        self.assertEqual(len(dropped), 1)


class DashboardTests(unittest.TestCase):
    def test_config_api_updates_revision(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = AtomicConfigStore(Path(temporary) / "flight.json")
            server = create_dashboard_server(
                store, RuntimeMetrics(), "127.0.0.1", 0
            )
            import threading

            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                root = f"http://127.0.0.1:{server.server_port}"
                request = urllib.request.Request(
                    root + "/api/config",
                    method="PUT",
                    headers={"Content-Type": "application/json"},
                    data=json.dumps(
                        {
                            "expected_revision": 0,
                            "changes": {"dense_min_score": 0.4},
                        }
                    ).encode(),
                )
                with urllib.request.urlopen(request) as response:
                    document = json.load(response)
                self.assertEqual(document["revision"], 1)
                self.assertEqual(document["controls"]["dense_min_score"], 0.4)

                stale = urllib.request.Request(
                    root + "/api/config",
                    method="PUT",
                    headers={"Content-Type": "application/json"},
                    data=json.dumps(
                        {
                            "expected_revision": 0,
                            "changes": {"dense_min_score": 0.5},
                        }
                    ).encode(),
                )
                with self.assertRaises(urllib.error.HTTPError) as context:
                    urllib.request.urlopen(stale)
                self.assertEqual(context.exception.code, 409)
            finally:
                server.shutdown()
                server.server_close()
                thread.join()


if __name__ == "__main__":
    unittest.main()
