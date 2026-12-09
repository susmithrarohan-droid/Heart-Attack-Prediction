import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import app as heart_app


class AdminAccessTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.data_file = Path(self.temp_dir.name) / "app_data.json"
        self.data_patch = patch.object(heart_app, "DATA_FILE", self.data_file)
        self.username_patch = patch.object(heart_app, "ADMIN_USERNAME", "ROHAN")
        self.password_patch = patch.object(heart_app, "ADMIN_PASSWORD", "test-secret")
        self.data_patch.start()
        self.username_patch.start()
        self.password_patch.start()
        self.addCleanup(self.temp_dir.cleanup)
        self.addCleanup(self.data_patch.stop)
        self.addCleanup(self.username_patch.stop)
        self.addCleanup(self.password_patch.stop)
        heart_app.app.config.update(TESTING=True, SECRET_KEY="test-secret-key")
        self.client = heart_app.app.test_client()

    def test_admin_route_shows_login_but_not_dashboard_to_unauthorized_visitors(self):
        response = self.client.get("/admin")

        self.assertEqual(response.status_code, 401)
        self.assertIn(b"Unauthorized access", response.data)
        self.assertIn(b"Admin Login", response.data)
        self.assertNotIn(b"Admin Control Panel", response.data)

    def test_admin_login_rejects_invalid_credentials(self):
        response = self.client.post(
            "/admin",
            data={"username": "ROHAN", "password": "wrong"},
        )

        self.assertEqual(response.status_code, 401)
        self.assertIn(b"Unauthorized access", response.data)
        self.assertNotIn(b"Admin Control Panel", response.data)

    def test_user_cleared_prediction_remains_visible_to_admin(self):
        self.data_file.write_text(json.dumps({
            "users": [{"username": "alice", "created_at": "2026-01-01"}],
            "predictions": [{
                "username": "alice",
                "timestamp": "2026-01-02 12:00:00",
                "age": 45,
                "gender": "Female",
                "positive_votes": 1,
                "negative_votes": 4,
                "consensus": "No Heart Attack Possibility",
                "inputs": {},
                "model_results": {},
                "cleared_by_user": False,
            }],
            "login_logs": [{
                "username": "alice",
                "timestamp": "2026-01-02 11:00:00",
            }],
        }), encoding="utf-8")

        with self.client.session_transaction() as user_session:
            user_session["user_logged_in"] = True
            user_session["username"] = "alice"

        clear_response = self.client.post("/history/clear")
        self.assertEqual(clear_response.status_code, 302)

        with self.client.session_transaction() as user_session:
            user_session.clear()

        login_response = self.client.post(
            "/admin",
            data={"username": "Rohan", "password": "test-secret"},
        )
        self.assertEqual(login_response.status_code, 302)

        admin_response = self.client.get("/admin")
        self.assertEqual(admin_response.status_code, 200)
        for section in (
            b"User Accounts",
            b"Login Activity",
            b"Predictions",
            b"Machine Learning Models",
        ):
            self.assertIn(section, admin_response.data)
        self.assertIn(b"Cleared by User", admin_response.data)
        self.assertIn(b"2026-01-02 12:00:00", admin_response.data)
        self.assertIn(b"Clear Login History", admin_response.data)
        self.assertIn(b"Clear All Predictions", admin_response.data)

    def test_public_user_login_does_not_expose_admin_link(self):
        response = self.client.get("/login")

        self.assertEqual(response.status_code, 200)
        self.assertNotIn(b"Admin Control Panel", response.data)
        self.assertNotIn(b">Admin</a>", response.data)


if __name__ == "__main__":
    unittest.main()