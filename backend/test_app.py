"""Run from backend/: python -m unittest"""
import asyncio
import io
import os
import tempfile
import unittest

import numpy as np
from fastapi import HTTPException, UploadFile
from PIL import Image, ImageFilter

import app
from model_runner import ModelNotLoadedError, BerryIoModelRunner


class AuthTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.saved = app.USERS_FILE, app.HISTORY_FILE
        app.USERS_FILE = os.path.join(self.tmp.name, "users.json")
        app.HISTORY_FILE = os.path.join(self.tmp.name, "history.json")
        app.init_default_users()

    def tearDown(self):
        app.USERS_FILE, app.HISTORY_FILE = self.saved
        self.tmp.cleanup()

    def test_tokens(self):
        token = app.make_token("john")
        self.assertEqual(app.resolve_username(f"Bearer {token}"), "john")
        self.assertEqual(app.resolve_username(None), app.GUEST)
        for bad in ("john:demo", "john", "sarah:" + token.split(":")[1], "jöhn:é"):
            with self.assertRaises(HTTPException) as e:
                app.resolve_username(f"Bearer {bad}")
            self.assertEqual(e.exception.status_code, 401)

    def test_legacy_password_is_upgraded_on_login(self):
        import hashlib
        users = app.load_users()
        users[0]["password_hash"] = hashlib.sha256(b"password123berryio_salt_2026").hexdigest()
        app.save_users(users)
        with self.assertRaises(HTTPException):
            app.login_user(app.LoginRequest(username="john", password="wrong"))
        for _ in range(2):  # old hash first, then the upgraded one
            app.login_user(app.LoginRequest(username="john", password="password123"))
        self.assertIn("$", app.load_users()[0]["password_hash"])

    def test_demo_list_hides_registered_users(self):
        app.register_user(app.RegisterRequest(username="private_user", password="test-pass"))
        names = [u["username"] for u in app.get_demo_users()["users"]]
        self.assertEqual(sorted(names), ["john", "sarah"])
        with self.assertRaises(HTTPException):
            app.register_user(app.RegisterRequest(username=app.GUEST, password="test-pass"))

    def test_history_is_private(self):
        app.save_history([{"id": "1", "username": "john"}, {"id": "2", "username": "sarah"}])
        sarah = "Bearer " + app.make_token("sarah")
        self.assertEqual([h["id"] for h in app.get_scan_history(authorization=sarah)["history"]], ["2"])
        app.clear_scan_history(authorization=sarah)
        self.assertEqual([h["id"] for h in app.load_history()], ["1"])


class ModelTest(unittest.TestCase):
    def setUp(self):
        buf = io.BytesIO()
        Image.fromarray(np.random.default_rng(0).integers(0, 255, (1500, 2000, 3), np.uint8)).save(buf, "JPEG")
        self.photo = buf.getvalue()

    def test_missing_model_is_an_error_not_a_guess(self):
        with tempfile.TemporaryDirectory() as empty, self.assertRaises(ModelNotLoadedError):
            BerryIoModelRunner(empty).predict(self.photo)

    def test_prediction_is_repeatable_and_sums_to_100(self):
        a, b = app.runner.predict(self.photo), app.runner.predict(self.photo)
        self.assertEqual(a, b)
        self.assertAlmostEqual(sum(p["probability"] for p in a["class_probabilities"]), 100, delta=0.1)
        self.assertEqual(a["prediction"]["class_name"], a["class_probabilities"][0]["class_name"])

    def test_large_sharp_leaf_passes_checks_and_blurred_one_is_flagged(self):
        # Green texture upscaled to 24 MP: sharp to the eye, but flat pixel to pixel
        noise = np.random.default_rng(1).integers(0, 90, (400, 600, 3), np.uint8)
        leaf = Image.fromarray(noise + np.array([20, 110, 20], np.uint8)).resize((6000, 4000), Image.BICUBIC)
        saved, app.save_history = app.save_history, lambda h: None
        try:
            for img, expected in ((leaf, "success"), (leaf.filter(ImageFilter.GaussianBlur(120)), "poor_quality")):
                buf = io.BytesIO()
                img.save(buf, "JPEG")
                buf.seek(0)
                result = asyncio.run(app.predict_leaf(UploadFile(buf), force="false", authorization=None))
                if not isinstance(result, dict):
                    import json
                    result = json.loads(result.body)
                self.assertEqual(result["status"], expected)
        finally:
            app.save_history = saved


if __name__ == "__main__":
    unittest.main()
