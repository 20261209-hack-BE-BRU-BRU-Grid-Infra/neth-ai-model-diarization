"""Exercise the actual socket, server process, authentication and checkpoint in Azure."""

import json
import os
import secrets
import socket
import subprocess
import sys
import time
import unittest
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from websockets.sync.client import connect

from test_engine import speech_excerpt


@unittest.skipUnless(os.environ.get("NETH_TEST_MODEL_DIR"), "requires the verified checkpoint")
class VoiceTransportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            cls.port = listener.getsockname()[1]
        origin = f"127.0.0.1:{cls.port}"
        cls.http = "http://" + origin
        cls.ws = "ws://" + origin
        cls.headers = {"Authorization": "Bearer " + secrets.token_urlsafe(32)}
        environment = dict(os.environ, MODEL_DIR=os.environ["NETH_TEST_MODEL_DIR"], PORT=str(cls.port),
                           NETH_DIARIZATION_TOKEN=cls.headers["Authorization"][7:])
        server = subprocess.Popen([sys.executable, "-m", "src.api"], env=environment)
        cls.addClassCleanup(cls.stop_server, server)
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if server.poll() is not None:
                raise RuntimeError(f"Server exited on startup ({server.returncode})")
            try:
                with urlopen(cls.http + "/readyz", timeout=1) as response:
                    if json.load(response)["ready"]:
                        break
            except (URLError, TimeoutError):
                time.sleep(0.2)
        else:
            raise TimeoutError("Timed out waiting for the model server")

    @staticmethod
    def stop_server(server):
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()

    def test_post_real_turn_and_reject_anonymous_audio(self):
        path = self.http + "/v1/diarize?sample_rate=16000"
        audio = speech_excerpt("en-Alice_woman.wav")
        with self.assertRaises(HTTPError) as denied:
            urlopen(Request(path, data=audio), timeout=10)
        self.assertEqual(denied.exception.code, 401)
        headers = {**self.headers, "Content-Type": "application/octet-stream"}
        with urlopen(Request(path, data=audio, headers=headers), timeout=30) as response:
            result = json.load(response)
        self.assertEqual(result["scope"], "clip")
        self.assertEqual(result["duration_ms"], 6000)
        self.assertTrue(any(s["speaker"] == "S1" for s in result["segments"]))

    def test_websocket_emits_evidence_before_flush_and_rejects_anonymous_upgrade(self):
        path = self.ws + "/v1/stream?sample_rate=16000"
        from websockets.exceptions import InvalidStatus
        with self.assertRaises(InvalidStatus) as denied:
            with connect(path, open_timeout=5):
                self.fail("Anonymous WebSocket unexpectedly connected")
        self.assertEqual(denied.exception.response.status_code, 403)
        audio = speech_excerpt("en-Alice_woman.wav")[:64000]
        with connect(path, additional_headers=self.headers, open_timeout=10) as stream:
            self.assertEqual(json.loads(stream.recv(timeout=10))["type"], "ready")
            for offset in range(0, len(audio), 640):
                stream.send(audio[offset:offset + 640])
            first = json.loads(stream.recv(timeout=20))
            self.assertEqual((first["type"], first["start_ms"]), ("segments", 0))
            stream.send("flush")
            events = [first]
            while events[-1]["type"] != "final":
                event = json.loads(stream.recv(timeout=20))
                self.assertIn(event["type"], ["segments", "final"])
                events.append(event)
            self.assertEqual(events[-1]["duration_ms"], 2000)
            self.assertTrue(any(row["segments"] for row in events[:-1]))
