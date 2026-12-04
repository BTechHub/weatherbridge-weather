import time
import unittest
from unittest import mock

from wbwx import blend, fetch


class Resp:
    def __init__(self, status):
        self.status_code = status
        self.text = ""
        self.content = b""


def answers(by_host):
    """A fake session.get: by_host maps a URL prefix to the status it answers; calls are recorded."""
    calls = []

    def get(url, headers=None, timeout=None):
        calls.append(url)
        for prefix, status in by_host.items():
            if url.startswith(prefix):
                return Resp(status)
        raise AssertionError(url)

    return get, calls


class Fetch(unittest.TestCase):
    def setUp(self):
        blend._ecmwf_aws_slow.clear()
        p = mock.patch("wbwx.fetch.time.sleep")
        self.sleep = p.start()
        self.addCleanup(p.stop)

    def test_slowdown_is_reported_as_throttled(self):
        get, calls = answers({"https://a/": 503})
        with mock.patch.object(fetch._session, "get", get):
            with self.assertRaises(fetch.Throttled):
                fetch.get("https://a/x", tries=3)
        self.assertEqual(len(calls), 3)
        self.assertEqual([c.args[0] for c in self.sleep.call_args_list], [2, 4])  # no wait after the last try

    def test_waits_are_capped(self):
        get, _ = answers({"https://a/": 500})
        with mock.patch.object(fetch._session, "get", get):
            with self.assertRaises(IOError):
                fetch.get("https://a/x", tries=8)
        self.assertEqual(max(c.args[0] for c in self.sleep.call_args_list), 30)

    def test_deadline_stops_retries(self):
        get, calls = answers({"https://a/": 503})
        with mock.patch.object(fetch._session, "get", get):
            with self.assertRaises(TimeoutError):
                fetch.get("https://a/x", tries=8, deadline=time.monotonic() + 7)  # waits of 2 and 4 s fit (sleep is faked), 8 s does not
        self.assertEqual(len(calls), 3)
        with mock.patch.object(fetch._session, "get", get):
            with self.assertRaises(TimeoutError):
                fetch.get("https://a/x", deadline=time.monotonic() - 1)

    def test_ecmwf_moves_to_google_cloud_when_aws_says_slowdown(self):
        aws, gcp = blend.ECMWF_BASES
        get, calls = answers({aws: 503, gcp: 200})
        with mock.patch.object(fetch._session, "get", get):
            blend.ecmwf_get("/a.index")
            self.assertTrue(blend._ecmwf_aws_slow.is_set())
            blend.ecmwf_get("/b.index")
        self.assertEqual(calls, [aws + "/a.index", aws + "/a.index", gcp + "/a.index", gcp + "/b.index"])

    def test_ecmwf_missing_file_is_not_looked_for_elsewhere(self):
        aws, gcp = blend.ECMWF_BASES
        get, calls = answers({aws: 404, gcp: 200})
        with mock.patch.object(fetch._session, "get", get):
            with self.assertRaises(FileNotFoundError):
                blend.ecmwf_get("/a.index")
        self.assertEqual(calls, [aws + "/a.index"])
        self.assertFalse(blend._ecmwf_aws_slow.is_set())

    def test_ecmwf_run_check_uses_google_cloud_while_aws_throttles(self):
        aws, gcp = blend.ECMWF_BASES
        get, _ = answers({aws: 503})
        with mock.patch.object(fetch._session, "get", get), mock.patch.object(fetch, "exists", return_value=False) as ex:
            self.assertFalse(blend.ecmwf_exists("/c.index"))
        ex.assert_called_once_with(gcp + "/c.index")
        self.assertTrue(blend._ecmwf_aws_slow.is_set())


if __name__ == "__main__":
    unittest.main()
