import datetime as dt
import io
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from wbwx import maptiles, seamap


def world(step=0.5):
    lat = np.arange(-89.75, 90, step)
    lon = np.arange(-179.75, 180, step)
    return lat, lon


class Colours(unittest.TestCase):
    def test_sst_ramp_and_edges(self):
        t = np.array([[np.nan, 5.0, 28.0]], dtype=np.float32)
        rgba = seamap.sst_colour(t, np.array([[False, False, True]]))
        self.assertEqual(rgba[0, 0, 3], 0)  # land / no data stays clear
        self.assertGreater(rgba[0, 1, 2], rgba[0, 1, 0])  # cold is blue
        self.assertEqual(tuple(rgba[0, 2]), seamap.EDGE_RGBA)  # an edge is drawn white

    def test_chlorophyll_log_scale(self):
        rgba = seamap.chl_colour(np.array([np.nan, 0.05, 2.0], dtype=np.float32))
        self.assertEqual(rgba[0, 3], 0)
        self.assertGreater(rgba[1, 2], rgba[1, 1])  # clear water: blue
        self.assertGreater(rgba[2, 1], rgba[2, 2])  # rich water: green


class Grids(unittest.TestCase):
    def test_grid_either_latitude_order_and_0_360(self):
        lat = np.array([10.0, 0.0, -10.0])
        lon = np.arange(0, 360, 10.0)
        v = np.zeros((3, 36), np.float32)
        v[0, 9] = 7  # 10N, 90E
        g = seamap.Grid(v, lat, lon)
        self.assertEqual(g.at(np.array([90.0]), np.array([10.0]))[0], 7)
        self.assertEqual(g.at(np.array([-90.0]), np.array([10.0]))[0], 0)  # 270E
        self.assertTrue(np.isnan(g.at(np.array([0.0]), np.array([40.0]))[0]))  # outside the grid

    def test_edge_found_where_warm_meets_cold(self):
        lat, lon = world(0.1)
        lat, lon = lat[(lat > 0) & (lat < 3)], lon[(lon > 70) & (lon < 73)]
        t = np.where(lon[None, :] < 71.5, 24.0, 27.0) * np.ones((len(lat), 1))
        e = seamap.edges(t.astype(np.float32), lat, 0.1, 0.1)
        cols = np.where(e[len(lat) // 2])[0]
        self.assertTrue(len(cols) > 0)
        self.assertTrue(all(abs(lon[c] - 71.5) < 0.25 for c in cols))
        flat = seamap.edges(np.full((len(lat), len(lon)), 26.0, np.float32), lat, 0.1, 0.1)
        self.assertFalse(flat[2:-2, 2:-2].any())

    def test_depth_lines(self):
        d = np.array([[-5, 5, 15, 15, 60]], dtype=np.float32)  # land, then deeper to the east
        self.assertEqual(list(seamap.depth_class(d)[0]), [-1, 0, 1, 1, 3])
        rgba = seamap.depth_lines(d)
        self.assertEqual(rgba[0, 0, 3], 0)  # no line at the coast
        self.assertGreater(rgba[0, 1, 3], 0)  # 10 m line
        self.assertEqual(rgba[0, 2, 3], 0)  # same depth band
        self.assertGreater(rgba[0, 3, 3], 0)  # 20 and 50 m


class Layers(unittest.TestCase):
    def test_seatemp_pack(self):
        lat, lon = world(1.0)
        t = (28 - np.abs(lat)[:, None] / 3 + 0 * lon[None, :]).astype(np.float32)
        t[:, (lon > 0) & (lon < 30)] = np.nan  # "land"
        data = seamap.build_seatemp(t, lat, lon, dt.datetime(2026, 12, 5, 12, tzinfo=dt.timezone.utc), max_zoom=1)
        header, tiles = maptiles.unpack(data)
        self.assertEqual(header["layer"], "seatemp")
        self.assertEqual(header["time"], "2026-12-05T12:00Z")
        self.assertIn("Copernicus", header["credit"])
        self.assertEqual(len([k for k in tiles if k.startswith("1/")]), 4)
        img = Image.open(io.BytesIO(tiles["0/0/0"]))
        self.assertEqual(img.size, (256, 256))

    def test_depth_keeps_only_tiles_with_shelf(self):
        lat, lon = world(0.25)
        z = np.full((len(lat), len(lon)), -4000.0, np.float32)  # deep ocean everywhere
        shelf = (lat[:, None] > 8) & (lat[:, None] < 12) & (lon[None, :] > 74) & (lon[None, :] < 78)
        z[shelf] = (-(lon[None, :] - 74) * 100 * np.ones((len(lat), 1)))[shelf]  # 0 to -400 m eastwards
        z[(lat[:, None] > 8) & (lat[:, None] < 12) & (lon[None, :] >= 78) & (lon[None, :] < 80)] = 50  # land
        data = seamap.build_depth(z, lat, lon, max_zoom=3)
        header, tiles = maptiles.unpack(data)
        self.assertEqual(header["layer"], "depth")
        self.assertIn("Not for navigation", header["credit"])
        self.assertTrue(any(k.startswith("3/") for k in tiles))
        self.assertTrue(all(seamap.tile_box(*map(int, k.split("/")))[1] < 80 for k in tiles))
        self.assertLess(len(tiles), 12)  # only tiles near the shelf


if __name__ == "__main__":
    unittest.main()


class DownloadEtopoTest(unittest.TestCase):
    def test_falls_back_to_plain_file_link(self):
        import tempfile
        from unittest import mock
        from wbwx import seamap

        calls = []

        def fake(u, dest):
            calls.append(u)
            if "thredds" in u:
                raise OSError("503")
            Path(dest).write_bytes(b"ok")

        with tempfile.TemporaryDirectory() as d, mock.patch("urllib.request.urlretrieve", fake):
            dest = Path(d) / "etopo.nc"
            seamap.download_etopo("https://x/thredds/a.nc", dest, tries=1)
            self.assertEqual(dest.read_bytes(), b"ok")
        self.assertEqual(calls, ["https://x/thredds/a.nc", seamap.ETOPO_MIRROR])
