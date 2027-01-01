"""Offline tests using synthetic data only. Run with uv run python -m unittest discover -s tests."""
import sys
import unittest
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
rep = import_module("13_bloomberg_replication")
bgn = rep.bgn


def synthetic_request(blp, session, symbols, fields, *, history):
    dates = pd.bdate_range("1999-01-01", "2026-12-31")
    for ticker in symbols:
        swap = ticker in bgn.TN.values()
        if not history:
            yield ticker, {"PRICING_SOURCE": "BGN", "FWD_SCALE": 2 if ticker.startswith("JPY") else 4}
        elif swap:
            yield ticker, [{"date": dates[0], "PX_LAST": 1.0}, {"date": dates[2], "PX_LAST": 2.0}]
        else:
            yield ticker, [{"date": day, "PX_LAST": 2.0} for day in dates]


class BloombergTests(unittest.TestCase):
    def test_snapshot_round_trip(self):
        with TemporaryDirectory() as tmp, patch.object(bgn, "request", synthetic_request):
            folder = Path(tmp) / "snapshot"
            sdk = Mock()
            sdk.version.return_value = "synthetic"
            bgn.collect(sdk, None, folder)
            prices, carry = rep.inputs(folder)
            self.assertEqual(prices.shape, (7305, 7))
            self.assertEqual(prices["JPYUSD"].iloc[0], 0.5)
            self.assertTrue(carry.iloc[0].isna().all())
            self.assertAlmostEqual(carry["AUDUSD"].iloc[1], 2 / 2.0001 - 1)
            self.assertAlmostEqual(carry["CADUSD"].iloc[1], 2.0001 / 2 - 1)
            np.testing.assert_allclose(carry["JPYUSD"].iloc[1:4], [0.005, 0.005, 0.01])
            with self.assertRaises(FileExistsError):
                bgn.collect(sdk, None, folder)
            (folder / "reference.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "checksum"):
                rep.inputs(folder)

    def test_private_output_guard(self):
        with self.assertRaisesRegex(ValueError, "outside"):
            bgn.collect(None, None, bgn.ROOT / "data")

    def test_gap_is_paired_and_antisymmetric(self):
        rng = np.random.default_rng(123)
        a = rng.normal(0, 0.01, 252)
        b = a + rng.normal(0.0001, 0.002, 252)
        daily = pd.DataFrame({
            f"{label}_{fee:g}": series
            for fee in rep.strategy.FEES
            for label, series in (("filter", a), ("always", b))
        })
        daily["filter_1"], daily["always_1"] = b, a
        with patch.object(rep.bootstrap, "N_BOOT", 100):
            table = rep.table3(daily)
        self.assertAlmostEqual(table.gap[0], rep.strategy.sharpe_ann(a) - rep.strategy.sharpe_ann(b))
        self.assertAlmostEqual(table.ci_low[0], -table.ci_high[1])
        self.assertAlmostEqual(table.ci_high[0], -table.ci_low[1])
        self.assertEqual(table.p_two_sided[0], table.p_two_sided[1])
        with self.assertRaisesRegex(ValueError, "ordered"):
            rep.table3(daily.iloc[::-1])
