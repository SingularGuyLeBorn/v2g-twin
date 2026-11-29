"""数据模式、范围与溯源门禁测试。"""

import csv
import shutil
import tempfile
import unittest
from pathlib import Path

from v2g.core.data_check import DataError, validate_data

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _read(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), [row for row in reader]


def _write(path, fields, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class TestDataCheck(unittest.TestCase):
    def test_valid_data_passes(self):
        """验证：valid data passes。"""
        result = validate_data()
        self.assertEqual(result["files"], 3)
        self.assertEqual(result["columns"], 17)
        self.assertEqual(sum(result["status_counts"].values()), 17)

    def _copy_data(self, tmp):
        dst = Path(tmp) / "data"
        shutil.copytree(DATA_DIR, dst)
        return dst

    def test_missing_provenance_fails(self):
        """验证：missing provenance fails。"""
        with tempfile.TemporaryDirectory() as tmp:
            data = self._copy_data(tmp)
            fields, rows = _read(data / "sources.csv")
            rows = [
                row for row in rows
                if not (row["file"] == "day.csv" and row["column"] == "temp_c")
            ]
            _write(data / "sources.csv", fields, rows)
            with self.assertRaises(DataError):
                validate_data(data)

    def test_out_of_range_fails(self):
        """验证：out of range fails。"""
        with tempfile.TemporaryDirectory() as tmp:
            data = self._copy_data(tmp)
            fields, rows = _read(data / "day.csv")
            rows[0]["load_mult"] = "0.95"
            _write(data / "day.csv", fields, rows)
            with self.assertRaises(DataError):
                validate_data(data)

    def test_missing_column_fails(self):
        """验证：missing column fails。"""
        with tempfile.TemporaryDirectory() as tmp:
            data = self._copy_data(tmp)
            fields, rows = _read(data / "day.csv")
            fields = [field for field in fields if field != "temp_c"]
            rows = [{k: v for k, v in row.items() if k != "temp_c"} for row in rows]
            _write(data / "day.csv", fields, rows)
            with self.assertRaises(DataError):
                validate_data(data)

    def test_day_step_order_fails(self):
        """验证：day step order fails。"""
        with tempfile.TemporaryDirectory() as tmp:
            data = self._copy_data(tmp)
            fields, rows = _read(data / "day.csv")
            rows[0], rows[1] = rows[1], rows[0]
            _write(data / "day.csv", fields, rows)
            with self.assertRaises(DataError):
                validate_data(data)

    def test_day_hour_mismatch_fails(self):
        """验证：day hour mismatch fails。"""
        with tempfile.TemporaryDirectory() as tmp:
            data = self._copy_data(tmp)
            fields, rows = _read(data / "day.csv")
            rows[95]["hour"] = "5.75"
            _write(data / "day.csv", fields, rows)
            with self.assertRaises(DataError):
                validate_data(data)

    def test_critical_column_statuses(self):
        """验证：critical column statuses。"""
        _, rows = _read(DATA_DIR / "sources.csv")
        status = {(r["file"], r["column"]): r["status"] for r in rows}
        self.assertEqual(status[("bus.csv", "p_kw")], "public")
        self.assertEqual(status[("branch.csv", "rate_mva")], "scenario")
        self.assertEqual(status[("day.csv", "temp_c")], "public")
        self.assertEqual(status[("day.csv", "pv_kw")], "scenario")
        self.assertEqual(status[("day.csv", "price_buy")], "scenario")

    def test_bad_status_fails(self):
        """验证：bad status fails。"""
        with tempfile.TemporaryDirectory() as tmp:
            data = self._copy_data(tmp)
            fields, rows = _read(data / "sources.csv")
            rows[0]["status"] = "measured"
            _write(data / "sources.csv", fields, rows)
            with self.assertRaises(DataError):
                validate_data(data)

    def test_extra_provenance_fails(self):
        """验证：extra provenance fails。"""
        with tempfile.TemporaryDirectory() as tmp:
            data = self._copy_data(tmp)
            fields, rows = _read(data / "sources.csv")
            rows.append({
                "file": "day.csv",
                "column": "foo",
                "status": "scenario",
                "source": "test",
                "transform": "test",
            })
            _write(data / "sources.csv", fields, rows)
            with self.assertRaises(DataError):
                validate_data(data)


if __name__ == "__main__":
    unittest.main()
