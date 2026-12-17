"""Write a Kaggle submission (query_id,item_id_1..item_id_10) from a saved test run and validate it.

  python -m src.make_submission --run final --out submissions/studentID_final.csv
"""
import argparse
import csv

from .common import Data, log, write_submission


def validate(path, data):
    test_qids = [q["query_id"] for q in data.queries("test")]
    valid = set(data.item_ids)
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    assert reader.fieldnames == ["query_id"] + [f"item_id_{r}" for r in range(1, 11)]
    assert [r["query_id"] for r in rows] == test_qids
    for r in rows:
        items = [r[f"item_id_{k}"] for k in range(1, 11)]
        assert len(set(items)) == 10 and all(i in valid for i in items), r["query_id"]
    log(f"{path}: format OK ({len(rows)} rows)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    data = Data()
    write_submission(args.out, data, args.run)
    validate(args.out, data)


if __name__ == "__main__":
    main()
