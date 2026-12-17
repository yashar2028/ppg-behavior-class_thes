"""Prepare LifeSnaps (Zenodo 7229547, CC BY 4.0): one pass over mongo_rais_anonymized/fitbit.bson (9.7 GB).

Writes to Data/prepared/lifesnaps/:
  heart_rate.parquet   id, datetime_local, bpm, confidence           (Fitbit intraday heart rate)
  steps.parquet        id, datetime_local, steps                      (if present)
  <type>.jsonl         one JSON object per record for the other kept types (sleep, exercise, resting_heart_rate, ...)
  types.json           record count per type and one example per type (all types, also those not kept)
Times are local times as delivered by Fitbit (paper: local time). Nothing is executed from the file: BSON is plain data.
"""
import json
import os
import sys
from collections import Counter

import bson
import pyarrow as pa
import pyarrow.parquet as pq

SRC = r"E:\Thesis\THD Docs\Data\raw\lifesnaps\rais_anonymized\mongo_rais_anonymized\fitbit.bson"
OUT = r"E:\Thesis\THD Docs\Data\prepared\lifesnaps"
SKIP = {"calories", "distance", "estimated_oxygen_variation"}   # large and not needed
BATCH = 500_000


class Sink:
    def __init__(self, path, schema):
        self.path, self.schema, self.rows, self.writer = path, schema, {k: [] for k in schema.names}, None

    def add(self, **kw):
        for k in self.schema.names: self.rows[k].append(kw[k])
        if len(self.rows[self.schema.names[0]]) >= BATCH: self.flush()

    def flush(self):
        if not self.rows[self.schema.names[0]]: return
        t = pa.table(self.rows, schema=self.schema)
        if self.writer is None: self.writer = pq.ParquetWriter(self.path, self.schema)
        self.writer.write_table(t); self.rows = {k: [] for k in self.schema.names}

    def close(self):
        self.flush()
        if self.writer: self.writer.close()


def main():
    os.makedirs(OUT, exist_ok=True)
    hr = Sink(os.path.join(OUT, "heart_rate.parquet"), pa.schema([("id", pa.string()), ("datetime_local", pa.string()), ("bpm", pa.float32()), ("confidence", pa.int8())]))
    st = Sink(os.path.join(OUT, "steps.parquet"), pa.schema([("id", pa.string()), ("datetime_local", pa.string()), ("steps", pa.float32())]))
    counts, examples, files = Counter(), {}, {}
    with open(SRC, "rb") as f:
        for i, doc in enumerate(bson.decode_file_iter(f)):
            t = doc.get("type"); uid = str(doc.get("id")); d = doc.get("data", {})
            counts[t] += 1
            if t not in examples: examples[t] = json.loads(json.dumps({k: v for k, v in doc.items() if k != "_id"}, default=str))
            if t == "heart_rate":
                v = d.get("value", {})
                hr.add(id=uid, datetime_local=d.get("dateTime"), bpm=float(v.get("bpm", "nan")), confidence=int(v.get("confidence", -1)))
            elif t == "steps":
                st.add(id=uid, datetime_local=d.get("dateTime"), steps=float(d.get("value", "nan")))
            elif t not in SKIP:
                if t not in files: files[t] = open(os.path.join(OUT, f"{t}.jsonl"), "w", encoding="utf8")
                files[t].write(json.dumps({"id": uid, "data": d}, default=str) + "\n")
            if i % 5_000_000 == 0: print(i, dict(counts.most_common(4)), file=sys.stderr, flush=True)
    hr.close(); st.close()
    for fh in files.values(): fh.close()
    with open(os.path.join(OUT, "types.json"), "w", encoding="utf8") as fh:
        json.dump({"counts": dict(counts.most_common()), "examples": examples}, fh, indent=1, default=str)
    print("done", sum(counts.values()), "records;", dict(counts.most_common()))


if __name__ == "__main__":
    main()
