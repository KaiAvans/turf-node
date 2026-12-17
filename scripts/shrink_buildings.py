import gzip
import json

BUILDINGS_IN = "../export/buildings.json"
TURF_IN = "../export/turf/turf.json"
BUILDINGS_OUT = "../export/buildings2.json"
WRITE_GZIP = False  # set True if you also want export/buildings.json.gz


def main() -> None:
	with open(TURF_IN, "r", encoding="utf-8") as f:
		turf_data = json.load(f)

	needed_pand_ids: set[str] = set()
	for venue in turf_data.get("venues", []):
		for pid in venue.get("pand_ids", []) or []:
			needed_pand_ids.add(str(pid))

	with open(BUILDINGS_IN, "r", encoding="utf-8") as f:
		doc = json.load(f)

	all_buildings = doc.get("buildings", [])
	filtered = [
		bld for bld in all_buildings
		if bld.get("pand_id") is not None and str(bld["pand_id"]) in needed_pand_ids
	]

	out_doc = dict(doc)
	out_doc["buildings"] = filtered

	raw = json.dumps(out_doc, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
	with open(BUILDINGS_OUT, "wb") as f:
		f.write(raw)

	if WRITE_GZIP:
		with gzip.open(BUILDINGS_OUT + ".gz", "wb", compresslevel=9) as gz:
			gz.write(raw)

	print(f"Kept {len(filtered)} of {len(all_buildings)} buildings -> {len(raw) / 1024:.1f} KB")


if __name__ == "__main__":
	main()