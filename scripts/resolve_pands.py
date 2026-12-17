import json
import re
import time
import urllib.parse
import urllib.request

LOCATIESERVER = "https://api.pdok.nl/bzk/locatieserver/search/v3_1"
BAG_OGC = "https://api.pdok.nl/kadaster/bag/ogc/v2"
HEADERS = {"User-Agent": "breda-3d-map/1.0"}

INPUT_FILE = "turf.json"
OUTPUT_FILE = "turf_pands.json"


def get_json(url: str) -> dict:
	req = urllib.request.Request(url, headers=HEADERS)
	with urllib.request.urlopen(req, timeout=30) as resp:
		return json.loads(resp.read().decode("utf-8"))


def extract_ids(value) -> list[str]:
	return list(dict.fromkeys(re.findall(r"\b\d{16}\b", json.dumps(value))))


def resolve_pand_ids_for_address(query: str) -> list[str]:
	# 1. Find the address
	url = f"{LOCATIESERVER}/free?" + urllib.parse.urlencode({
		"q": query,
		"rows": 5,
	})

	result = get_json(url)
	docs = result.get("response", {}).get("docs", [])

	if not docs:
		print("  No address found:", query)
		return []

	doc = next((d for d in docs if d.get("type") == "adres"), docs[0])
	print("  Address matched:", doc.get("weergavenaam", "unknown"))

	vbo_id = doc.get("adresseerbaarobject_id")
	if not vbo_id:
		print("  No BAG address-object ID")
		return []

	# 2. Find the BAG verblijfsobject
	url = f"{BAG_OGC}/collections/verblijfsobject/items?" + urllib.parse.urlencode({
		"filter": f"identificatie = '{vbo_id}'",
		"filter-lang": "cql2-text",
		"f": "json",
	})

	data = get_json(url)
	features = data.get("features", [])
	print("  BAG verblijfsobject matches:", len(features))

	# 3. Follow the pand.href links to the actual building records
	pand_ids: list[str] = []

	for feature in features:
		props = feature.get("properties") or {}
		pand_urls = props.get("pand.href", [])

		if isinstance(pand_urls, str):
			pand_urls = [pand_urls]

		for pand_url in pand_urls:
			pand_data = get_json(pand_url)
			pand_props = pand_data.get("properties") or {}
			pand_id = pand_props.get("identificatie")

			if pand_id:
				pand_ids.append(str(pand_id))

	pand_ids = list(dict.fromkeys(pand_ids))
	print("  Resolved pand IDs:", pand_ids)
	return pand_ids


def main() -> None:
	with open(INPUT_FILE, "r", encoding="utf-8") as f:
		data = json.load(f)

	venues = data.get("venues", [])
	for venue in venues:
		name = venue.get("name", "<unnamed>")
		address = venue.get("address", "")
		print("Resolving:", name)
		venue["pand_ids"] = resolve_pand_ids_for_address(address) if address else []

		for legacy_key in ("ll", "local", "top"):
			venue.pop(legacy_key, None)

		print("  Found:", venue["pand_ids"])
		time.sleep(0.05)

	with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
		json.dump(data, f, indent=2, ensure_ascii=False)

	print(f"\nFinished! Saved {OUTPUT_FILE}")


if __name__ == "__main__":
	main()