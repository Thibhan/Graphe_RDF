import json
import time
import requests

ENDPOINT = "https://query.wikidata.org/sparql"

HEADERS = {
    "User-Agent": "GrapheRDF-StudentProject/1.0 (contact: you@example.com)",
    "Accept": "application/sparql-results+json",
}

def wdqs(query: str, retries: int = 3, sleep_s: float = 1.0):
    last_exc = None
    for attempt in range(retries):
        try:
            r = requests.get(ENDPOINT, params={"query": query}, headers=HEADERS, timeout=60)
            if r.status_code == 200:
                return r.json()
            # WDQS peut throttler, on attend un peu
            time.sleep(sleep_s * (attempt + 1))
        except Exception as e:
            last_exc = e
            time.sleep(sleep_s * (attempt + 1))
    if last_exc:
        raise last_exc
    raise RuntimeError(f"WDQS failed, last status={r.status_code}, body={r.text[:200]}")

def extract_labels(result_json, var_name="itemLabel"):
    out = []
    for b in result_json["results"]["bindings"]:
        if var_name in b:
            out.append(b[var_name]["value"])
    return out

def write_jsonl_patterns(path, labels, label_type):
    with open(path, "a", encoding="utf-8") as f:
        for name in labels:
            name = name.strip()
            if not name:
                continue
            f.write(json.dumps({"label": label_type, "pattern": name}, ensure_ascii=False) + "\n")

def main():
    # Écrase le fichier à chaque run
    open("patterns.jsonl", "w", encoding="utf-8").close()

    q_cities_fr = """
    SELECT DISTINCT ?itemLabel WHERE {
      ?item wdt:P31/wdt:P279* wd:Q515 ;
            wdt:P17 wd:Q142 .
      SERVICE wikibase:label { bd:serviceParam wikibase:language "fr". }
    }
    LIMIT 500
    """
    cities = extract_labels(wdqs(q_cities_fr))
    write_jsonl_patterns("patterns.jsonl", cities, "LOC")

    q_museums_fr = """
    SELECT DISTINCT ?itemLabel WHERE {
      ?item wdt:P31/wdt:P279* wd:Q33506 ;
            wdt:P17 wd:Q142 .
      SERVICE wikibase:label { bd:serviceParam wikibase:language "fr". }
    }
    LIMIT 500
    """
    museums = extract_labels(wdqs(q_museums_fr))
    write_jsonl_patterns("patterns.jsonl", museums, "LOC")

    q_research_fr = """
    SELECT DISTINCT ?itemLabel WHERE {
      ?item wdt:P31/wdt:P279* wd:Q31855 ;
            wdt:P17 wd:Q142 .
      SERVICE wikibase:label { bd:serviceParam wikibase:language "fr". }
    }
    LIMIT 500
    """
    orgs = extract_labels(wdqs(q_research_fr))
    write_jsonl_patterns("patterns.jsonl", orgs, "ORG")

    print("OK: patterns.jsonl généré.")
    print(f" - LOC (villes): {len(cities)}")
    print(f" - LOC (musées): {len(museums)}")
    print(f" - ORG (instituts recherche): {len(orgs)}")

if __name__ == "__main__":
    main()
