"""
Générateur de patterns d'entités depuis Wikidata pour spaCy EntityRuler.
Supporte : villes, hôpitaux, universités, organisations de recherche et de santé.
"""

import json
import time
import os
import pickle
from datetime import datetime, timedelta
from typing import List, Dict, Set
import requests

ENDPOINT = "https://query.wikidata.org/sparql"

HEADERS = {
    "User-Agent": "GrapheRDF-StudentProject/1.0 (contact: you@example.com)",
    "Accept": "application/sparql-results+json",
}

CACHE_FILE = "wikidata_cache.pkl"
CACHE_DURATION = timedelta(days=7)  # Cache valable 7 jours

# ==================== CACHE ====================

def load_cache() -> Dict:
    """
    Charge le cache depuis le disque.
    Retourne un dictionnaire vide si le cache n'existe pas ou est expiré.
    """
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, "rb") as f:
                cache = pickle.load(f)
                if datetime.now() - cache["timestamp"] < CACHE_DURATION:
                    print(f"[INFO] Cache chargé ({len(cache['data'])} entrées)")
                    return cache["data"]
                else:
                    print("[INFO] Cache expiré, rechargement depuis Wikidata...")
        except Exception as e:
            print(f"[WARNING] Erreur lors du chargement du cache : {e}")
    return {}


def save_cache(data: Dict) -> None:
    """Sauvegarde le cache sur disque avec timestamp."""
    try:
        with open(CACHE_FILE, "wb") as f:
            pickle.dump({
                "timestamp": datetime.now(),
                "data": data
            }, f)
        print(f"[INFO] Cache sauvegardé ({len(data)} entrées)")
    except Exception as e:
        print(f"[WARNING] Erreur lors de la sauvegarde du cache : {e}")


# ==================== WDQS ====================

def wdqs(query: str, retries: int = 3, sleep_s: float = 1.0):
    """
    Exécute une requête SPARQL sur Wikidata Query Service.
    
    Args:
        query: Requête SPARQL
        retries: Nombre de tentatives en cas d'échec
        sleep_s: Temps d'attente entre les tentatives (en secondes)
        
    Returns:
        Résultats JSON de la requête
        
    Raises:
        RuntimeError: Si toutes les tentatives échouent
    """
    last_exc = None
    for attempt in range(retries):
        try:
            r = requests.get(ENDPOINT, params={"query": query}, headers=HEADERS, timeout=60)
            if r.status_code == 200:
                return r.json()
            elif r.status_code == 429:  # Too Many Requests
                wait_time = sleep_s * (attempt + 1) * 2
                print(f"[WARNING] Rate limit atteint, attente de {wait_time}s...")
                time.sleep(wait_time)
            else:
                print(f"[WARNING] Status code {r.status_code}, tentative {attempt + 1}/{retries}")
                time.sleep(sleep_s * (attempt + 1))
        except Exception as e:
            last_exc = e
            print(f"[WARNING] Erreur: {e}, tentative {attempt + 1}/{retries}")
            time.sleep(sleep_s * (attempt + 1))
    
    if last_exc:
        raise last_exc
    raise RuntimeError(f"WDQS failed after {retries} retries, last status={r.status_code}, body={r.text[:200]}")


def wdqs_cached(query_name: str, query_str: str):
    """
    Version cachée de wdqs() pour éviter de requêter Wikidata à chaque exécution.
    
    Args:
        query_name: Nom unique pour identifier la requête dans le cache
        query_str: Requête SPARQL
        
    Returns:
        Résultats JSON (depuis cache ou Wikidata)
    """
    cache = load_cache()
    
    if query_name in cache:
        print(f"[INFO] '{query_name}' chargé depuis le cache")
        return cache[query_name]
    
    print(f"[INFO] Exécution de '{query_name}' sur Wikidata...")
    result = wdqs(query_str)
    cache[query_name] = result
    save_cache(cache)
    return result


# ==================== EXTRACTION ====================

def extract_labels(result_json, var_name: str = "itemLabel") -> List[str]:
    """
    Extrait les labels depuis les résultats SPARQL JSON.
    
    Args:
        result_json: Résultats JSON de Wikidata
        var_name: Nom de la variable contenant le label
        
    Returns:
        Liste de labels (strings)
    """
    out = []
    for b in result_json["results"]["bindings"]:
        if var_name in b:
            label = b[var_name]["value"].strip()
            if label:  # Ignorer les labels vides
                out.append(label)
    return out


def extract_labels_and_aliases(result_json, varname: str = "itemLabel", alias_varname: str = "itemAltLabel") -> List[str]:
    """
    Extrait les labels principaux ET les alias depuis les résultats SPARQL.
    Utile pour capturer les variantes (ex: "OMS" et "Organisation mondiale de la santé").
    
    Args:
        result_json: Résultats JSON de Wikidata
        varname: Nom de la variable du label principal
        alias_varname: Nom de la variable des alias
        
    Returns:
        Liste de tous les labels et alias (dédupliqués)
    """
    out: Set[str] = set()
    for b in result_json["results"]["bindings"]:
        # Label principal
        if varname in b:
            label = b[varname]["value"].strip()
            if label:
                out.add(label)
        # Alias
        if alias_varname in b:
            alias = b[alias_varname]["value"].strip()
            if alias:
                out.add(alias)
    return list(out)


# ==================== ÉCRITURE ====================

def write_jsonl_patterns(path: str, labels: List[str], label_type: str) -> None:
    """
    Écrit les patterns au format JSONL pour spaCy EntityRuler.
    
    Args:
        path: Chemin du fichier patterns.jsonl
        labels: Liste de labels à ajouter
        label_type: Type d'entité (LOC, ORG, PER, etc.)
    """
    added = 0
    with open(path, "a", encoding="utf-8") as f:
        for name in labels:
            name = name.strip()
            if not name or len(name) < 2:  # Ignorer les labels trop courts
                continue
            f.write(json.dumps({"label": label_type, "pattern": name}, ensure_ascii=False) + "\n")
            added += 1
    print(f"  → {added} patterns ajoutés pour {label_type}")


def write_manual_patterns(path: str, patterns_dict: Dict[str, List[str]]) -> None:
    """
    Ajoute des patterns manuels (non présents dans Wikidata).
    
    Args:
        path: Chemin du fichier patterns.jsonl
        patterns_dict: Dictionnaire {label_type: [liste de patterns]}
    """
    print("[INFO] Ajout de patterns manuels...")
    for label_type, names in patterns_dict.items():
        write_jsonl_patterns(path, names, label_type)


# ==================== QUERIES WIKIDATA ====================

QUERIES = {
    # Villes françaises (avec filtre sur notabilité)
    "cities_fr": """
    SELECT DISTINCT ?itemLabel WHERE {
      ?item wdt:P31/wdt:P279* wd:Q515 ;
            wdt:P17 wd:Q142 ;
            wikibase:sitelinks ?sitelinks .
      FILTER(?sitelinks >= 2)
      SERVICE wikibase:label { bd:serviceParam wikibase:language "fr". }
    }
    LIMIT 1000
    """,
    
    # Hôpitaux français
    "hospitals_fr": """
    SELECT DISTINCT ?itemLabel WHERE {
      ?item wdt:P31/wdt:P279* wd:Q16917 ;
            wdt:P17 wd:Q142 .
      SERVICE wikibase:label { bd:serviceParam wikibase:language "fr". }
    }
    LIMIT 1000
    """,
    
    # Universités francophones
    "universities_franco": """
    SELECT DISTINCT ?itemLabel WHERE {
      ?item wdt:P31/wdt:P279* wd:Q3918 ;
            wdt:P37 wd:Q150 .
      SERVICE wikibase:label { bd:serviceParam wikibase:language "fr". }
    }
    LIMIT 500
    """,
    
    # Instituts de recherche français
    "research_fr": """
    SELECT DISTINCT ?itemLabel WHERE {
      ?item wdt:P31/wdt:P279* wd:Q31855 ;
            wdt:P17 wd:Q142 .
      SERVICE wikibase:label { bd:serviceParam wikibase:language "fr". }
    }
    LIMIT 500
    """,
    
    # Organisations de santé internationales (avec alias)
    "health_orgs": """
    SELECT DISTINCT ?itemLabel ?itemAltLabel WHERE {
      ?item wdt:P31/wdt:P279* wd:Q43229 .
      SERVICE wikibase:label { bd:serviceParam wikibase:language "fr". }
    }
    LIMIT 300
    """,
    
    # Régions françaises
    "regions_fr": """
    SELECT DISTINCT ?itemLabel WHERE {
      ?item wdt:P31 wd:Q36784 ;
            wdt:P17 wd:Q142 .
      SERVICE wikibase:label { bd:serviceParam wikibase:language "fr". }
    }
    """,
    
    # Départements français
    "departements_fr": """
    SELECT DISTINCT ?itemLabel WHERE {
      ?item wdt:P31 wd:Q6465 ;
            wdt:P17 wd:Q142 .
      SERVICE wikibase:label { bd:serviceParam wikibase:language "fr". }
    }
    """,
    
    # Pays africains
    "pays_afrique": """
    SELECT DISTINCT ?itemLabel WHERE {
      ?item wdt:P31 wd:Q6256 ;
            wdt:P30 wd:Q15 .
      SERVICE wikibase:label { bd:serviceParam wikibase:language "fr". }
    }
    """,
}


# Patterns manuels pour les entités courantes non dans Wikidata
MANUAL_PATTERNS = {
    "ORG": [
        "Agence régionale de santé",
        "ARS",
        "Centre hospitalier universitaire",
        "CHU",
        "Caisse primaire d'assurance maladie",
        "CPAM",
        "Ordre des médecins",
        "Assurance maladie",
        "Sécurité sociale",
        "Haute Autorité de santé",
        "HAS",
    ],
    "LOC": [
        "Île-de-France",
        "Provence-Alpes-Côte d'Azur",
        "Nouvelle-Aquitaine",
        "Occitanie",
        "Grand Est",
        "Hauts-de-France",
        "Pays de la Loire",
        "Bretagne",
        "Centre-Val de Loire",
        "Bourgogne-Franche-Comté",
        "Normandie",
        "Corse",
    ],
}


# ==================== MAIN ====================

def main():
    """
    Fonction principale : génère le fichier patterns.jsonl avec :
    - Entités depuis Wikidata (villes, hôpitaux, universités, etc.)
    - Patterns manuels pour entités courantes
    """
    print("=== Générateur de patterns Wikidata pour spaCy EntityRuler ===\n")
    
    # Écrase le fichier à chaque run
    output_file = "patterns.jsonl"
    open(output_file, "w", encoding="utf-8").close()
    print(f"[INFO] Fichier '{output_file}' initialisé\n")
    
    stats = {}
    
    # Exécuter toutes les queries Wikidata
    for query_name, query_str in QUERIES.items():
        print(f"[{query_name}]")
        try:
            result = wdqs_cached(query_name, query_str)
            
            # Extraire labels (avec alias si disponible)
            if "AltLabel" in query_str:
                labels = extract_labels_and_aliases(result)
            else:
                labels = extract_labels(result)
            
            # Déterminer le type d'entité
            if any(x in query_name for x in ["cities", "hospitals", "regions", "departements", "pays"]):
                label_type = "LOC"
            else:
                label_type = "ORG"
            
            write_jsonl_patterns(output_file, labels, label_type)
            stats[query_name] = len(labels)
            
        except Exception as e:
            print(f"  ❌ Erreur : {e}")
            stats[query_name] = 0
        
        print()  # Ligne vide
    
    # Ajouter les patterns manuels
    write_manual_patterns(output_file, MANUAL_PATTERNS)
    for label_type, patterns in MANUAL_PATTERNS.items():
        stats[f"manual_{label_type}"] = len(patterns)
    
    # Afficher les statistiques
    print("\n=== Résumé ===")
    print(f"✅ Fichier généré : {output_file}")
    total = sum(stats.values())
    print(f"📊 Total : {total} patterns")
    print("\nDétails :")
    for name, count in stats.items():
        print(f"  • {name}: {count}")


if __name__ == "__main__":
    main()
