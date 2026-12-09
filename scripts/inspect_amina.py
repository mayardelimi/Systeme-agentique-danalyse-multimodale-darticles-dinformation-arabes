"""Regarde la structure d'AMINA SANS tout télécharger (le dataset fait 7,6 Go).

Usage (racine du projet, venv actif) :
    python scripts/inspect_amina.py

Affiche les fichiers des dossiers ElSharq, ElRai et Youm7 avec leur taille, puis télécharge le
PLUS PETIT fichier CSV de chacun et montre ses colonnes, les valeurs de catégorie et quelques
liens d'images. Envoie-moi la sortie.
"""
import sys

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

REPO = "MohamedZayton/AMINA"
FOLDERS = ["ElSharq", "ElRai", "Youm7"]
MAX_MB = 150  # on ne télécharge pas un fichier plus gros que ça


def main():
    api = HfApi()
    for folder in FOLDERS:
        print("=" * 70)
        print(folder)
        try:
            files = [f for f in api.list_repo_tree(REPO, path_in_repo=folder, repo_type="dataset")
                     if hasattr(f, "size")]
        except Exception as e:  # noqa: BLE001
            print(f"  impossible de lister : {e}")
            continue
        for f in sorted(files, key=lambda x: x.size or 0)[:12]:
            print(f"  {f.path:45s} {(f.size or 0) / 1e6:8.1f} Mo")
        csvs = [f for f in files if f.path.lower().endswith(".csv") and (f.size or 0) <= MAX_MB * 1e6]
        if not csvs:
            print(f"  aucun CSV de moins de {MAX_MB} Mo")
            continue
        small = min(csvs, key=lambda x: x.size or 0)
        print(f"\n  -> lecture de {small.path}")
        path = hf_hub_download(REPO, small.path, repo_type="dataset")
        df = pd.read_csv(path, nrows=2000, on_bad_lines="skip")
        print("  colonnes :", list(df.columns))
        for col in df.columns:
            if col.lower() in ("class", "inner class", "category", "article_class", "atrical_class"):
                print(f"  {col} :", df[col].value_counts().head(15).to_dict())
            if "image" in col.lower() and "caption" not in col.lower():
                print(f"  {col} (exemples) :", df[col].dropna().head(3).tolist())
        print("  titres (exemples) :", df["Title"].dropna().head(3).tolist() if "Title" in df else "?")
    return 0


if __name__ == "__main__":
    sys.exit(main())
