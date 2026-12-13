
from pathlib import Path
import os
import pandas as pd
import requests


# --------------------------------------------------
# Vérification de l'existence d'un fichier
# --------------------------------------------------

def check_file(file_path):
    """
    Vérifie si un fichier existe.
    Retourne True si présent, False sinon.
    """
    path = Path(file_path)

    if path.exists() and path.is_file():
        print(f"OK : {file_path}")
        return True

    print(f"MANQUANT : {file_path}")
    return False


# --------------------------------------------------
# Vérification des images du dataset
# --------------------------------------------------

def check_images(df, image_column="image_path"):
    """
    Vérifie la présence des images référencées
    dans le DataFrame.
    """

    df = df.copy()

    df["image_exists"] = df[image_column].apply(
        lambda path: Path(path).is_file()
        if pd.notna(path) else False
    )

    total = len(df)
    available = int(df["image_exists"].sum())
    missing = total - available

    print("\n--- Vérification des images ---")
    print(f"Nombre total de produits : {total}")
    print(f"Images disponibles : {available}")
    print(f"Images manquantes : {missing}")

    return df


# --------------------------------------------------
# Téléchargement des images manquantes
# --------------------------------------------------

def download_missing_images(
    df,
    image_column="image_path",
    url_column="imageurl",
    output_dir="chanel_images"
):
    """
    Télécharge uniquement les images absentes.
    Conserve les images déjà présentes.
    """

    df = df.copy()
    os.makedirs(output_dir, exist_ok=True)

    def download_one(row):

        image_path = row[image_column]
        image_url = row[url_column]

        if pd.isna(image_url):
            return None

        # Construire un chemin si celui-ci est absent
        if pd.isna(image_path) or not str(image_path).strip():
            image_path = str(
                Path(output_dir) / f"image_{row.name}.jpg"
            )

        image_path = Path(image_path)
        image_path.parent.mkdir(parents=True, exist_ok=True)

        # Ne pas retélécharger une image existante
        if image_path.is_file():
            return str(image_path)

        try:
            response = requests.get(
                image_url,
                timeout=20
            )
            response.raise_for_status()

            # Vérifier que le contenu reçu est bien une image
            content_type = response.headers.get("Content-Type", "")
            if not content_type.startswith("image/"):
                print(f"Fichier non-image : {image_url}")
                return None

            image_path.write_bytes(response.content)

            return str(image_path)

        except requests.RequestException as e:
            print(f"Erreur produit {row.get('product_id', row.name)} : {e}")
            return None

    df[image_column] = df.apply(download_one, axis=1)

    print("\nTéléchargement terminé.")

    return df


def filter_valid_categories(df, min_products=20):
    """
    Conserve uniquement les catégories contenant au moins
    min_products produits.
    """
    category_counts = df["category2_code"].value_counts()

    valid_categories = category_counts[
        category_counts >= min_products
    ].index

    df_filtered = df[
        df["category2_code"].isin(valid_categories)
    ].copy()

    print("Filtrage des catégories terminé.")
    print(f"Nombre de catégories conservées : {len(valid_categories)}")
    print(f"Nombre de produits conservés : {len(df_filtered)}")

    return df_filtered