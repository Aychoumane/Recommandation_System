# Code principal 
from pathlib import Path
import pandas as pd
import streamlit as st

from data_checker import (
    check_file,
    check_images,
    download_missing_images,
    filter_valid_categories
)

from image_processing import (
    load_image_model,
    extract_dataset_embeddings,
    save_image_embeddings,
    load_image_embeddings
)

from recommandation import (
    recommend_by_text,
    recommend_by_image
)

# project_dir = Path(".")
project_dir = Path(__file__).resolve().parent

dataset_path = project_dir / "data/chanel_dataset_part2.csv"
image_model_path = project_dir / "models/MobileNetV2_Chanel_Final.keras"
text_model_path = project_dir / "models/Word2Vec.model"

embedding_dir = project_dir / "embeddings"


text_embeddings_path = project_dir / "embeddings/text_embeddings.npy"
image_embeddings_path = project_dir / "embeddings/image_embeddings.npy"
image_indices_path = project_dir / "embeddings/image_indices.csv"


st.set_page_config(
    page_title="Chanel | Product Finder",
    page_icon="👜",
    layout="wide"
)


# --------------------------------------------------
# Vérification des fichiers du projet
# --------------------------------------------------

files_to_check = [
    dataset_path,
    image_model_path,
    text_model_path
]

print("=== Vérification des fichiers ===")

all_files_ok = all(
    check_file(file) for file in files_to_check
)


# --------------------------------------------------
# Chargement du dataset
# --------------------------------------------------

if not check_file("data/chanel_dataset_part2.csv"):
    raise FileNotFoundError("Dataset introuvable.")

df = pd.read_csv("data/chanel_dataset_part2.csv")


# --------------------------------------------------
# Vérification des images
# --------------------------------------------------

df = check_images(df)


# --------------------------------------------------
# Téléchargement des images manquantes
# --------------------------------------------------

if df["image_exists"].sum() < len(df):

    df = download_missing_images(df)

    df.to_csv(
        "data/chanel_dataset_part2.csv",
        index=False
    )


# Vérification finale
df = check_images(df)

print("\nPréparation des données terminée.")



# Charger le dataset
df = pd.read_csv("data/chanel_dataset_part2.csv")

# Appliquer le même filtrage que pendant l'entraînement
df = filter_valid_categories(df, min_products=20)

# Charger MobileNetV2
feature_model = load_image_model(
    "models/MobileNetV2_Chanel_Final.keras"
)

# On récupère les descripteurs
image_embeddings, valid_indices = load_image_embeddings(
    embedding_path="embeddings/image_embeddings.npy",
    indices_path="embeddings/image_indices.csv"
)

print("Embeddings chargés :", image_embeddings.shape)


# Extraire les descripteurs
# image_embeddings, valid_indices = extract_dataset_embeddings(
#     df,
#     feature_model
# )

# Sauvegarder
# save_image_embeddings(
#     image_embeddings,
#     valid_indices,
#     output_dir=embedding_dir
# )

print("\n=== Résultat de l'extraction ===")

print("Nombre de produits filtrés :", len(df))
print("Nombre d'images traitées :", len(valid_indices))
print("Dimensions des embeddings :", image_embeddings.shape)

print("\nPréparation et extraction terminées.")

