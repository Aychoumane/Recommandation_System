
import pandas as pd

from data_checker import filter_valid_categories
from image_processing import (
    load_image_model,
    extract_dataset_embeddings,
    save_image_embeddings
)

# Charger le dataset
df = pd.read_csv("data/chanel_dataset_part2.csv")

print("Dataset initial :", df.shape)

# Garder les catégories ayant au moins 20 produits
df = filter_valid_categories(df, min_products=20)

print("Dataset après filtrage :", df.shape)

# Charger MobileNetV2
feature_model = load_image_model(
    "models/MobileNetV2_Chanel_Final.keras"
)

# Extraction des embeddings des images
image_embeddings, valid_indices = extract_dataset_embeddings(
    df,
    feature_model
)

# Sauvegarde des embeddings
save_image_embeddings(
    image_embeddings,
    valid_indices,
    output_dir="embeddings"
)

# On vérifie les résultats
print("\nDimensions des embeddings :", image_embeddings.shape)
print("Nombre d'images traitées :", len(valid_indices))
