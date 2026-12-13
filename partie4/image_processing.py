
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from PIL import Image, UnidentifiedImageError
from tensorflow.keras.models import Model
from sklearn.preprocessing import normalize


# --------------------------------------------------
# Chargement du modèle MobileNetV2
# --------------------------------------------------

def load_image_model(model_path):
    """
    Charge le modèle MobileNetV2 entraîné
    et construit un modèle d'extraction de caractéristiques.
    """

    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Modèle introuvable : {model_path}"
        )

    model = tf.keras.models.load_model(
        model_path,
        compile=False
    )

    # Initialiser le modèle si nécessaire
    _ = model(
        tf.zeros((1, 224, 224, 3)),
        training=False
    )

    # Afficher les dernières couches pour vérification
    print("Dernières couches du modèle :")
    for layer in model.layers[-5:]:
        print(layer.name, layer.output.shape)

    # La couche -3 correspond normalement à la représentation
    # Dense de 128 dimensions si le modèle suit notre architecture.
    feature_layer = model.layers[-3]

    feature_model = Model(
        inputs=model.inputs,
        outputs=feature_layer.output
    )

    print("Modèle MobileNetV2 chargé.")
    print("Dimension des descripteurs :",
          feature_model.output_shape[-1])

    return feature_model


# --------------------------------------------------
# Prétraitement d'une image
# --------------------------------------------------

def preprocess_image(image_path, target_size=(224, 224)):
    """
    Charge et prépare une image pour MobileNetV2.
    """

    image = Image.open(image_path).convert("RGB")
    image = image.resize(target_size)

    image_array = np.array(image, dtype=np.float32)

    # Normalisation entre -1 et 1
    image_array = image_array / 127.5 - 1.0

    return image_array


# --------------------------------------------------
# Extraction des descripteurs d'une image
# --------------------------------------------------

def extract_image_embedding(image_path, feature_model):
    """
    Extrait le vecteur de caractéristiques d'une image.
    """

    image_array = preprocess_image(image_path)

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    embedding = feature_model.predict(
        image_array,
        verbose=0
    )

    return embedding.flatten()


# --------------------------------------------------
# Extraction des descripteurs de tout le dataset
# --------------------------------------------------

def extract_dataset_embeddings(
    df,
    feature_model,
    image_column="image_path"
):
    """
    Extrait les caractéristiques de toutes les images
    disponibles dans le dataset.
    """

    embeddings = []
    valid_indices = []

    for index, row in df.iterrows():

        image_path = row[image_column]

        if pd.isna(image_path):
            continue

        try:
            embedding = extract_image_embedding(
                image_path,
                feature_model
            )

            embeddings.append(embedding)
            valid_indices.append(index)

        except (
            FileNotFoundError,
            UnidentifiedImageError,
            OSError,
            ValueError
        ) as e:

            print(
                f"Image ignorée (index {index}) : {e}"
            )

    if not embeddings:
        raise ValueError(
            "Aucune image valide n'a pu être traitée."
        )

    embeddings = np.array(
        embeddings,
        dtype=np.float32
    )

    # Normalisation L2 pour faciliter la similarité cosinus
    embeddings = normalize(embeddings)

    print("\nExtraction terminée.")
    print("Nombre d'images traitées :", len(embeddings))
    print("Dimension des embeddings :", embeddings.shape)

    return embeddings, valid_indices


# --------------------------------------------------
# Sauvegarde des descripteurs
# --------------------------------------------------

def save_image_embeddings(
    embeddings,
    valid_indices,
    output_dir="embeddings"
):
    """
    Sauvegarde les embeddings et les indices correspondants.
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    np.save(
        output_dir / "image_embeddings.npy",
        embeddings
    )

    pd.DataFrame({
        "dataset_index": valid_indices
    }).to_csv(
        output_dir / "image_indices.csv",
        index=False
    )

    print("Descripteurs visuels sauvegardés.")


# --------------------------------------------------
# Chargement des descripteurs sauvegardés
# --------------------------------------------------

def load_image_embeddings(
    embedding_path="embeddings/image_embeddings.npy",
    indices_path="embeddings/image_indices.csv"
):
    """
    Recharge les descripteurs déjà calculés.
    """

    embeddings = np.load(embedding_path)

    indices = pd.read_csv(indices_path)[
        "dataset_index"
    ].tolist()

    return embeddings, indices
