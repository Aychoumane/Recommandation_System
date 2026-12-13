
import numpy as np
import pandas as pd

from sklearn.metrics.pairwise import cosine_similarity

from text_processing import (
    text_to_embedding,
    normalize_embedding
)



# ==================================================
# Recommandation textuelle
# ==================================================

def recommend_by_text(
    query,
    df,
    word2vec_model,
    text_embeddings,
    top_n=5
):
    """
    Recherche les produits dont les titres sont
    les plus proches de la recherche utilisateur.
    """

    query_embedding = text_to_embedding(
        query,
        word2vec_model
    )

    query_embedding = normalize_embedding(query_embedding)

    if np.linalg.norm(query_embedding) == 0:
        print("Aucun mot de la recherche n'est connu du modèle.")
        return pd.DataFrame()

    similarities = cosine_similarity(
        query_embedding.reshape(1, -1),
        text_embeddings
    )[0]

    results = df.copy()

    results["similarity"] = similarities

    results = results.sort_values(
        by="similarity",
        ascending=False
    )

    return results.head(top_n)


# ==================================================
# Recommandation visuelle
# ==================================================

def recommend_by_image(
    query_image_embedding,
    df,
    image_embeddings,
    valid_indices,
    top_n=5
):
    """
    Recherche les produits visuellement similaires
    à une image de référence.
    """

    query_image_embedding = np.asarray(
        query_image_embedding,
        dtype=np.float32
    )

    query_norm = np.linalg.norm(query_image_embedding)

    if query_norm == 0:
        return pd.DataFrame()

    query_image_embedding = (
        query_image_embedding / query_norm
    )

    similarities = cosine_similarity(
        query_image_embedding.reshape(1, -1),
        image_embeddings
    )[0]

    results = df.loc[valid_indices].copy()

    results["similarity"] = similarities

    results = results.sort_values(
        by="similarity",
        ascending=False
    )

    return results.head(top_n)


# ==================================================
# Recommandation texte et image
# ==================================================


def recommend_combined(
    query,
    query_image_embedding,
    df,
    word2vec_model,
    text_embeddings,
    image_embeddings,
    valid_indices,
    text_weight=0.5,
    top_n=5
):
    # Vérifier les poids
    if not 0 <= text_weight <= 1:
        raise ValueError("Le poids du texte doit être compris entre 0 et 1.")

    image_weight = 1 - text_weight

    # Similarité textuelle
    text_vector = text_to_embedding(query, word2vec_model)
    text_vector = normalize_embedding(text_vector)

    if np.linalg.norm(text_vector) == 0:
        raise ValueError(
            "Aucun mot de la recherche n'est reconnu par Word2Vec."
        )

    if len(df) != len(text_embeddings):
        raise ValueError(
            "Le dataset et les embeddings textuels ne sont pas alignés."
        )

    text_similarities = cosine_similarity(
        text_vector.reshape(1, -1),
        text_embeddings
    )[0]

    # Similarité visuelle
    image_vector = np.asarray(
        query_image_embedding,
        dtype=np.float32
    ).reshape(1, -1)

    image_norm = np.linalg.norm(image_vector)

    if image_norm == 0:
        raise ValueError("L'embedding de l'image est vide.")

    image_vector = image_vector / image_norm

    image_similarities = cosine_similarity(
        image_vector,
        image_embeddings
    )[0]

    if len(image_similarities) != len(valid_indices):
        raise ValueError(
            "Les embeddings image et leurs indices ne sont pas alignés."
        )

    # résultats
    results = df.copy()

    results["similarity_text"] = text_similarities
    results["similarity_image"] = np.nan

    # Associer chaque similarité image au bon produit
    image_similarity_by_index = dict(
        zip(valid_indices, image_similarities)
    )

    results["similarity_image"] = results.index.map(
        image_similarity_by_index
    )

    # On calcule le score combiné
    has_image = results["similarity_image"].notna()

    numerator = (
        text_weight * results["similarity_text"]
        + image_weight * results["similarity_image"].fillna(0)
    )

    denominator = (
        text_weight
        + image_weight * has_image.astype(float)
    )

    results["similarity"] = numerator / denominator

    # Trier les recommandations
    results = results.sort_values(
        "similarity",
        ascending=False
    )

    return results.head(top_n)