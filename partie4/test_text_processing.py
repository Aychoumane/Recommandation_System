
from text_processing import (
    load_word2vec_model,
    text_to_embedding,
    normalize_embedding
)

# Charger le modèle
word2vec_model = load_word2vec_model(
    "models/Word2Vec.model"
)

# Exemple de recherche
query = "schwarze Lederhandtasche"

# Transformer le texte en vecteur
query_embedding = text_to_embedding(
    query,
    word2vec_model
)

# Normaliser le vecteur
query_embedding = normalize_embedding(
    query_embedding
)

print("\nRecherche :", query)
print("Dimension de l'embedding :", query_embedding.shape)
print("Norme du vecteur :", round(float(
    (query_embedding ** 2).sum() ** 0.5
), 4))
