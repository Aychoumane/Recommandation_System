
from pathlib import Path
import re
import numpy as np
from gensim.models import Word2Vec
from sklearn.preprocessing import normalize


# ==================================================
# Chargement modele Word2vec
# ==================================================

def load_word2vec_model(model_path):
    """
    Charge le modèle Word2Vec déjà entraîné.
    """

    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Modèle Word2Vec introuvable : {model_path}"
        )

    model = Word2Vec.load(str(model_path))

    print("Modèle Word2Vec chargé.")
    print("Dimension des vecteurs :", model.vector_size)

    return model


# ==================================================
# Prétraitement text 
# ==================================================

def preprocess_text(text):
    """
    Nettoie et tokenize un texte.
    """

    if not isinstance(text, str):
        return []

    text = text.lower()

    # Conserver les lettres, chiffres et espaces
    text = re.sub(r"[^a-zA-Zäöüßàâéèêëîïôùûüç0-9\s]", " ", text)

    tokens = text.split()

    return tokens


# ==================================================
# conversion text en embedding 
# ==================================================

def text_to_embedding(text, word2vec_model):
    """
    Calcule la moyenne des vecteurs Word2Vec
    des mots connus dans le modèle.
    """

    tokens = preprocess_text(text)

    vectors = [
        word2vec_model.wv[word]
        for word in tokens
        if word in word2vec_model.wv
    ]

    if not vectors:
        return np.zeros(word2vec_model.vector_size, dtype=np.float32)

    embedding = np.mean(vectors, axis=0)

    return embedding.astype(np.float32)


# ==================================================
# Normalisation de l'embedding 
# ==================================================

def normalize_embedding(embedding):
    """
    Normalise un embedding pour la comparaison cosinus.
    """

    embedding = np.asarray(embedding, dtype=np.float32)

    if np.linalg.norm(embedding) == 0:
        return embedding

    return normalize(embedding.reshape(1, -1))[0]


# ==================================================
# Calcule un embedding Word2Vec pour tt titre 
# ==================================================

def extract_text_embeddings(
    df,
    word2vec_model,
    text_column="title_clean"
):
    """
    Calcule un embedding Word2Vec pour chaque titre nettoyé.
    """

    embeddings = []

    for text in df[text_column]:
        embedding = text_to_embedding(
            text,
            word2vec_model
        )

        embeddings.append(embedding)

    embeddings = np.array(embeddings, dtype=np.float32)

    print("Embeddings textuels extraits :", embeddings.shape)

    return embeddings


# ==================================================
# Sauvegarde et load des embedding
# ==================================================

def save_text_embeddings(embeddings, output_path="embeddings/text_embeddings.npy"):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    np.save(output_path, embeddings)

    print("Embeddings textuels sauvegardés :", output_path)


def load_text_embeddings(input_path="embeddings/text_embeddings.npy"):
    embeddings = np.load(input_path)

    print("Embeddings textuels chargés :", embeddings.shape)

    return embeddings

