# Code principal 
from pathlib import Path
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from data_checker import (
    check_file,
    check_images,
    download_missing_images,
    filter_valid_categories
)

from image_processing import (
    load_image_model,
    extract_image_embedding,
    extract_dataset_embeddings,
    save_image_embeddings,
    load_image_embeddings
)

from recommandation import (
    recommend_by_text,
    recommend_by_image,
    recommend_combined
)

from text_processing import(
    load_text_embeddings,
    load_word2vec_model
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
    page_title="Chanel Product Finder",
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

# --------------------------------------------------
# Fonctions utilitaires
# --------------------------------------------------

@st.cache_data
def load_dataset():
    df = pd.read_csv(dataset_path)
    df = filter_valid_categories(df)
    return df

@st.cache_resource
def load_text_model():

    return load_word2vec_model(text_model_path)


@st.cache_resource
def load_image_model_cached():

    return load_image_model(image_model_path)


@st.cache_data
def load_text_vectors():

    return load_text_embeddings(text_embeddings_path)


@st.cache_data
def load_image_vectors():

    return load_image_embeddings(
        image_embeddings_path,
        image_indices_path
    )


# ==================================================
# AFFICHAGE DES PRODUITS
# ==================================================

def prepare_product_image(image_path, size=(250, 250)):

    image = Image.open(image_path).convert("RGB")

    # Redimensionner sans couper le produit
    image.thumbnail(size, Image.Resampling.LANCZOS)

    # Créer un fond blanc carré
    background = Image.new("RGB", size, (255, 255, 255))

    # Centrer l'image sur le fond blanc
    x = (size[0] - image.width) // 2
    y = (size[1] - image.height) // 2

    background.paste(image, (x, y))

    return background


def display_products(results):

    if results.empty:
        st.warning("Aucun produit correspondant trouvé.")
        return

    columns = st.columns(3)

    for i, (_, product) in enumerate(results.iterrows()):

        with columns[i % 3]:

            image_path = product.get("image_path")

            if pd.notna(image_path):

                path = Path(str(image_path))

                if not path.is_absolute():
                    path = project_dir / path

                if path.is_file():
                    product_image = prepare_product_image(path)
                    st.image(product_image, use_container_width=True)

            st.markdown(
                f"**{product.get('title_clean', product.get('title', 'Produit'))}**"
            )

            st.caption(
                f"Catégorie : {product.get('category2_code', 'Non renseignée')}"
            )

            price = product.get("price_eur")

            if pd.notna(price):
                st.write(f"Prix : {price:.2f} €")

            similarity = product.get("similarity")

            if pd.notna(similarity):
                st.caption(
                    f"Similarité cosinus : {similarity:.3f}"
                )

            item_url = product.get("itemurl")

            if pd.notna(item_url):
                st.markdown(f"[Voir le produit]({item_url})")

            st.divider()


# ==================================================
# INTERFACE PRINCIPALE
# ==================================================

st.title("CHANEL")
st.subheader("Système de recommandation automatique")

st.markdown(
    "Découvrez des produits similaires grâce à la recherche "
    "textuelle ou visuelle."
)


# Chargement du catalogue et des modèles textuels
try:

    df = load_dataset()
    word2vec_model = load_text_model()
    text_embeddings = load_text_vectors()

    if len(df) != len(text_embeddings):
        st.error(
            "Le nombre d'embeddings textuels ne correspond pas "
            "au nombre de produits filtrés."
        )
        st.stop()

except Exception as e:

    st.error(f"Erreur lors du chargement des données : {e}")
    st.stop()


# ==================================================
# ONGLETS DE RECHERCHE
# ==================================================

tab_text, tab_image, tab_combined = st.tabs([
    "Recherche textuelle",
    "Recherche par image",
    "Recherche combinée"
])


# --------------------------------------------------
# RECHERCHE TEXTUELLE
# --------------------------------------------------

with tab_text:

    st.header("Recherche par description")

    query = st.text_input(
        "Décrivez le produit recherché",
        placeholder="Exemple : schwarze Lederhandtasche"
    )

    top_n = st.slider(
        "Nombre de recommandations",
        min_value=1,
        max_value=20,
        value=5,
        key="text_top_n"
    )

    if st.button("Rechercher", key="text_search"):

        if not query.strip():

            st.warning("Veuillez saisir une recherche.")

        else:

            with st.spinner("Recherche des produits similaires..."):

                recommendations = recommend_by_text(
                    query=query,
                    df=df,
                    word2vec_model=word2vec_model,
                    text_embeddings=text_embeddings,
                    top_n=top_n
                )

            st.subheader("Produits recommandés")
            display_products(recommendations)


# --------------------------------------------------
# RECHERCHE VISUELLE
# --------------------------------------------------

with tab_image:

    st.header("Recherche par image")

    uploaded_image = st.file_uploader(
        "Importez une image de référence",
        type=["jpg", "jpeg", "png", "webp"]
    )

    image_top_n = st.slider(
        "Nombre de recommandations",
        min_value=1,
        max_value=20,
        value=5,
        key="image_top_n"
    )

    if uploaded_image is not None:

        st.image(
            uploaded_image,
            caption="Image de référence",
            width=300
        )

        if st.button("Rechercher des produits similaires"):

            try:

                with st.spinner("Analyse de l'image..."):

                    # Charger les embeddings existants
                    image_embeddings, valid_indices = load_image_vectors()

                    # Charger MobileNetV2
                    feature_model = load_image_model_cached()

                    # Extraire le vecteur de l'image importée
                    query_embedding = extract_image_embedding(
                        uploaded_image,
                        feature_model
                    )

                    # Rechercher les produits visuellement similaires
                    recommendations = recommend_by_image(
                        query_image_embedding=query_embedding,
                        df=df,
                        image_embeddings=image_embeddings,
                        valid_indices=valid_indices,
                        top_n=image_top_n
                    )

                st.subheader("Produits visuellement similaires")
                display_products(recommendations)

            except Exception as e:

                st.error(f"Erreur lors de la recherche visuelle : {e}")

# --------------------------------------------------
# RECHERCHE COMBIBINEE
# --------------------------------------------------

with tab_combined:

    st.header("Recherche combinée")
    st.write(
        "Combinez une description textuelle et une image "
        "pour obtenir des recommandations plus pertinentes."
    )

    # Recherche textuelle
    combined_query = st.text_input(
        "Décrivez le produit recherché",
        placeholder="Exemple : schwarze Lederhandtasche",
        key="combined_query"
    )

    # Image de référence
    combined_image = st.file_uploader(
        "Importez une image de référence",
        type=["jpg", "jpeg", "png", "webp"],
        key="combined_image"
    )

    if combined_image is not None:

        st.image(
            combined_image,
            caption="Image de référence",
            width=250
        )

    st.divider()

    # Pondération des deux méthodes
    st.sub.subheader if False else None
    st.subheader("Pondération des recherches")

    text_weight_percent = st.slider(
        "Importance de la recherche textuelle (%)",
        min_value=10,
        max_value=90,
        value=50,
        step=10,
        key="combined_text_weight"
    )

    image_weight_percent = 100 - text_weight_percent

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Poids du texte",
            f"{text_weight_percent}%"
        )

    with col2:
        st.metric(
            "Poids de l'image",
            f"{image_weight_percent}%"
        )

    # Nombre de recommandations
    combined_top_n = st.slider(
        "Nombre de recommandations",
        min_value=1,
        max_value=20,
        value=5,
        key="combined_top_n"
    )

    # Lancement de la recherche
    if st.button(
        "Lancer la recherche combinée",
        key="combined_search"
    ):

        if not combined_query.strip():
            st.warning("Veuillez saisir une description.")

        elif combined_image is None:
            st.warning("Veuillez importer une image.")

        else:

            try:

                with st.spinner(
                    "Analyse du texte et de l'image..."
                ):

                    # Charger les ressources image
                    image_embeddings, valid_indices = (
                        load_image_vectors()
                    )

                    feature_model = load_image_model_cached()

                    # Extraire l'embedding de l'image importée
                    combined_image.seek(0)

                    query_image_embedding = extract_image_embedding(
                        combined_image,
                        feature_model
                    )

                    # Calculer les recommandations combinées
                    recommendations = recommend_combined(
                        query=combined_query,
                        query_image_embedding=query_image_embedding,
                        df=df,
                        word2vec_model=word2vec_model,
                        text_embeddings=text_embeddings,
                        image_embeddings=image_embeddings,
                        valid_indices=valid_indices,
                        text_weight=text_weight_percent / 100,
                        top_n=combined_top_n
                    )

                st.subheader("Produits recommandés")

                display_products(recommendations)

            except Exception as e:

                st.error(
                    f"Erreur lors de la recherche combinée : {e}"
                )





# ==================================================
# 6. PIED DE PAGE
# ==================================================

st.divider()

st.caption(
    "Projet de recommandation de produits Chanel "
    "| Word2Vec & MobileNetV2"
)
