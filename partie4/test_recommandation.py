
import pandas as pd

from text_processing import (
    load_word2vec_model,
    extract_text_embeddings
)

from recommandation import recommend_by_text


# Charger le dataset
df = pd.read_csv("data/chanel_dataset_part2.csv")

# Appliquer le filtrage utilisé pendant l'entraînement
category_counts = df["category2_code"].value_counts()

valid_categories = category_counts[
    category_counts >= 20
].index

df = df[
    df["category2_code"].isin(valid_categories)
].copy()


# Charger Word2Vec
word2vec_model = load_word2vec_model(
    "models/Word2Vec.model"
)


# Calculer les embeddings textuels
text_embeddings = extract_text_embeddings(
    df,
    word2vec_model,
    text_column="title_clean"
)



# Effectuer une recherche
query = "schwarze Lederhandtasche"

recommendations = recommend_by_text(
    query=query,
    df=df,
    word2vec_model=word2vec_model,
    text_embeddings=text_embeddings,
    top_n=5
)


# Afficher les résultats
print("\n=== PRODUITS RECOMMANDÉS ===")

for _, product in recommendations.iterrows():

    print("\nProduit :", product["title"])
    print("Catégorie :", product["category2_code"])
    print("Prix :", product["price_eur"], "€")
    print("Similarité :", round(product["similarity"], 4))


from text_processing import save_text_embeddings

save_text_embeddings(
    text_embeddings,
    output_path="embeddings/text_embeddings.npy"
)