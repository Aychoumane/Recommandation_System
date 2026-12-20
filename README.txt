Projet final
Indexation des données 
Sujet : Système multimodal de recommandation de produits Chanel


Aymane ICHOU 
M2 BD 2100 7668

Le projet est constitué de plusieurs dossiers : Partie 1, Partie 2, Partie 3 
Chacunes de ces parties correspond à la partie donnée dans l'énoncé du sujet. 

Pour traiter chacune de ces parties, des notebook ont été utilisés. 
Puis à chaque résultat intermédiaire, qui peut être : 
- Un nouveau dataset crée à partir de celui de départ 
- Des modèles téléchargées pour être réutilisés pour le site final 
- Les progressions sont sauvegardées au fur et à mesure dans les dossiers correspondant 
aux parties afin d'expliciter la progression tout au long du projet. 

Détail du code du site : 

app.py : Fichier principal de l'application Streamlit. Gère l'interface utilisateur, les onglets de recherche textuelle, visuelle et combinée, ainsi que l'affichage des recommandations.

data_checker.py : Vérifie les fichiers et les images du dataset, contrôle leur disponibilité et permet de filtrer les catégories de produits selon leur nombre d'occurrences.

image_processing.py : Charge le modèle MobileNetV2, prétraite les images et extrait leurs caractéristiques visuelles (embeddings).

text_processing.py : Charge le modèle Word2Vec, prépare les textes et transforme les titres des produits en vecteurs numériques
(embeddings).

recommandation.py : Contient les fonctions de recommandation : recherche par texte, recherche par image et recherche combinée. Calcule les similarités et classe les produits selon leur pertinence.


-------------- Dossier partie 4 -------------------
models : Contient les modèles obtenus grâce aux notebooks

data : contient le csv 

chanel_image.zip : 
=====================
! A décompresser ! 
=====================
Contient l'ensemble des images du dataset
Si le dossier n'est pas décompressé, les images seront téléchargés à nouveau.

embedding : embeddings extrait

text_and_image_test : Etant donné que le dataset est allemand, les recherches doivent être effectuées en allemand
                      Un fichier txt < echantillon_test.txt> contient une dizaine de recherche pré-defini. 
                      Des images ont été ajouté pour tester la recherche par image. 

-------- autre -------- 

Requirements.txt : dépendances nécessaires à l'execution du projet lors que l'environnement virtuel est installé 

----------Execution ---------------
( Au sein du dossier partie 4) 

Créer un environnement virtuel : 
python -m venv venv

et puis le lancer : 
source venv/bin/activate

installer toutes les dépendances : 
pip install -r requirements.txt	

Une fois fini : 
streamlit run app.py
