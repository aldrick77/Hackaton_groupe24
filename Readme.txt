# README – G24 VaxIntelligence

Bienvenue dans **G24 VaxIntelligence**, un dashboard interactif développé par le Groupe 24 pour piloter la stratégie vaccinale contre la grippe.

## 🚀 Lancer l’application

### Prérequis
- **Python** 3.11 recommandé
- Les dépendances du projet sont listées dans `requirements.txt` (voir ci-dessous)

### Installation
1. **copiez les fichiers sur votre machine.**
2. Ouvrez un terminal à la racine du projet.
3. Créez un environnement virtuel :
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Sur Windows : .venv\Scripts\activate
   ```
4. Installez les dépendances :
   ```bash
   pip install -r requirements.txt
   ```

### nettoyage des données et modélisation
on lance le nettoyage des fichiers : python clean_data_final.py
on lance l'analyse et modélisation où on va créer les fichiers utiles pour le dashboard : python analyse_modelisation_final.py
### Lancement du Dashboard 
streamlit run dashboard_final.py

Par défaut, le dashboard s’ouvre dans votre navigateur par défaut (généralement à l’adresse [http://localhost:8501](http://localhost:8501)).

### Organisation du projet
- dashboard_final.py** : Script principal du dashboard
- clean_data_final.py** : Nettoyage et préparation des données (à exécuter avant si besoin)
- data/** et **cleaned_data/** : Données brutes et données traitées
- analysis/**, **archives/**, **backup/** : Analyses, versions antérieures, sauvegardes
- graphes/** : Graphiques exportés
- requirements.txt** : Liste des modules nécessaires
- analyse_modelisation_final.py : script de création de fichiers utiles pour le dashboard
- clean_data_final.py : script qui va nettoyer les fichiers source

### À propos
Application développée pour le hackathon par le **Groupe 24** : optimisation de la stratégie vaccinale et visualisation intelligente de données de santé publique.


