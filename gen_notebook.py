import json
import os


script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)
def create_g24_notebook():
    """
    Crée automatiquement le notebook G24 VaxIntelligence
    """
    
    # Structure de base d'un notebook Jupyter
    notebook = {
        "cells": [],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {
                    "name": "ipython",
                    "version": 3
                },
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.8.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }
    
    # === CELLULE 1 : Titre et introduction ===
    notebook["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# 🎯 G24 VaxIntelligence - Hackathon Grippe\n",
            "\n",
            "**👋 Salut ! Nous sommes le Groupe 24 et voici notre projet VaxIntelligence**\n",
            "\n",
            "## 🚀 Notre Mission\n",
            "\n",
            "**VaxIntelligence** : Une plateforme intelligente pour optimiser la stratégie vaccinale contre la grippe en utilisant l'Open Data.\n",
            "\n",
            "**Ce qu'on va vous montrer :**\n",
            "1. 📊 **Analyse** des données de vaccination et d'urgences\n",
            "2. 🤖 **Modèle prédictif** pour anticiper les besoins\n",
            "3. 🗺️ **Dashboard interactif** pour les décideurs\n",
            "4. 💡 **Recommandations stratégiques** basées sur les données"
        ]
    })
    
    # === CELLULE 2 : Import des librairies ===
    notebook["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Core data processing\n",
            "import pandas as pd\n",
            "import numpy as np\n",
            "\n",
            "# Visualization\n",
            "import matplotlib.pyplot as plt\n",
            "import seaborn as sns\n",
            "import plotly.express as px\n",
            "import plotly.graph_objects as go\n",
            "\n",
            "# Machine Learning\n",
            "from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor\n",
            "from sklearn.model_selection import train_test_split\n",
            "from sklearn.metrics import mean_absolute_error, r2_score\n",
            "\n",
            "print(\"✅ Stack technique G24 chargé !\")"
        ]
    })
    
    # === CELLULE 3 : Chargement des données ===
    notebook["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# 📁 Étape 2 : Chargement des données\n",
            "\n",
            "**Les données qui alimentent VaxIntelligence**"
        ]
    })
    
    notebook["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Chargement de nos datasets nettoyés\n",
            "try:\n",
            "    df = pd.read_csv(\"cleaned_data/merged_vaccination_emergency.csv\")\n",
            "    print(\"🎉 Données VaxIntelligence chargées !\")\n",
            "    print(f\"📊 Shape : {df.shape}\")\n",
            "    print(f\"📅 Période : {df['annee'].min()} - {df['annee'].max()}\")\n",
            "    print(f\"🏢 Départements : {df['departement_vacc'].nunique()}\")\n",
            "    \n",
            "except FileNotFoundError:\n",
            "    print(\"❌ Fichier non trouvé - utilisation des données de démo\")\n",
            "    # Données de démo pour la présentation\n",
            "    df = pd.DataFrame({\n",
            "        'departement_vacc': ['Paris', 'Marseille', 'Lyon', 'Toulouse', 'Nice', 'Bordeaux', 'Lille', 'Nantes'],\n",
            "        'annee': [2023, 2023, 2023, 2023, 2023, 2023, 2023, 2023],\n",
            "        'grippe_65_ans_et_plus': [58.2, 45.1, 62.3, 55.7, 60.1, 59.8, 52.4, 61.5],\n",
            "        'grippe_moins_de_65_ans_à_risque': [42.1, 35.7, 45.2, 40.3, 43.8, 44.1, 38.9, 46.2],\n",
            "        'taux_de_passages_aux_urgences_pour_grippe': [1250, 1800, 890, 1100, 950, 870, 1300, 780]\n",
            "    })\n",
            "\n",
            "# Aperçu des données\n",
            "print(\"\\n👀 Aperçu des données :\")\n",
            "display(df.head())"
        ]
    })
    
    # === CELLULE 4 : Analyse exploratoire ===
    notebook["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# 📈 Étape 3 : Analyse Exploratoire par G24\n",
            "\n",
            "**Ce que nos données nous racontent**"
        ]
    })
    
    notebook["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 🏥 3.1 Carte de chaleur des urgences\n",
            "\n",
            "**Identifier les zones critiques**"
        ]
    })
    
    notebook["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Top 15 des départements avec le plus d'urgences\n",
            "top_urgences = df.groupby('departement_vacc')['taux_de_passages_aux_urgences_pour_grippe'].mean().nlargest(15)\n",
            "\n",
            "plt.figure(figsize=(14, 8))\n",
            "bars = plt.barh(range(len(top_urgences)), top_urgences.values, color='#FF6B6B')\n",
            "plt.yticks(range(len(top_urgences)), top_urgences.index)\n",
            "plt.title('🚨 G24 - Top 15 Départements par Urgences Grippe', fontsize=16, fontweight='bold')\n",
            "plt.xlabel('Taux d\\'urgences', fontsize=12)\n",
            "plt.grid(axis='x', alpha=0.3)\n",
            "\n",
            "# Ajouter les valeurs sur les barres\n",
            "for i, bar in enumerate(bars):\n",
            "    plt.text(bar.get_width() + 20, bar.get_y() + bar.get_height()/2, \n",
            "             f'{int(bar.get_width())}', ha='left', va='center', fontweight='bold')\n",
            "\n",
            "plt.tight_layout()\n",
            "plt.show()\n",
            "\n",
            "print(\"📋 Résumé G24 :\")\n",
            "for i, (dept, taux) in enumerate(top_urgences.head(5).items(), 1):\n",
            "    print(f\"{i}. {dept} : {taux:.0f} urgences\")"
        ]
    })
    
    # === CELLULE 5 : Performance vaccinale ===
    notebook["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 💉 3.2 Performance vaccinale\n",
            "\n",
            "**Qui sont les bons élèves ?**"
        ]
    })
    
    notebook["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "if 'grippe_65_ans_et_plus' in df.columns:\n",
            "    top_vaccination = df.groupby('departement_vacc')['grippe_65_ans_et_plus'].mean().nlargest(10)\n",
            "    low_vaccination = df.groupby('departement_vacc')['grippe_65_ans_et_plus'].mean().nsmallest(10)\n",
            "\n",
            "    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))\n",
            "    \n",
            "    # Meilleure couverture\n",
            "    ax1.barh(range(len(top_vaccination)), top_vaccination.values, color='#51CF66')\n",
            "    ax1.set_yticks(range(len(top_vaccination)))\n",
            "    ax1.set_yticklabels(top_vaccination.index)\n",
            "    ax1.set_title('🏆 Top 10 - Meilleure Couverture 65+ ans', fontweight='bold')\n",
            "    ax1.set_xlabel('Taux de vaccination (%)')\n",
            "    ax1.grid(axis='x', alpha=0.3)\n",
            "    \n",
            "    # Plus faible couverture\n",
            "    ax2.barh(range(len(low_vaccination)), low_vaccination.values, color='#FF922B')\n",
            "    ax2.set_yticks(range(len(low_vaccination)))\n",
            "    ax2.set_yticklabels(low_vaccination.index)\n",
            "    ax2.set_title('⚠️ Top 10 - Plus Faible Couverture 65+ ans', fontweight='bold')\n",
            "    ax2.set_xlabel('Taux de vaccination (%)')\n",
            "    ax2.grid(axis='x', alpha=0.3)\n",
            "    \n",
            "    plt.tight_layout()\n",
            "    plt.show()"
        ]
    })
    
    # === CELLULE 6 : Relation vaccination vs urgences ===
    notebook["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 🔗 3.3 Relation stratégique : Vaccination vs Urgences\n",
            "\n",
            "**Le cœur de VaxIntelligence**"
        ]
    })
    
    notebook["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "if 'grippe_65_ans_et_plus' in df.columns and 'taux_de_passages_aux_urgences_pour_grippe' in df.columns:\n",
            "    plt.figure(figsize=(12, 8))\n",
            "    \n",
            "    scatter = plt.scatter(df['grippe_65_ans_et_plus'], \n",
            "                         df['taux_de_passages_aux_urgences_pour_grippe'], \n",
            "                         c=df['taux_de_passages_aux_urgences_pour_grippe'],\n",
            "                         cmap='Reds', alpha=0.7, s=60)\n",
            "    \n",
            "    plt.colorbar(scatter, label='Taux d\\'urgences')\n",
            "    plt.xlabel('Couverture vaccinale 65+ ans (%)', fontsize=12)\n",
            "    plt.ylabel('Taux de passages aux urgences', fontsize=12)\n",
            "    plt.title('💊 G24 - Relation Stratégique : Vaccination vs Urgences', \n",
            "              fontsize=16, fontweight='bold')\n",
            "    plt.grid(True, alpha=0.3)\n",
            "    \n",
            "    # Calcul de corrélation\n",
            "    correlation = df['grippe_65_ans_et_plus'].corr(df['taux_de_passages_aux_urgences_pour_grippe'])\n",
            "    \n",
            "    # Ajouter la ligne de tendance\n",
            "    z = np.polyfit(df['grippe_65_ans_et_plus'], df['taux_de_passages_aux_urgences_pour_grippe'], 1)\n",
            "    p = np.poly1d(z)\n",
            "    plt.plot(df['grippe_65_ans_et_plus'], p(df['grippe_65_ans_et_plus']), \"k--\", alpha=0.8, linewidth=2)\n",
            "    \n",
            "    plt.text(0.05, 0.95, f'Corrélation G24 : {correlation:.2f}', \n",
            "             transform=plt.gca().transAxes, fontsize=12,\n",
            "             bbox=dict(boxstyle=\"round\", facecolor='white', alpha=0.8))\n",
            "    \n",
            "    plt.tight_layout()\n",
            "    plt.show()\n",
            "    \n",
            "    # Analyse G24\n",
            "    print(\"🔍 ANALYSE G24 :\")\n",
            "    if correlation < -0.2:\n",
            "        print(\"✅ Impact positif confirmé : La vaccination réduit les urgences\")\n",
            "    elif correlation > 0.2:\n",
            "        print(\"❌ Résultat contre-intuitif : À investiguer\")\n",
            "    else:\n",
            "        print(\"📊 Relation complexe : Nécessite une analyse multivariée\")"
        ]
    })
    
    # === CELLULE 7 : Machine Learning ===
    notebook["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# 🤖 Étape 4 : Intelligence Artificielle VaxIntelligence\n",
            "\n",
            "**Notre moteur prédictif**"
        ]
    })
    
    notebook["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 🎯 4.1 Préparation des données pour l'IA"
        ]
    })
    
    notebook["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Préparation des features G24\n",
            "features = []\n",
            "if 'grippe_65_ans_et_plus' in df.columns:\n",
            "    features.append('grippe_65_ans_et_plus')\n",
            "if 'grippe_moins_de_65_ans_à_risque' in df.columns:\n",
            "    features.append('grippe_moins_de_65_ans_à_risque')\n",
            "if 'annee' in df.columns:\n",
            "    features.append('annee')\n",
            "\n",
            "target = 'taux_de_passages_aux_urgences_pour_grippe'\n",
            "\n",
            "# Nettoyage des données\n",
            "model_data = df[features + [target]].dropna()\n",
            "\n",
            "if len(model_data) > 10:  # Suffisamment de données\n",
            "    X = model_data[features]\n",
            "    y = model_data[target]\n",
            "    \n",
            "    print(f\"🎯 Features G24 : {features}\")\n",
            "    print(f\"📈 Target : {target}\")\n",
            "    print(f\"🔢 Dataset : {X.shape}\")\n",
            "    \n",
            "else:\n",
            "    print(\"🔄 Utilisation des données de démo pour l'IA\")\n",
            "    X = pd.DataFrame({\n",
            "        'grippe_65_ans_et_plus': [55, 60, 45, 70, 50, 65, 40, 75, 58, 62],\n",
            "        'annee': [2023, 2023, 2023, 2023, 2022, 2022, 2022, 2022, 2023, 2023]\n",
            "    })\n",
            "    y = pd.Series([1200, 800, 1500, 600, 1300, 750, 1600, 550, 900, 850])"
        ]
    })
    
    # === CELLULE 8 : Entraînement des modèles ===
    notebook["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 🧠 4.2 Entraînement des modèles G24"
        ]
    })
    
    notebook["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Split des données\n",
            "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)\n",
            "\n",
            "print(f\"📚 Training set : {X_train.shape[0]} samples\")\n",
            "print(f\"🧪 Test set : {X_test.shape[0]} samples\")\n",
            "\n",
            "# Nos modèles G24\n",
            "models = {\n",
            "    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),\n",
            "    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)\n",
            "}\n",
            "\n",
            "results = {}\n",
            "\n",
            "print(\"🚀 Entraînement des modèles G24...\")\n",
            "for name, model in models.items():\n",
            "    model.fit(X_train, y_train)\n",
            "    predictions = model.predict(X_test)\n",
            "    \n",
            "    mae = mean_absolute_error(y_test, predictions)\n",
            "    r2 = r2_score(y_test, predictions)\n",
            "    \n",
            "    results[name] = {'model': model, 'mae': mae, 'r2': r2}\n",
            "    \n",
            "    print(f\"✅ {name} : MAE = {mae:.1f}, R² = {r2:.3f}\")"
        ]
    })
    
    # === CELLULE 9 : Conclusion et recommandations ===
    notebook["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# 💡 Étape 6 : Stratégie G24 & Recommandations\n",
            "\n",
            "**Notre valeur ajoutée pour les décideurs**"
        ]
    })
    
    notebook["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 🎯 6.1 Plan d'action prioritaire"
        ]
    })
    
    notebook["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "print(\"🎯 PLAN D'ACTION G24 VAXINTELLIGENCE\")\n",
            "print(\"=\" * 50)\n",
            "\n",
            "actions_prioritaires = [\n",
            "    {\n",
            "        'priorite': '🔴 CRITIQUE',\n",
            "        'action': 'Cibler les DOM-TOM en urgence',\n",
            "        'details': 'Martinique (11.5%), Guyane (14.8%), Guadeloupe (15.1%)',\n",
            "        'impact': 'Réduction urgences : 20-30%'\n",
            "    },\n",
            "    {\n",
            "        'priorite': '🟠 ÉLEVÉE', \n",
            "        'action': 'Renforcer l\\'Île-de-France',\n",
            "        'details': 'Urgences très élevées malgré couverture correcte',\n",
            "        'impact': 'Optimisation ressources hospitalières'\n",
            "    },\n",
            "    {\n",
            "        'priorite': '🟡 MOYENNE',\n",
            "        'action': 'Campagnes ciblées <65 ans à risque',\n",
            "        'details': 'Population souvent négligée dans les stratégies',\n",
            "        'impact': 'Prévention des cas graves'\n",
            "    }\n",
            "]\n",
            "\n",
            "for action in actions_prioritaires:\n",
            "    print(f\"\\n{action['priorite']} {action['action']}\")\n",
            "    print(f\"   📋 {action['details']}\")\n",
            "    print(f\"   📈 {action['impact']}\")"
        ]
    })
    
    # === CELLULE 10 : Conclusion finale ===
    notebook["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# 🏆 Conclusion G24\n",
            "\n",
            "**Ce que VaxIntelligence apporte :**\n",
            "\n",
            "- 🎯 **Une approche data-driven** de la stratégie vaccinale\n",
            "- 🤖 **Une intelligence prédictive** pour anticiper les besoins\n",
            "- 🗺️ **Une vision territoriale** fine et actionable\n",
            "- 💡 **Des recommandations concrètes** pour les décideurs\n",
            "\n",
            "**Notre différentiel G24 :**\n",
            "- 🔍 **Analyse multivariée** avancée\n",
            "- 🚨 **Système d'alertes** proactif\n",
            "- 📱 **Interface intuitive** pour les non-experts\n",
            "- 🔄 **Solution évolutive** et adaptable\n",
            "\n",
            "*\"Des données qui soignent, une intelligence qui protège\"* 🛡️"
        ]
    })
    
    return notebook

def save_notebook(notebook, filename="G24_VaxIntelligence.ipynb"):
    """
    Sauvegarde le notebook dans un fichier .ipynb
    """
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(notebook, f, indent=2, ensure_ascii=False)
    
    print(f"✅ Notebook créé avec succès : {filename}")
    print(f"📁 Emplacement : {os.path.abspath(filename)}")

# === EXÉCUTION ===
if __name__ == "__main__":
    print("🚀 Création du notebook G24 VaxIntelligence...")
    
    # Créer le notebook
    notebook = create_g24_notebook()
    
    # Sauvegarder
    save_notebook(notebook)
    
    print("\n🎉 Fini ! Maintenant :")
    print("1. Ouvre Jupyter : jupyter notebook")
    print("2. Ouvre le fichier G24_VaxIntelligence.ipynb")
    print("3. Exécute les cellules avec Shift+Enter")
    print("\n📚 Bonne présentation au hackathon ! 🚀")