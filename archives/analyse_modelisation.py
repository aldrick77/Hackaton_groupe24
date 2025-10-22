import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import warnings
import os
warnings.filterwarnings('ignore')

def load_cleaned_data():
    """
    Charge les données nettoyées
    """
    print("📂 Chargement des données nettoyées...")
    
    try:
        merged_df = pd.read_csv("cleaned_data/merged_vaccination_emergency.csv")
        print(f"✅ Données fusionnées chargées : {merged_df.shape}")
        print(f"📋 Colonnes disponibles: {list(merged_df.columns)}")
        return merged_df
    except FileNotFoundError:
        print("❌ Fichier non trouvé. Veuillez d'abord exécuter le script de nettoyage.")
        return None

def exploratory_analysis(df):
    """
    Analyse exploratoire des données - VERSION CORRIGÉE
    """
    print("\n🔍 DÉMARRAGE DE L'ANALYSE EXPLORATOIRE")
    print("=" * 50)
    
    # 1. Statistiques descriptives
    print("📈 STATISTIQUES DESCRIPTIVES:")
    print(df.describe())
    
    # 2. Corrélations entre vaccination et urgences
    grippe_cols = [col for col in df.columns if 'grippe' in col and 'taux' not in col]
    urgence_cols = [col for col in df.columns if 'urgences' in col or 'hospitalisations' in col]
    
    print(f"\n🎯 VARIABLES GRIPPE: {grippe_cols}")
    print(f"🏥 VARIABLES URGENCES: {urgence_cols}")
    
    # 3. Matrice de corrélation
    correlation_cols = grippe_cols + urgence_cols
    if len(correlation_cols) > 1:
        corr_matrix = df[correlation_cols].corr()
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0,
                   fmt='.2f', linewidths=0.5)
        plt.title('MATRICE DE CORRÉLATION: Vaccination vs Urgences')
        plt.tight_layout()
        plt.savefig('analysis/correlation_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("\n🔥 CORRÉLATIONS IMPORTANTES (Vaccination → Urgences):")
        for vacc_col in grippe_cols:
            for urg_col in urgence_cols:
                corr = df[vacc_col].corr(df[urg_col])
                if abs(corr) > 0.3:  # Seuil de corrélation significative
                    print(f"   {vacc_col} ↔ {urg_col}: {corr:.3f}")
    
    # 4. Évolution temporelle - VERSION CORRIGÉE
    if 'annee' in df.columns:
        plt.figure(figsize=(15, 10))
        
        # Tendance vaccination
        plt.subplot(2, 2, 1)
        vaccination_data = []
        if 'grippe_65_ans_et_plus' in df.columns:
            vacc_65 = df.groupby('annee')['grippe_65_ans_et_plus'].mean()
            plt.plot(vacc_65.index, vacc_65.values, marker='o', color='blue', label='65+ ans')
            vaccination_data.append(('65+ ans', vacc_65))
        
        if 'grippe_moins_de_65_ans_a_risque' in df.columns:
            vacc_65_risk = df.groupby('annee')['grippe_moins_de_65_ans_a_risque'].mean()
            plt.plot(vacc_65_risk.index, vacc_65_risk.values, marker='s', color='green', label='<65 ans à risque')
            vaccination_data.append(('<65 ans à risque', vacc_65_risk))
        
        if vaccination_data:
            plt.title('Évolution de la Couverture Vaccinale Grippe')
            plt.ylabel('Taux de vaccination (%)')
            plt.legend()
            plt.grid(True, alpha=0.3)
        else:
            plt.text(0.5, 0.5, 'Données vaccination\nnon disponibles', 
                    ha='center', va='center', transform=plt.gca().transAxes)
        
        # Tendance urgences
        plt.subplot(2, 2, 2)
        if 'taux_de_passages_aux_urgences_pour_grippe' in df.columns:
            urgences_data = df.groupby('annee')['taux_de_passages_aux_urgences_pour_grippe'].mean()
            plt.plot(urgences_data.index, urgences_data.values, marker='o', color='red', label='Passages urgences')
            plt.title('Évolution des Passages aux Urgences Grippe')
            plt.ylabel('Taux de passages')
            plt.legend()
            plt.grid(True, alpha=0.3)
        else:
            plt.text(0.5, 0.5, 'Données urgences\nnon disponibles', 
                    ha='center', va='center', transform=plt.gca().transAxes)
        
        # Relation vaccination vs urgences
        plt.subplot(2, 2, 3)
        if 'grippe_65_ans_et_plus' in df.columns and 'taux_de_passages_aux_urgences_pour_grippe' in df.columns:
            # Filtrer les valeurs extrêmes pour une meilleure visualisation
            filtered_df = df[
                (df['grippe_65_ans_et_plus'].notna()) & 
                (df['taux_de_passages_aux_urgences_pour_grippe'].notna())
            ]
            
            if len(filtered_df) > 0:
                plt.scatter(filtered_df['grippe_65_ans_et_plus'], 
                           filtered_df['taux_de_passages_aux_urgences_pour_grippe'], 
                           alpha=0.6, color='purple')
                plt.xlabel('Couverture vaccinale 65+ ans (%)')
                plt.ylabel('Taux de passages urgences')
                plt.title('Relation: Vaccination vs Urgences')
                plt.grid(True, alpha=0.3)
                
                # Ligne de tendance
                z = np.polyfit(filtered_df['grippe_65_ans_et_plus'], 
                              filtered_df['taux_de_passages_aux_urgences_pour_grippe'], 1)
                p = np.poly1d(z)
                x_range = np.linspace(filtered_df['grippe_65_ans_et_plus'].min(), 
                                     filtered_df['grippe_65_ans_et_plus'].max(), 100)
                plt.plot(x_range, p(x_range), "r--", alpha=0.8, label=f'Tendance (r = {z[0]:.3f})')
                plt.legend()
            else:
                plt.text(0.5, 0.5, 'Données insuffisantes\npour la relation', 
                        ha='center', va='center', transform=plt.gca().transAxes)
        else:
            plt.text(0.5, 0.5, 'Colonnes manquantes\npour la relation', 
                    ha='center', va='center', transform=plt.gca().transAxes)
        
        # Top 10 départements avec plus d'urgences - VERSION CORRIGÉE
        plt.subplot(2, 2, 4)
        # Chercher la colonne qui contient le nom du département
        dept_col = None
        for col in ['departement', 'departement_vacc', 'departement_urg']:
            if col in df.columns:
                dept_col = col
                break
        
        if dept_col and 'taux_de_passages_aux_urgences_pour_grippe' in df.columns:
            # Vérifier qu'on a des données
            if df['taux_de_passages_aux_urgences_pour_grippe'].notna().sum() > 0:
                top_urgences = df.groupby(dept_col)['taux_de_passages_aux_urgences_pour_grippe'].mean()
                top_urgences = top_urgences.dropna().nlargest(10)
                
                if len(top_urgences) > 0:
                    # Tronquer les noms longs pour une meilleure lisibilité
                    truncated_names = [name[:15] + '...' if len(name) > 15 else name 
                                     for name in top_urgences.index]
                    
                    plt.barh(range(len(top_urgences)), top_urgences.values, color='orange')
                    plt.yticks(range(len(top_urgences)), truncated_names)
                    plt.title(f'Top 10 Départements: Taux Urgences Grippe')
                    plt.xlabel('Taux moyen de passages urgences')
                    
                    # Afficher le top 10 dans la console
                    print(f"\n🏆 TOP 10 DÉPARTEMENTS - TAUX URGENCES GRIPPE:")
                    for i, (dept, taux) in enumerate(top_urgences.items(), 1):
                        print(f"   {i:2d}. {dept}: {taux:.3f}")
                else:
                    plt.text(0.5, 0.5, 'Aucune donnée urgences\npour les départements', 
                            ha='center', va='center', transform=plt.gca().transAxes)
            else:
                plt.text(0.5, 0.5, 'Données urgences\nmanquantes', 
                        ha='center', va='center', transform=plt.gca().transAxes)
        else:
            plt.text(0.5, 0.5, 'Colonnes manquantes\npour le top 10', 
                    ha='center', va='center', transform=plt.gca().transAxes)
        
        plt.tight_layout()
        plt.savefig('analysis/trends_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()

    return df

def prepare_modeling_data(df):
    """
    Prépare les données pour la modélisation
    """
    print("\n🤖 PRÉPARATION DES DONNÉES POUR LA MODÉLISATION")
    print("=" * 50)
    
    # Définir la variable cible
    target_column = 'taux_de_passages_aux_urgences_pour_grippe'
    
    if target_column not in df.columns:
        print("❌ Variable cible non trouvée")
        return None, None, None, None, None
    
    # Sélectionner les features (variables explicatives)
    feature_columns = [
        col for col in df.columns 
        if any(keyword in col for keyword in ['grippe_65', 'grippe_moins', 'grippe_taux_global']) 
        and col != target_column
    ]
    
    # Ajouter l'année comme feature
    if 'annee' in df.columns:
        feature_columns.append('annee')
    
    print(f"🎯 Variable cible: {target_column}")
    print(f"📊 Features sélectionnées: {feature_columns}")
    
    # Supprimer les lignes avec des valeurs manquantes
    modeling_df = df[feature_columns + [target_column]].dropna()
    
    if modeling_df.empty:
        print("❌ Aucune donnée valide pour la modélisation")
        return None, None, None, None, None
    
    X = modeling_df[feature_columns]
    y = modeling_df[target_column]
    
    print(f"✅ Données de modélisation: {X.shape[0]} échantillons, {X.shape[1]} features")
    
    # Split train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"   - Train: {X_train.shape[0]} échantillons")
    print(f"   - Test:  {X_test.shape[0]} échantillons")
    
    return X_train, X_test, y_train, y_test, feature_columns

def train_models(X_train, X_test, y_train, y_test, feature_columns):
    """
    Entraîne et évalue plusieurs modèles
    """
    print("\n🧠 ENTRAÎNEMENT DES MODÈLES")
    print("=" * 50)
    
    models = {
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
        'Régression Linéaire': LinearRegression()
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"\n🔧 Entraînement: {name}")
        
        # Entraînement
        model.fit(X_train, y_train)
        
        # Prédictions
        y_pred = model.predict(X_test)
        
        # Évaluation
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        results[name] = {
            'model': model,
            'mae': mae,
            'r2': r2,
            'predictions': y_pred
        }
        
        print(f"   - MAE: {mae:.4f}")
        print(f"   - R²:  {r2:.4f}")
        
        # Importance des features (pour Random Forest)
        if name == 'Random Forest':
            feature_importance = pd.DataFrame({
                'feature': feature_columns,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            print(f"\n📊 IMPORTANCE DES FEATURES ({name}):")
            for _, row in feature_importance.head().iterrows():
                print(f"   - {row['feature']}: {row['importance']:.3f}")
            
            # Visualisation importance des features
            plt.figure(figsize=(10, 6))
            sns.barplot(data=feature_importance.head(10), x='importance', y='feature')
            plt.title(f'Top 10 Features les plus importantes - {name}')
            plt.tight_layout()
            plt.savefig(f'analysis/feature_importance_{name.replace(" ", "_")}.png', 
                       dpi=300, bbox_inches='tight')
            plt.show()
    
    return results

def predict_next_season(results, df, feature_columns):
    """
    Prédit les besoins pour la prochaine saison - VERSION CORRIGÉE
    """
    print("\n🔮 PRÉDICTION POUR LA PROCHAINE SAISON")
    print("=" * 50)
    
    # Utiliser le meilleur modèle
    best_model_name = max(results.keys(), key=lambda x: results[x]['r2'])
    best_model = results[best_model_name]['model']
    
    print(f"🎯 Utilisation du modèle: {best_model_name} (R²: {results[best_model_name]['r2']:.3f})")
    
    # Préparer les données pour la prédiction
    latest_year = df['annee'].max()
    
    # Créer un dataset pour la prédiction (moyennes par département)
    prediction_data = df[df['annee'] == latest_year].copy()
    
    if prediction_data.empty:
        print("❌ Données insuffisantes pour la prédiction")
        return None
    
    # Vérifier que toutes les features sont disponibles
    missing_features = [col for col in feature_columns if col not in prediction_data.columns]
    if missing_features:
        print(f"❌ Features manquantes: {missing_features}")
        return None
    
    # Préparer les features
    X_pred = prediction_data[feature_columns]
    
    # Faire les prédictions
    predictions = best_model.predict(X_pred)
    
    # Ajouter les prédictions au dataframe
    prediction_data = prediction_data.copy()
    prediction_data['prediction_urgences'] = predictions
    
    # Calculer la variation prédite si possible
    if 'taux_de_passages_aux_urgences_pour_grippe' in prediction_data.columns:
        prediction_data['variation_predite'] = (
            prediction_data['prediction_urgences'] - 
            prediction_data['taux_de_passages_aux_urgences_pour_grippe']
        )
    
    # Identifier les zones à risque
    risk_threshold = prediction_data['prediction_urgences'].quantile(0.75)
    high_risk_zones = prediction_data[prediction_data['prediction_urgences'] > risk_threshold]
    
    # Chercher la colonne département
    dept_col = None
    for col in ['departement', 'departement_vacc', 'departement_urg']:
        if col in high_risk_zones.columns:
            dept_col = col
            break
    
    print(f"\n🚨 ZONES À RISQUE ÉLEVÉ (prédiction > {risk_threshold:.3f}):")
    
    if dept_col:
        # Afficher avec le nom du département
        display_cols = [dept_col, 'prediction_urgences']
        if 'variation_predite' in high_risk_zones.columns:
            display_cols.append('variation_predite')
        
        print(high_risk_zones[display_cols].sort_values('prediction_urgences', ascending=False).head(10))
    else:
        # Afficher sans le nom du département
        display_cols = ['prediction_urgences']
        if 'variation_predite' in high_risk_zones.columns:
            display_cols.append('variation_predite')
        
        print(high_risk_zones[display_cols].sort_values('prediction_urgences', ascending=False).head(10))
    
    # Visualisation des prédictions
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 2, 1)
    if 'grippe_65_ans_et_plus' in prediction_data.columns:
        plt.scatter(prediction_data['grippe_65_ans_et_plus'], prediction_data['prediction_urgences'], 
                   alpha=0.6, c=prediction_data['prediction_urgences'], cmap='Reds')
        plt.xlabel('Couverture vaccinale 65+ ans (%)')
        plt.ylabel('Prédiction urgences')
        plt.title('Prédiction vs Couverture Vaccinale')
        plt.colorbar(label='Prédiction urgences')
    else:
        plt.text(0.5, 0.5, 'Données vaccination\nmanquantes', 
                ha='center', va='center', transform=plt.gca().transAxes)
    
    plt.subplot(2, 2, 2)
    prediction_data['prediction_urgences'].hist(bins=30, alpha=0.7, color='red')
    plt.axvline(risk_threshold, color='black', linestyle='--', label='Seuil risque')
    plt.xlabel('Prédiction taux urgences')
    plt.ylabel('Nombre de départements')
    plt.title('Distribution des Prédictions')
    plt.legend()
    
    plt.subplot(2, 2, 3)
    if dept_col and len(high_risk_zones) > 0:
        high_risk_display = high_risk_zones.sort_values('prediction_urgences', ascending=False).head(10)
        # Tronquer les noms longs
        truncated_names = [name[:15] + '...' if len(str(name)) > 15 else str(name) 
                         for name in high_risk_display[dept_col]]
        
        plt.barh(range(len(truncated_names)), high_risk_display['prediction_urgences'], color='red')
        plt.yticks(range(len(truncated_names)), truncated_names)
        plt.xlabel('Prédiction taux urgences')
        plt.title('Top 10 Départements à Risque')
    else:
        plt.text(0.5, 0.5, 'Aucun département\nà risque identifié', 
                ha='center', va='center', transform=plt.gca().transAxes)
    
    plt.tight_layout()
    plt.savefig('analysis/predictions_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return prediction_data

def generate_recommendations(prediction_data, results):
    """
    Génère des recommandations basées sur l'analyse
    """
    print("\n💡 RECOMMANDATIONS POUR LA STRATÉGIE VACCINALE")
    print("=" * 50)
    
    if prediction_data is None:
        print("❌ Données insuffisantes pour les recommandations")
        return
    
    # Chercher la colonne département
    dept_col = None
    for col in ['departement', 'departement_vacc', 'departement_urg']:
        if col in prediction_data.columns:
            dept_col = col
            break
    
    # 1. Identification des zones prioritaires
    if dept_col:
        high_risk = prediction_data.nlargest(5, 'prediction_urgences')
        low_vaccination = prediction_data.nsmallest(5, 'grippe_65_ans_et_plus')
        
        print("🎯 DÉPARTEMENTS PRIORITAIRES:")
        print("   - Plus haut risque d'urgences:")
        for _, row in high_risk.iterrows():
            print(f"     • {row[dept_col]}: {row['prediction_urgences']:.3f} (prédiction)")
        
        print("\n   - Plus faible couverture vaccinale:")
        for _, row in low_vaccination.iterrows():
            print(f"     • {row[dept_col]}: {row['grippe_65_ans_et_plus']:.1f}%")
    else:
        print("🎯 ANALYSE DES RISQUES:")
        high_risk_values = prediction_data.nlargest(5, 'prediction_urgences')['prediction_urgences']
        print("   - Plus hauts risques d'urgences (valeurs):")
        for i, risk in enumerate(high_risk_values, 1):
            print(f"     • Risque {i}: {risk:.3f}")
    
    # 2. Impact potentiel de l'amélioration vaccinale
    if 'grippe_65_ans_et_plus' in prediction_data.columns:
        avg_coverage = prediction_data['grippe_65_ans_et_plus'].mean()
        target_coverage = avg_coverage + 5  # Objectif: +5%
        
        print(f"\n📈 OBJECTIF: Augmenter la couverture de {avg_coverage:.1f}% à {target_coverage:.1f}%")
    
    # 3. Recommandations générales
    print("\n💡 RECOMMANDATIONS STRATÉGIQUES:")
    print("   1. Cibler les campagnes de vaccination dans les départements à risque")
    print("   2. Renforcer la communication dans les zones à faible couverture")
    print("   3. Anticiper les besoins en ressources hospitalières")
    print("   4. Surveillance renforcée pendant les pics saisonniers")

def main():
    """
    Script principal d'analyse et modélisation
    """
    print("🚀 DÉMARRAGE DE L'ANALYSE ET MODÉLISATION")
    print("=" * 60)
    
    # Créer le dossier d'analyse
    os.makedirs('analysis', exist_ok=True)
    
    # 1. Charger les données
    df = load_cleaned_data()
    if df is None:
        return
    
    # 2. Analyse exploratoire
    df = exploratory_analysis(df)
    
    # 3. Préparation pour la modélisation
    X_train, X_test, y_train, y_test, feature_columns = prepare_modeling_data(df)
    
    if X_train is None:
        return
    
    # 4. Entraînement des modèles
    results = train_models(X_train, X_test, y_train, y_test, feature_columns)
    
    # 5. Prédictions
    prediction_data = predict_next_season(results, df, feature_columns)
    
    # 6. Recommandations
    generate_recommendations(prediction_data, results)
    
    print("\n🎉 ANALYSE TERMINÉE!")
    print("📊 Résultats sauvegardés dans le dossier 'analysis/'")

if __name__ == "__main__":
    main()