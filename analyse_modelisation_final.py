import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
import warnings
import os

warnings.filterwarnings('ignore')  # warning off

# Feature engineering 
def advanced_feature_engineering(df):
    print("⚙️ On bricole des features avancées, c'est parti !")
    df_enhanced = df.copy()

    #Tendance temporelle
    if 'annee' in df.columns:
        for col in ['grippe_65_ans_et_plus', 'grippe_moins_de_65_ans_à_risque']:
            if col in df.columns:
                nat_avg = df.groupby('annee')[col].transform('mean')
                df_enhanced[f'{col}_ecart_national'] = df[col] - nat_avg

    # Features combinées
    if 'grippe_65_ans_et_plus' in df.columns and 'grippe_moins_de_65_ans_à_risque' in df.columns:
        df_enhanced['couverture_globale_estimee'] = (
            df['grippe_65_ans_et_plus'] * 0.6 + df['grippe_moins_de_65_ans_à_risque'] * 0.4
        )

    # Catégorisation: on classe les départements
    if 'grippe_65_ans_et_plus' in df.columns:
        df_enhanced['niveau_couverture'] = pd.cut(
            df['grippe_65_ans_et_plus'],
            bins=[0, 30, 50, 70, 100],
            labels=['Très faible', 'Faible', 'Moyen', 'Élevé']
        )
        df_enhanced['niveau_couverture_code'] = df_enhanced['niveau_couverture'].cat.codes

    #  Moyenne régionale
    if 'region_code' in df.columns:
        reg_avg = df.groupby('region_code')['grippe_65_ans_et_plus'].transform('mean')
        df_enhanced['couverture_moyenne_region'] = reg_avg

    print(f"✅ Features ajoutées: {[col for col in df_enhanced.columns if col not in df.columns]}")
    return df_enhanced

# Modélisation
def improved_modeling(df):
    print("\n🤖 On attaque la modélisation, croisons les doigts !")
    print("=" * 50)

    df_enhanced = advanced_feature_engineering(df)
    target_column = 'taux_de_passages_aux_urgences_pour_grippe'

    # On sélectionne les features qui nous semblent utiles
    base_features = ['grippe_65_ans_et_plus', 'grippe_moins_de_65_ans_à_risque', 'annee']
    advanced_features = [col for col in df_enhanced.columns if any(x in col for x in [
        'ecart_national', 'couverture_globale', 'niveau_couverture_code', 'couverture_moyenne_region'
    ])]
    feature_columns = base_features + advanced_features
    feature_columns = [col for col in feature_columns if col in df_enhanced.columns]

    print(f"🎯 Cible: {target_column}")
    print(f"📊 Features retenues: {feature_columns}")

    modeling_df = df_enhanced[feature_columns + [target_column]].dropna()
    if modeling_df.empty:
        print("❌ Pas de données valides, rip...")
        return None, None, None

    X = modeling_df[feature_columns]
    y = modeling_df[target_column]

    # Normalisation
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print(f"✅ Données prêtes: {X.shape[0]} lignes, {X.shape[1]} features")

    # Split train/test, 80 20 
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=modeling_df['annee'] if 'annee' in modeling_df.columns else None
    )

    # On teste plusieurs modèles
    models = {
        'Random Forest': RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
        'Régression Linéaire': LinearRegression()
    }

    results = {}

    for name, model in models.items():
        print(f"\n🔧 Entraînement du modèle: {name}")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        cv_scores = cross_val_score(model, X_scaled, y, cv=5, scoring='r2')
        results[name] = {
            'model': model,
            'mae': mae,
            'r2': r2,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'predictions': y_pred,
            'feature_columns': feature_columns,
            'scaler': scaler
        }
        print(f"   - MAE: {mae:.4f}")
        print(f"   - R²:  {r2:.4f}")
        print(f"   - R² CV (5-fold): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

        # Importance des features, pour les modèles qui le permettent
        if hasattr(model, 'feature_importances_'):
            feat_imp = pd.DataFrame({
                'feature': feature_columns,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
            print(f"\n📊 TOP 5 FEATURES ({name}):")
            for _, row in feat_imp.head(5).iterrows():
                print(f"   - {row['feature']}: {row['importance']:.3f}")

    return results, df_enhanced, feature_columns

# Analyse des corrélations, version "on cherche les bugs"
def analyze_failed_correlations(df):
    print("\n🔍 On regarde pourquoi les corrélations sont nulles ou bizarres")
    print("=" * 50)
    print("📊 Distribution des données:")
    print(f" - Couverture 65+: {df['grippe_65_ans_et_plus'].describe()}")
    print(f" - Urgences: {df['taux_de_passages_aux_urgences_pour_grippe'].describe()}")

    # Par année, histoire de voir si ça change
    if 'annee' in df.columns:
        print("\n📅 Par année:")
        yearly_corr = df.groupby('annee').apply(
            lambda x: x['grippe_65_ans_et_plus'].corr(x['taux_de_passages_aux_urgences_pour_grippe'])
        )
        print(yearly_corr)

    # Outliers: on les repère visuellement, c'est plus simple
    plt.figure(figsize=(15, 5))
    plt.subplot(1, 3, 1)
    plt.scatter(df['grippe_65_ans_et_plus'], df['taux_de_passages_aux_urgences_pour_grippe'], alpha=0.6)
    plt.xlabel('Couverture 65+ (%)')
    plt.ylabel('Urgences')
    plt.title('Vaccination vs Urgences')

    plt.subplot(1, 3, 2)
    df['grippe_65_ans_et_plus'].hist(bins=30, alpha=0.7)
    plt.xlabel('Couverture 65+ (%)')
    plt.ylabel('Fréquence')
    plt.title('Distribution Vaccination')

    plt.subplot(1, 3, 3)
    df['taux_de_passages_aux_urgences_pour_grippe'].hist(bins=30, alpha=0.7, color='red')
    plt.xlabel('Urgences')
    plt.ylabel('Fréquence')
    plt.title('Distribution Urgences')

    plt.tight_layout()
    plt.savefig('analysis/data_distribution_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

# Recommandations stratégiques, version "conseils du chef"
def generate_strategic_recommendations(df, results):
    print("\n💡 Conseils stratégiques, à suivre ou pas !")
    print("=" * 60)

    # DOM-TOM: on regarde si ça va ou pas
    dom_tom = ['Martinique', 'Guadeloupe', 'Guyane', 'La Réunion', 'Mayotte']
    dom_tom_data = df[df['departement_vacc'].isin(dom_tom)]
    if not dom_tom_data.empty:
        print("\n🎯 DOM-TOM:")
        for _, row in dom_tom_data.iterrows():
            print(f"   • {row['departement_vacc']}:")
            print(f"     - Couverture: {row['grippe_65_ans_et_plus']:.1f}%")
            print(f"     - Urgences: {row['taux_de_passages_aux_urgences_pour_grippe']:.1f}")

    # Île-de-France: on fait le point
    idf = ['Paris', 'Seine-et-Marne', 'Yvelines', 'Essonne', 'Hauts-de-Seine', 'Seine-Saint-Denis', 'Val-de-Marne', "Val-d'Oise"]
    idf_data = df[df['departement_vacc'].isin(idf)]
    if not idf_data.empty:
        print("\n🏙️  Île-de-France:")
        avg_cov_idf = idf_data['grippe_65_ans_et_plus'].mean()
        avg_urg_idf = idf_data['taux_de_passages_aux_urgences_pour_grippe'].mean()
        print(f"   • Couverture moyenne: {avg_cov_idf:.1f}%")
        print(f"   • Urgences moyennes: {avg_urg_idf:.1f}")

    # Catégories d'action
    print("\n🎯 PLAN D'ACTION:")
    print("\n1. 🔴 URGENCE ABSOLUE (Couverture < 30%):")
    tres_faible = df[df['grippe_65_ans_et_plus'] < 30]
    for _, row in tres_faible.iterrows():
        print(f"   • {row['departement_vacc']}: {row['grippe_65_ans_et_plus']:.1f}%")

    print("\n2. 🟠 PRIORITÉ ÉLEVÉE (Couverture 30-45%):")
    faible = df[(df['grippe_65_ans_et_plus'] >= 30) & (df['grippe_65_ans_et_plus'] < 45)]
    for _, row in faible.iterrows():
        print(f"   • {row['departement_vacc']}: {row['grippe_65_ans_et_plus']:.1f}%")

    print("\n3. 🟡 SURVEILLANCE (Urgences élevées malgré bonne couverture):")
    haut_risque = df[
        (df['taux_de_passages_aux_urgences_pour_grippe'] > df['taux_de_passages_aux_urgences_pour_grippe'].quantile(0.75)) &
        (df['grippe_65_ans_et_plus'] > 50)
    ]
    for _, row in haut_risque.iterrows():
        print(f"   • {row['departement_vacc']}: {row['grippe_65_ans_et_plus']:.1f}% vacc, {row['taux_de_passages_aux_urgences_pour_grippe']:.1f} urgences")

# Main, 
def main():
    print("🚀 On lance l'analyse améliorée!")
    print("=" * 60)
    df = pd.read_csv("cleaned_data/merged_vaccination_emergency.csv")
    print(f"✅ Données chargées: {df.shape}")

    analyze_failed_correlations(df)
    results, df_enhanced, feature_columns = improved_modeling(df)
    if results is None:
        return
    generate_strategic_recommendations(df, results)
    print("\n🎉 Analyse terminée !")

if __name__ == "__main__":
    main()
