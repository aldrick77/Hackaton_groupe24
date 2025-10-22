import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import requests
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# Configuration avancée
st.set_page_config(
    page_title="Hackaton Grippe - Stratégie Vaccinale Intelligente",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Style personnalisé
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #1f77b4;
    }
    .alert-critical {
        background-color: #ff4b4b;
        color: white;
        padding: 0.5rem;
        border-radius: 5px;
        margin: 0.5rem 0;
    }
    .section-header {
        border-bottom: 2px solid #1f77b4;
        padding-bottom: 0.5rem;
        margin-bottom: 1rem;
    }
    .risk-high {
        background-color: #ff6b6b;
        color: white;
        padding: 0.5rem;
        border-radius: 5px;
        text-align: center;
        font-weight: bold;
    }
    .risk-medium {
        background-color: #ffd93d;
        color: black;
        padding: 0.5rem;
        border-radius: 5px;
        text-align: center;
        font-weight: bold;
    }
    .risk-low {
        background-color: #6bcf7f;
        color: white;
        padding: 0.5rem;
        border-radius: 5px;
        text-align: center;
        font-weight: bold;
    }
    .region-good {
        background-color: #d4edda;
        padding: 0.5rem;
        border-radius: 5px;
        margin: 0.25rem 0;
    }
    .region-warning {
        background-color: #fff3cd;
        padding: 0.5rem;
        border-radius: 5px;
        margin: 0.25rem 0;
    }
    .region-critical {
        background-color: #f8d7da;
        padding: 0.5rem;
        border-radius: 5px;
        margin: 0.25rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Chargement des données
@st.cache_data
def load_data():
    try:
        # Essayer d'abord la version mensuelle (recommandée)
        df = pd.read_csv("cleaned_data/merged_monthly_dashboard.csv")
        st.success("✅ Données mensuelles chargées (optimisées pour le dashboard)")
        return df
    except FileNotFoundError:
        try:
            # Fallback sur les données détaillées
            df = pd.read_csv("cleaned_data/merged_detailed.csv")
            st.warning("⚠️ Données détaillées chargées (version mensuelle recommandée)")
            return df
        except FileNotFoundError:
            st.error("""
            ❌ Aucun fichier de données trouvé. Exécutez d'abord le script de nettoyage.
            
            Fichiers recherchés:
            - cleaned_data/merged_monthly_dashboard.csv (recommandé)
            - cleaned_data/merged_detailed.csv
            """)
            return pd.DataFrame()

@st.cache_data
def load_geojson():
    """Charge le GeoJSON des départements français"""
    try:
        url = "https://france-geojson.gregoiredavid.fr/repo/departements.geojson"
        response = requests.get(url)
        return response.json()
    except:
        st.error("Impossible de charger la carte de France")
        return None

# Fonctions de prédiction améliorées
@st.cache_data
def create_target_variable(df):
    """
    Crée une variable cible significative pour la prédiction
    """
    if df.empty:
        return df
    
    df_target = df.copy()
    
    # Normaliser les noms de colonnes pour plus de robustesse
    colonne_departement = None
    for col in df_target.columns:
        if 'departement' in col.lower() and 'code' in col.lower():
            colonne_departement = col
            break
    if not colonne_departement:
        colonne_departement = 'departement' if 'departement' in df_target.columns else df_target.columns[0]
    
    colonne_annee = 'annee' if 'annee' in df_target.columns else 'year' if 'year' in df_target.columns else df_target.columns[1]
    
    # Trier par département et année
    df_target = df_target.sort_values([colonne_departement, colonne_annee])
    
    # STRATÉGIE 1: Prédire si un département deviendra à risque l'année suivante
    df_target['cible_risque_futur'] = False
    
    for dept in df_target[colonne_departement].unique():
        dept_data = df_target[df_target[colonne_departement] == dept].sort_values(colonne_annee)
        
        for i in range(len(dept_data)-1):
            current_idx = dept_data.index[i]
            next_idx = dept_data.index[i+1]
            
            current_urgences = dept_data.loc[current_idx, 'taux_de_passages_aux_urgences_pour_grippe']
            next_urgences = dept_data.loc[next_idx, 'taux_de_passages_aux_urgences_pour_grippe']
            
            # Définition du risque : urgences > 1000
            current_risque = current_urgences > 1000
            next_risque = next_urgences > 1000
            
            # Cible : pas à risque cette année mais à risque l'année prochaine
            if not current_risque and next_risque:
                df_target.loc[current_idx, 'cible_risque_futur'] = True
    
    # STRATÉGIE 2: Calculer la variation des urgences
    df_target['variation_urgences_futur'] = 0.0
    
    for dept in df_target[colonne_departement].unique():
        dept_data = df_target[df_target[colonne_departement] == dept].sort_values(colonne_annee)
        
        for i in range(len(dept_data)-1):
            current_idx = dept_data.index[i]
            next_idx = dept_data.index[i+1]
            
            current_urgences = dept_data.loc[current_idx, 'taux_de_passages_aux_urgences_pour_grippe']
            next_urgences = dept_data.loc[next_idx, 'taux_de_passages_aux_urgences_pour_grippe']
            
            if current_urgences > 0:  # Éviter la division par zéro
                variation = ((next_urgences - current_urgences) / current_urgences) * 100
                df_target.loc[current_idx, 'variation_urgences_futur'] = variation
    
    # STRATÉGIE 3: Classification des tendances
    conditions = [
        df_target['variation_urgences_futur'] > 20,
        df_target['variation_urgences_futur'] < -20,
        (df_target['variation_urgences_futur'] >= -20) & (df_target['variation_urgences_futur'] <= 20)
    ]
    choices = ['Fortement croissant', 'Fortement décroissant', 'Stable']
    df_target['tendance_futur'] = np.select(conditions, choices, default='Stable')
    
    return df_target

@st.cache_resource
def train_risk_predictor(_df_target):
    """
    Entraîne un modèle pour prédire les zones à risque futur
    """
    if _df_target.empty:
        return None, None, 0
    
    # Features pour la prédiction
    feature_columns = [
        'grippe_65_ans_et_plus', 
        'grippe_moins_de_65_ans_à_risque',
        'taux_de_passages_aux_urgences_pour_grippe',
        'annee'
    ]
    
    # Vérifier que les colonnes existent
    feature_columns = [col for col in feature_columns if col in _df_target.columns]
    
    # Préparer les données
    model_data = _df_target[feature_columns + ['cible_risque_futur']].dropna()
    
    if len(model_data) < 10:  # Trop peu de données
        return None, None, 0
    
    X = model_data[feature_columns]
    y = model_data['cible_risque_futur']
    
    # Vérifier qu'il y a des cas positifs
    if y.sum() < 2:  # Au moins 2 cas de risque futur
        return None, None, 0
    
    # Entraîner le modèle
    try:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
        model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
        model.fit(X_train, y_train)
        
        # Évaluation
        accuracy = model.score(X_test, y_test)
        
        return model, feature_columns, accuracy
    except Exception as e:
        st.error(f"Erreur lors de l'entraînement: {e}")
        return None, None, 0

def get_meaningful_predictions(department, year, _df_target, model, feature_columns):
    """
    Retourne des prédictions utiles et interprétables
    """
    if model is None:
        return {"statut": "erreur", "message": "Modèle non disponible"}
    
    # Trouver la colonne département
    colonne_departement = None
    for col in _df_target.columns:
        if 'departement' in col.lower():
            colonne_departement = col
            break
    
    if not colonne_departement:
        return {"statut": "erreur", "message": "Colonne département non trouvée"}
    
    # Données du département pour l'année sélectionnée
    dept_data = _df_target[
        (_df_target[colonne_departement] == department) & 
        (_df_target['annee'] == year)
    ]
    
    if dept_data.empty:
        return {"statut": "erreur", "message": "Données non disponibles pour cette sélection"}
    
    # Préparer les features pour la prédiction
    try:
        features = dept_data[feature_columns].iloc[0].values.reshape(1, -1)
        
        # Prédiction du risque
        risque_prob = model.predict_proba(features)[0][1]  # Probabilité de devenir à risque
        prediction_risque = model.predict(features)[0]
        
        # Données actuelles
        urgences_actuelles = dept_data['taux_de_passages_aux_urgences_pour_grippe'].iloc[0]
        couverture_actuelle = dept_data['grippe_65_ans_et_plus'].iloc[0] if 'grippe_65_ans_et_plus' in dept_data.columns else 0
        
        # Déterminer le niveau d'alerte
        if risque_prob > 0.7:
            niveau_alerte = "ÉLEVÉ"
            couleur_alerte = "🔴"
        elif risque_prob > 0.4:
            niveau_alerte = "MODÉRÉ"
            couleur_alerte = "🟠"
        else:
            niveau_alerte = "FAIBLE"
            couleur_alerte = "🟢"
        
        # Générer la recommandation prioritaire
        recommandation = get_priority_recommendation(risque_prob, urgences_actuelles, couverture_actuelle)
        
        return {
            "statut": "succès",
            "probabilite_risque_futur": risque_prob * 100,
            "prediction_risque": prediction_risque,
            "urgences_actuelles": urgences_actuelles,
            "couverture_actuelle": couverture_actuelle,
            "niveau_alerte": niveau_alerte,
            "couleur_alerte": couleur_alerte,
            "recommandation_prioritaire": recommandation,
            "seuil_risque": 1000  # Seuil utilisé pour définir le risque
        }
        
    except Exception as e:
        return {"statut": "erreur", "message": f"Erreur de prédiction: {e}"}

def get_priority_recommendation(risque_prob, urgences, couverture):
    """Génère des recommandations prioritaires basées sur l'analyse de risque"""
    if risque_prob > 0.7 and couverture < 45:
        return "🔴 ACTION IMMÉDIATE: Campagne vaccination urgente + préparation hospitalière"
    elif risque_prob > 0.7:
        return "🟠 RENFORCEMENT: Préparation capacités hospitalières"
    elif couverture < 45:
        return "🟡 CIBLAGE: Campagne vaccination préventive"
    elif urgences > 1000:
        return "🔍 SURVEILLANCE: Monitoring renforcé des urgences"
    else:
        return "✅ MAINTIEN: Stratégie actuelle adaptée"

def calculate_performance_score(department, year, _df_target):
    """Calcule un score de performance 0-100"""
    if _df_target.empty:
        return 50
    
    # Trouver la colonne département
    colonne_departement = None
    for col in _df_target.columns:
        if 'departement' in col.lower():
            colonne_departement = col
            break
    
    if not colonne_departement:
        return 50
    
    dept_data = _df_target[(_df_target[colonne_departement] == department) & (_df_target['annee'] == year)]
    if dept_data.empty:
        return 50
    
    score = 50  # Score de base
    
    # Bonus pour bonne couverture
    if 'grippe_65_ans_et_plus' in dept_data.columns:
        couverture = dept_data['grippe_65_ans_et_plus'].iloc[0]
        if couverture > 60:
            score += 30
        elif couverture > 50:
            score += 15
        elif couverture < 30:
            score -= 20
    
    # Malus pour urgences élevées
    if 'taux_de_passages_aux_urgences_pour_grippe' in dept_data.columns:
        urgences = dept_data['taux_de_passages_aux_urgences_pour_grippe'].iloc[0]
        if urgences > 1500:
            score -= 25
        elif urgences > 1000:
            score -= 15
    
    return max(0, min(100, score))

def create_interactive_map(year, selected_dept=None, _df_target=None):
    """Crée la carte interactive"""
    if _df_target is None or _df_target.empty or geojson_data is None:
        return go.Figure()
    
    # Trouver la colonne département
    colonne_departement = None
    for col in _df_target.columns:
        if 'departement' in col.lower() and 'code' in col.lower():
            colonne_departement = col
            break
    if not colonne_departement:
        for col in _df_target.columns:
            if 'departement' in col.lower():
                colonne_departement = col
                break
    
    map_data = _df_target[_df_target['annee'] == year].copy()
    
    # Créer la carte
    fig = px.choropleth_mapbox(
        map_data,
        geojson=geojson_data,
        locations=colonne_departement,
        featureidkey="properties.code",
        color='taux_de_passages_aux_urgences_pour_grippe',
        color_continuous_scale='Reds',
        range_color=[map_data['taux_de_passages_aux_urgences_pour_grippe'].quantile(0.05), 
                    map_data['taux_de_passages_aux_urgences_pour_grippe'].quantile(0.95)],
        mapbox_style="carto-positron",
        zoom=4.5,
        center={"lat": 46.8, "lon": 2.5},
        opacity=0.8,
        hover_name=colonne_departement,
        hover_data={
            'grippe_65_ans_et_plus': ':.1f',
            'taux_de_passages_aux_urgences_pour_grippe': ':.0f'
        },
        title=f"Taux d'Urgences Grippe par Département - {year}"
    )
    
    # Mettre en évidence le département sélectionné
    if selected_dept:
        selected_data = map_data[map_data[colonne_departement] == selected_dept]
        if not selected_data.empty:
            fig.add_trace(go.Choroplethmapbox(
                geojson=geojson_data,
                locations=[selected_dept],
                z=[100],  # Valeur haute pour la surbrillance
                featureidkey="properties.code",
                colorscale=[[0, 'yellow'], [1, 'yellow']],
                showscale=False,
                marker_opacity=0.5
            ))
    
    fig.update_layout(
        height=600,
        margin={"r": 0, "t": 40, "l": 0, "b": 0}
    )
    
    return fig

# NOUVELLES FONCTIONS POUR LE CLASSEMENT REGIONAL
def get_top_bottom_coverage_regions(_df, year):
    """Retourne les 10 régions avec le plus et le moins de couverture vaccinale"""
    if _df.empty or 'region' not in _df.columns or 'grippe_65_ans_et_plus' not in _df.columns:
        return pd.DataFrame(), pd.DataFrame()
    
    # Agrégation par région et année
    regional_data = _df[_df['annee'] == year].groupby('region').agg({
        'grippe_65_ans_et_plus': 'mean',
        'taux_de_passages_aux_urgences_pour_grippe': 'mean',
        'departement': 'count'  # Nombre de départements par région
    }).reset_index()
    
    # Top 10 meilleures couvertures
    top_coverage = regional_data.nlargest(10, 'grippe_65_ans_et_plus')[['region', 'grippe_65_ans_et_plus', 'taux_de_passages_aux_urgences_pour_grippe']]
    bottom_coverage = regional_data.nsmallest(10, 'grippe_65_ans_et_plus')[['region', 'grippe_65_ans_et_plus', 'taux_de_passages_aux_urgences_pour_grippe']]
    
    return top_coverage, bottom_coverage

def get_top_emergency_regions(_df, year):
    """Retourne les 10 régions avec le plus de passages aux urgences"""
    if _df.empty or 'region' not in _df.columns or 'taux_de_passages_aux_urgences_pour_grippe' not in _df.columns:
        return pd.DataFrame()
    
    regional_data = _df[_df['annee'] == year].groupby('region').agg({
        'taux_de_passages_aux_urgences_pour_grippe': 'mean',
        'grippe_65_ans_et_plus': 'mean',
        'departement': 'count'
    }).reset_index()
    
    top_emergencies = regional_data.nlargest(10, 'taux_de_passages_aux_urgences_pour_grippe')[['region', 'taux_de_passages_aux_urgences_pour_grippe', 'grippe_65_ans_et_plus']]
    
    return top_emergencies

def create_coverage_comparison_chart(top_coverage, bottom_coverage, selected_year):
    """Crée un graphique comparatif des couvertures régionales"""
    if top_coverage.empty or bottom_coverage.empty:
        return go.Figure()
    
    # Préparer les données
    top_coverage['type'] = 'Meilleures couvertures'
    bottom_coverage['type'] = 'Moins bonnes couvertures'
    
    combined_data = pd.concat([top_coverage, bottom_coverage])
    
    fig = px.bar(
        combined_data,
        x='grippe_65_ans_et_plus',
        y='region',
        color='type',
        orientation='h',
        color_discrete_map={
            'Meilleures couvertures': '#2ecc71',
            'Moins bonnes couvertures': '#e74c3c'
        },
        title=f"Top 10 Régions - Couverture Vaccinale Grippe {selected_year}",
        labels={
            'grippe_65_ans_et_plus': 'Couverture vaccinale (%)',
            'region': 'Région'
        }
    )
    
    fig.update_layout(
        height=500,
        showlegend=True,
        yaxis={'categoryorder': 'total ascending'}
    )
    
    return fig

def create_emergency_ranking_chart(top_emergencies, selected_year):
    """Crée un graphique du classement des urgences par région"""
    if top_emergencies.empty:
        return go.Figure()
    
    fig = px.bar(
        top_emergencies,
        x='taux_de_passages_aux_urgences_pour_grippe',
        y='region',
        orientation='h',
        color='taux_de_passages_aux_urgences_pour_grippe',
        color_continuous_scale='Reds',
        title=f"Top 10 Régions - Taux d'Urgences Grippe {selected_year}",
        labels={
            'taux_de_passages_aux_urgences_pour_grippe': "Taux d'urgences",
            'region': 'Région'
        },
        hover_data=['grippe_65_ans_et_plus']
    )
    
    fig.update_layout(
        height=500,
        yaxis={'categoryorder': 'total ascending'}
    )
    
    return fig

def get_regional_insights(top_coverage, bottom_coverage, top_emergencies):
    """Génère des insights automatiques basés sur les données régionales"""
    insights = []
    
    # Insight 1: Régions avec forte couverture mais fortes urgences
    high_coverage_high_emergency = top_coverage[top_coverage['taux_de_passages_aux_urgences_pour_grippe'] > 1000]
    if not high_coverage_high_emergency.empty:
        regions_list = ", ".join(high_coverage_high_emergency['region'].head(3).tolist())
        insights.append(f"**Paradoxe détecté** : {len(high_coverage_high_emergency)} région(s) ({regions_list}) ont une bonne couverture mais des urgences élevées")
    
    # Insight 2: Régions avec faible couverture mais faibles urgences
    low_coverage_low_emergency = bottom_coverage[bottom_coverage['taux_de_passages_aux_urgences_pour_grippe'] < 500]
    if not low_coverage_low_emergency.empty:
        regions_list = ", ".join(low_coverage_low_emergency['region'].head(3).tolist())
        insights.append(f"**Opportunité** : {len(low_coverage_low_emergency)} région(s) ({regions_list}) ont une faible couverture mais peu d'urgences - potentiel d'amélioration")
    
    # Insight 3: Meilleure performance globale
    if not top_coverage.empty and not top_emergencies.empty:
        best_performer = top_coverage[top_coverage['taux_de_passages_aux_urgences_pour_grippe'] == top_coverage['taux_de_passages_aux_urgences_pour_grippe'].min()]
        if not best_performer.empty:
            best_region = best_performer.iloc[0]['region']
            coverage = best_performer.iloc[0]['grippe_65_ans_et_plus']
            urgences = best_performer.iloc[0]['taux_de_passages_aux_urgences_pour_grippe']
            insights.append(f"**Performance exemplaire** : {best_region} allie une couverture de {coverage:.1f}% avec seulement {urgences:.0f} urgences")
    
    return insights

# Initialisation des données
df = load_data()
geojson_data = load_geojson()

# Préparation des données pour la prédiction
df_target = create_target_variable(df)
model, feature_columns, model_accuracy = train_risk_predictor(df_target)

# Header personnalisé
st.markdown('<h1 class="main-header">🧠 GrippeScope Pro</h1>', unsafe_allow_html=True)
st.markdown("**Dashboard Intelligent de Stratégie Vaccinale contre la Grippe**")

def main():
    if df.empty:
        st.error("""
        ❌ Données non chargées. Assurez-vous que:
        1. Le fichier `cleaned_data/merged_vaccination_emergency.csv` existe
        2. Vous avez exécuté le script de nettoyage des données
        """)
        return

    # Sidebar avancée
    with st.sidebar:
        st.markdown('<div class="section-header">🎛️ Centre de Contrôle</div>', unsafe_allow_html=True)
        
        # Trouver la colonne département
        colonne_departement = None
        for col in df.columns:
            if 'departement' in col.lower():
                colonne_departement = col
                break
        
        if colonne_departement:
            departments = sorted(df[colonne_departement].dropna().unique())
            default_index = departments.index('Paris') if 'Paris' in departments else 0
            selected_dept = st.selectbox(
                "🔍 Sélectionnez un département",
                options=departments,
                index=default_index
            )
        else:
            st.error("Colonne département non trouvée")
            return
        
        # Sélection d'année
        available_years = sorted(df['annee'].unique(), reverse=True)
        selected_year = st.selectbox("📅 Année d'analyse", options=available_years)
        
        # Section Prédiction Risque Futur
        st.markdown('<div class="section-header">🔮 Prédiction Risque Futur</div>', unsafe_allow_html=True)
        
        if model is not None:
            st.info(f"🤖 Modèle entraîné (Précision: {model_accuracy:.1%})")
            
            # Calculer les prédictions
            predictions = get_meaningful_predictions(selected_dept, selected_year, df_target, model, feature_columns)
            
            if predictions["statut"] == "succès":
                # Afficher la probabilité de risque
                st.metric(
                    "📈 Probabilité risque futur", 
                    f"{predictions['probabilite_risque_futur']:.1f}%",
                    delta=None
                )
                
                # Indicateur visuel du risque
                risque_color_class = {
                    "ÉLEVÉ": "risk-high",
                    "MODÉRÉ": "risk-medium", 
                    "FAIBLE": "risk-low"
                }[predictions['niveau_alerte']]
                
                st.markdown(f'<div class="{risque_color_class}">{predictions["couleur_alerte"]} NIVEAU D\'ALERTE: {predictions["niveau_alerte"]}</div>', unsafe_allow_html=True)
                
                # Recommandation prioritaire
                st.info(f"**💡 Recommandation :** {predictions['recommandation_prioritaire']}")
                
                # Explication
                with st.expander("📊 Comprendre cette prédiction"):
                    st.write(f"""
                    **Seuil de risque :** Urgences > {predictions['seuil_risque']}
                    **Méthodologie :** Analyse des tendances historiques pour prédire si le département risque de dépasser le seuil critique l'année suivante.
                    **Fiabilité :** Modèle Random Forest entraîné sur les données 2019-2024
                    """)
            else:
                st.warning(f"⚠️ {predictions['message']}")
        else:
            st.warning("🤖 Modèle de prédiction non disponible")
            st.info("""
            Le modèle nécessite suffisamment de données historiques 
            pour prédire les risques futurs.
            """)
        
        # Alertes automatiques
        st.markdown('<div class="section-header">🚨 Alertes Actuelles</div>', unsafe_allow_html=True)
        
        dept_data = df_target[(df_target[colonne_departement] == selected_dept) & (df_target['annee'] == selected_year)]
        if not dept_data.empty:
            alerts = []
            data = dept_data.iloc[0]
            
            if data['taux_de_passages_aux_urgences_pour_grippe'] > 1500:
                alerts.append("🔴 CRITIQUE: Urgences > 1500")
            elif data['taux_de_passages_aux_urgences_pour_grippe'] > 1000:
                alerts.append("🟠 ÉLEVÉ: Urgences > 1000")
                
            if 'grippe_65_ans_et_plus' in data and data['grippe_65_ans_et_plus'] < 30:
                alerts.append("🔴 CRITIQUE: Couverture < 30%")
            elif 'grippe_65_ans_et_plus' in data and data['grippe_65_ans_et_plus'] < 45:
                alerts.append("🟠 FAIBLE: Couverture < 45%")
                
            for alert in alerts:
                if "🔴" in alert:
                    st.error(alert)
                else:
                    st.warning(alert)
                    
            if not alerts:
                st.success("✅ Situation sous contrôle")

    # Layout principal en grille
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Carte interactive
        st.markdown('<div class="section-header">🗺️ Carte Stratégique de la France</div>', unsafe_allow_html=True)
        fig = create_interactive_map(selected_year, selected_dept, df_target)
        st.plotly_chart(fig, use_container_width=True)
        
        # Légende
        st.info("🎨 **Légende :** Département sélectionné en surbrillance jaune • Rouge = Urgences élevées")
    
    with col2:
        # KPI avancés
        st.markdown('<div class="section-header">📊 Tableau de Bord</div>', unsafe_allow_html=True)
        
        # Score de performance
        score = calculate_performance_score(selected_dept, selected_year, df_target)
        st.metric("🏆 Score Performance", f"{score:.0f}/100")
        st.progress(score/100)
        
        # Données détaillées
        dept_data = df_target[(df_target[colonne_departement] == selected_dept) & (df_target['annee'] == selected_year)]
        if not dept_data.empty:
            data = dept_data.iloc[0]
            
            # Comparaison nationale
            national_avg = df_target[df_target['annee'] == selected_year]['grippe_65_ans_et_plus'].mean()
            dept_value = data['grippe_65_ans_et_plus']
            st.metric("📈 Vs Moyenne Nationale", f"{dept_value:.1f}%", f"{(dept_value - national_avg):+.1f}%")
            
            # Données urgentes
            st.metric("🏥 Taux d'urgences", f"{data['taux_de_passages_aux_urgences_pour_grippe']:.0f}")
            
            if 'grippe_moins_de_65_ans_à_risque' in data:
                st.metric("👥 Couverture <65 ans", f"{data['grippe_moins_de_65_ans_à_risque']:.1f}%")
            
            # Tendances
            st.markdown('<div class="section-header">📈 Évolution</div>', unsafe_allow_html=True)
            trend_data = df_target[df_target[colonne_departement] == selected_dept].set_index('annee')['grippe_65_ans_et_plus']
            if not trend_data.empty:
                st.line_chart(trend_data)
            else:
                st.info("Données d'évolution non disponibles")

    # NOUVELLE SECTION : Classement Régional
    st.markdown('<div class="section-header">🏆 Classement Régional - Analyse Comparative</div>', unsafe_allow_html=True)
    
    # Calculer les classements
    top_coverage, bottom_coverage = get_top_bottom_coverage_regions(df_target, selected_year)
    top_emergencies = get_top_emergency_regions(df_target, selected_year)
    
    if not top_coverage.empty and not bottom_coverage.empty and not top_emergencies.empty:
        
        # Layout en 2 colonnes
        col1, col2 = st.columns(2)
        
        with col1:
            # Graphique comparatif couverture
            st.subheader("📊 Classement Couverture Vaccinale")
            coverage_chart = create_coverage_comparison_chart(top_coverage, bottom_coverage, selected_year)
            st.plotly_chart(coverage_chart, use_container_width=True)
            
            # Tableau détaillé top couverture
            with st.expander("📋 Détail Top 10 Meilleures Couvertures"):
                styled_top = top_coverage.style.format({
                    'grippe_65_ans_et_plus': '{:.1f}%',
                    'taux_de_passages_aux_urgences_pour_grippe': '{:.0f}'
                }).background_gradient(subset=['grippe_65_ans_et_plus'], cmap='Greens')
                st.dataframe(styled_top, use_container_width=True)
            
            # Tableau détaillé bottom couverture
            with st.expander("📋 Détail Top 10 Moins Bonnes Couvertures"):
                styled_bottom = bottom_coverage.style.format({
                    'grippe_65_ans_et_plus': '{:.1f}%',
                    'taux_de_passages_aux_urgences_pour_grippe': '{:.0f}'
                }).background_gradient(subset=['grippe_65_ans_et_plus'], cmap='Reds')
                st.dataframe(styled_bottom, use_container_width=True)
        
        with col2:
            # Graphique urgences
            st.subheader("🏥 Classement Taux d'Urgences")
            emergency_chart = create_emergency_ranking_chart(top_emergencies, selected_year)
            st.plotly_chart(emergency_chart, use_container_width=True)
            
            # Tableau détaillé urgences
            with st.expander("📋 Détail Top 10 Urgences"):
                styled_emergencies = top_emergencies.style.format({
                    'taux_de_passages_aux_urgences_pour_grippe': '{:.0f}',
                    'grippe_65_ans_et_plus': '{:.1f}%'
                }).background_gradient(subset=['taux_de_passages_aux_urgences_pour_grippe'], cmap='Reds')
                st.dataframe(styled_emergencies, use_container_width=True)
            
            # Insights automatiques
            st.subheader("💡 Insights Régionaux")
            insights = get_regional_insights(top_coverage, bottom_coverage, top_emergencies)
            
            if insights:
                for insight in insights:
                    if "Paradoxe" in insight:
                        st.warning(insight)
                    elif "Opportunité" in insight:
                        st.success(insight)
                    elif "Performance" in insight:
                        st.info(insight)
            else:
                st.info("Aucun insight spécifique détecté pour cette année")
    
    else:
        st.warning("Données régionales insuffisantes pour le classement")

    # Section analyse prédictive avancée
    if model is not None:
        st.markdown('<div class="section-header">🔍 Analyse Prédictive Avancée</div>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🎯 Départements à Risque Similaires")
            
            # Trouver des départements similaires à risque
            current_data = df_target[(df_target[colonne_departement] == selected_dept) & (df_target['annee'] == selected_year)]
            if not current_data.empty:
                current_couverture = current_data['grippe_65_ans_et_plus'].iloc[0]
                current_urgences = current_data['taux_de_passages_aux_urgences_pour_grippe'].iloc[0]
                
                # Trouver des départements similaires

                similar_depts = df_target[
                    (df_target['annee'] == selected_year) &
                    (df_target[colonne_departement] != selected_dept) &
                    (abs(df_target['grippe_65_ans_et_plus'] - current_couverture) < 10) &
                    (abs(df_target['taux_de_passages_aux_urgences_pour_grippe'] - current_urgences) < 200)
                ]
                
                if not similar_depts.empty:
                    for _, dept in similar_depts.head(3).iterrows():
                        st.write(f"• **{dept[colonne_departement]}**: {dept['grippe_65_ans_et_plus']:.1f}% couverture, {dept['taux_de_passages_aux_urgences_pour_grippe']:.0f} urgences")
                else:
                    st.info("Aucun département avec profil similaire trouvé")
        
        with col2:
            st.subheader("📈 Impact Potentiel des Actions")
            
            # Simulation d'impact
            if not current_data.empty:
                current_couverture = current_data['grippe_65_ans_et_plus'].iloc[0]
                
                if current_couverture < 50:
                    impact = "**Élevé** : +5% de couverture pourrait réduire les urgences de 10-15%"
                elif current_couverture < 60:
                    impact = "**Modéré** : +5% de couverture pourrait réduire les urgences de 5-10%"
                else:
                    impact = "**Faible** : Couverture déjà optimale, focus sur la maintenance"
                
                st.info(impact)

    # Section recommandations avancées
    st.markdown('<div class="section-header">💡 Plan d\'Action Intelligent</div>', unsafe_allow_html=True)
    
    rec_col1, rec_col2, rec_col3 = st.columns(3)
    
    with rec_col1:
        st.subheader("🎯 Priorités Immédiates")
        dept_data = df_target[(df_target[colonne_departement] == selected_dept) & (df_target['annee'] == selected_year)]
        if not dept_data.empty:
            data = dept_data.iloc[0]
            actions = []
            
            if data['taux_de_passages_aux_urgences_pour_grippe'] > 1200:
                actions.append("Renforcer les capacités hospitalières")
            if data['grippe_65_ans_et_plus'] < 45:
                actions.append("Lancer une campagne de vaccination ciblée")
            if 'grippe_moins_de_65_ans_à_risque' in data and data['grippe_moins_de_65_ans_à_risque'] < 40:
                actions.append("Cibler la population <65 ans")
                
            for action in actions[:3]:
                st.info(f"• {action}")

    with rec_col2:
        st.subheader("📅 Plan à Moyen Terme")
        medium_actions = [
            "Développer des partenariats avec les médecins traitants",
            "Améliorer la surveillance épidémiologique locale",
            "Former les professionnels de santé à la vaccination"
        ]
        for action in medium_actions:
            st.success(f"• {action}")
    
    with rec_col3:
        st.subheader("🔍 Surveillance Continue")
        watch_items = [
            "Évolution hebdomadaire des urgences",
            "Taux de couverture vaccinale mensuel", 
            "Alertes sanitaires régionales",
            "Données météorologiques saisonnières"
        ]
        for item in watch_items:
            st.warning(f"• {item}")

    # Footer
    st.markdown("---")
    st.markdown(
        """
        **couverture/urgence grippe en france** - Développé pour le Hackathon Epitech  
        
        **📊 Données sources:** Santé Publique France, IQVIA  
        **🔧 Technologies:** Python, Streamlit, Plotly, Scikit-learn  
        **🎯 Objectif:** Optimisation de la stratégie vaccinale contre la grippe
        **🤖 IA:** Prédiction des risques futurs par Machine Learning
        """
    )

if __name__ == "__main__":
    main()