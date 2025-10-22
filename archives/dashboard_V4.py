import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import requests
from datetime import datetime

# Configuration avancée
st.set_page_config(
    page_title="GrippeScope Pro - Stratégie Vaccinale Intelligente",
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
</style>
""", unsafe_allow_html=True)

# Chargement des données
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("cleaned_data/merged_vaccination_emergency.csv")
        return df
    except FileNotFoundError:
        st.error("❌ Fichier de données non trouvé. Exécutez d'abord le script de nettoyage.")
        return pd.DataFrame()

@st.cache_data
def load_geojson():
    """Charge le GeoJSON des départements français avec DOM-TOM"""
    try:
        # GeoJSON qui inclut les DOM
        url = "https://raw.githubusercontent.com/gregoiredavid/france-geojson/master/departements-avec-outre-mer.geojson"
        response = requests.get(url)
        return response.json()
    except:
        st.error("Impossible de charger la carte de France avec DOM")
        return None

# Initialisation des données
df = load_data()
geojson_data = load_geojson()

# Fonctions helper
def predict_next_season(department, year):
    """Simule une prédiction pour la saison suivante"""
    if df.empty:
        return 0
    dept_data = df[(df['departement_vacc'] == department) & (df['annee'] == year)]
    if dept_data.empty:
        return 0
    current_urgences = dept_data['taux_de_passages_aux_urgences_pour_grippe'].iloc[0]
    # Simulation simple : +10% si couverture < 50%, -5% sinon
    couverture = dept_data['grippe_65_ans_et_plus'].iloc[0] if 'grippe_65_ans_et_plus' in dept_data.columns else 50
    if couverture < 50:
        return current_urgences * 1.1
    else:
        return current_urgences * 0.95

def generate_alerts(department, year):
    """Génère des alertes automatiques"""
    if df.empty:
        return ["Données non disponibles"]
    
    alerts = []
    dept_data = df[(df['departement_vacc'] == department) & (df['annee'] == year)]
    
    if dept_data.empty:
        return ["Aucune donnée pour cette sélection"]
    
    if 'grippe_65_ans_et_plus' in dept_data.columns:
        couverture = dept_data['grippe_65_ans_et_plus'].iloc[0]
        if couverture < 30:
            alerts.append("🔴 CRITIQUE: Couverture < 30%")
        elif couverture < 45:
            alerts.append("🟠 FAIBLE: Couverture < 45%")
    
    if 'taux_de_passages_aux_urgences_pour_grippe' in dept_data.columns:
        urgences = dept_data['taux_de_passages_aux_urgences_pour_grippe'].iloc[0]
        if urgences > 1500:
            alerts.append("🔴 URGENCES: Taux > 1500")
        elif urgences > 1000:
            alerts.append("🟠 URGENCES: Taux > 1000")
    
    if not alerts:
        alerts.append("✅ Situation sous contrôle")
    
    return alerts

def calculate_performance_score(department, year):
    """Calcule un score de performance 0-100"""
    if df.empty:
        return 50
    
    dept_data = df[(df['departement_vacc'] == department) & (df['annee'] == year)]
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

def calculate_trends(department):
    """Calcule les tendances sur les années"""
    if df.empty or 'annee' not in df.columns:
        return pd.Series()
    
    dept_data = df[df['departement_vacc'] == department]
    if dept_data.empty:
        return pd.Series()
    
    trends = dept_data.groupby('annee')['grippe_65_ans_et_plus'].mean()
    return trends

def get_department_center(department_name):
    """Retourne les coordonnées (lat, lon) et le zoom pour chaque département"""
    # Coordonnées des centres des départements (y compris DOM)
    department_centers = {
        # France métropolitaine
        'Paris': (48.8566, 2.3522, 9),
        'Nord': (50.6292, 3.0573, 8),
        'Bouches-du-Rhône': (43.5297, 5.4474, 8),
        'Rhône': (45.7640, 4.8357, 8),
        'Gironde': (44.8378, -0.5792, 8),
        'Haute-Garonne': (43.6047, 1.4442, 8),
        
        # Départements d'outre-mer
        'Martinique': (14.6415, -61.0242, 9),
        'Guadeloupe': (16.2650, -61.5510, 9),
        'Guyane': (4.0000, -53.0000, 6),
        'La Réunion': (-21.1151, 55.5364, 9),
        'Mayotte': (-12.8275, 45.1662, 10),
        
        # Autres départements métropolitains (centres approximatifs)
        'Seine-Saint-Denis': (48.9098, 2.4500, 9),
        'Val-de-Marne': (48.7894, 2.4556, 9),
        'Hauts-de-Seine': (48.8400, 2.2050, 9),
        'Val-d\'Oise': (49.0667, 2.0833, 9),
        'Essonne': (48.5239, 2.2667, 9),
        'Yvelines': (48.8057, 1.8750, 9),
        'Seine-et-Marne': (48.6181, 2.9122, 8),
        'Loire-Atlantique': (47.2181, -1.5528, 8),
        'Morbihan': (47.7500, -2.8333, 8),
        'Ille-et-Vilaine': (48.1173, -1.6778, 8),
        'Finistère': (48.2500, -4.0000, 8),
        'Côtes-d\'Armor': (48.4667, -2.8333, 8),
        'Maine-et-Loire': (47.4667, -0.5500, 8),
        'Vendée': (46.6667, -1.4167, 8),
        'Deux-Sèvres': (46.6667, -0.1667, 8),
        'Vienne': (46.5833, 0.3333, 8),
        'Charente-Maritime': (45.9500, -0.9833, 8),
        'Charente': (45.8333, 0.1667, 8),
        'Gironde': (44.8333, -0.5667, 8),
        'Dordogne': (45.1833, 0.7167, 8),
        'Lot-et-Garonne': (44.2000, 0.6167, 8),
        'Landes': (43.9000, -0.5000, 8),
        'Pyrénées-Atlantiques': (43.3167, -0.3667, 8),
        'Hautes-Pyrénées': (43.2333, 0.0667, 8),
        'Gers': (43.6500, 0.5833, 8),
        'Tarn-et-Garonne': (44.0167, 1.3500, 8),
        'Tarn': (43.7667, 2.2167, 8),
        'Aveyron': (44.3500, 2.5667, 8),
        'Lot': (44.5000, 1.5000, 8),
        'Cantal': (45.0333, 2.6667, 8),
        'Puy-de-Dôme': (45.7833, 3.0833, 8),
        'Haute-Loire': (45.0833, 3.7167, 8),
        'Loire': (45.4333, 4.3833, 8),
        'Rhône': (45.7500, 4.8500, 8),
        'Ain': (46.2000, 5.2167, 8),
        'Isère': (45.3667, 5.3667, 8),
        'Drôme': (44.6833, 5.0667, 8),
        'Ardèche': (44.9333, 4.3833, 8),
        'Savoie': (45.5667, 6.4167, 8),
        'Haute-Savoie': (46.0667, 6.5167, 8),
    }
    
    # Retourne les coordonnées si connues, sinon centre de la France
    return department_centers.get(department_name, (46.8, 2.5, 5))

def create_interactive_map(year, selected_dept=None):
    """Crée la carte interactive centrée sur le département sélectionné"""
    if df.empty or geojson_data is None:
        return go.Figure()
    
    map_data = df[df['annee'] == year].copy()
    
    # Calculer le centre de la carte et le niveau de zoom
    if selected_dept:
        center_lat, center_lon, zoom_level = get_department_center(selected_dept)
    else:
        center_lat, center_lon, zoom_level = (46.8, 2.5, 5)  # Vue globale de la France
    
    # Créer la carte
    fig = px.choropleth_mapbox(
        map_data,
        geojson=geojson_data,
        locations='departement_vacc',
        featureidkey="properties.nom",
        color='taux_de_passages_aux_urgences_pour_grippe',
        color_continuous_scale='Reds',
        range_color=[0, map_data['taux_de_passages_aux_urgences_pour_grippe'].quantile(0.95)],
        mapbox_style="carto-positron",
        zoom=zoom_level,
        center={"lat": center_lat, "lon": center_lon},
        opacity=0.8,
        hover_name='departement_vacc',
        hover_data={
            'grippe_65_ans_et_plus': ':.1f',
            'taux_de_passages_aux_urgences_pour_grippe': ':.0f'
        },
        title=f"Taux d'Urgences Grippe par Département - {year}"
    )
    
    # Mettre en évidence le département sélectionné
    if selected_dept:
        selected_data = map_data[map_data['departement_vacc'] == selected_dept]
        if not selected_data.empty:
            fig.add_trace(go.Choroplethmapbox(
                geojson=geojson_data,
                locations=[selected_dept],
                z=[100],
                featureidkey="properties.nom",
                colorscale=[[0, 'yellow'], [1, 'yellow']],
                showscale=False,
                marker_opacity=0.5
            ))
    
    fig.update_layout(
        height=600,
        margin={"r": 0, "t": 40, "l": 0, "b": 0},
        # Assurer que tous les départements sont visibles
        uirevision='constant'
    )
    
    # Ajuster la vue pour inclure les DOM si nécessaire
    if selected_dept and selected_dept in ['Martinique', 'Guadeloupe', 'Guyane', 'La Réunion', 'Mayotte']:
        fig.update_mapboxes(
            bounds=None  # Supprimer les limites pour voir les DOM
        )
    
    return fig

def get_immediate_actions(department, year):
    """Retourne les actions immédiates"""
    dept_data = df[(df['departement_vacc'] == department) & (df['annee'] == year)]
    if dept_data.empty:
        return ["Analyser les données disponibles"]
    
    actions = []
    if 'grippe_65_ans_et_plus' in dept_data.columns:
        couverture = dept_data['grippe_65_ans_et_plus'].iloc[0]
        if couverture < 40:
            actions.append("Lancer une campagne de vaccination urgente")
        elif couverture < 50:
            actions.append("Renforcer la communication vaccinale")
    
    if 'taux_de_passages_aux_urgences_pour_grippe' in dept_data.columns:
        urgences = dept_data['taux_de_passages_aux_urgences_pour_grippe'].iloc[0]
        if urgences > 1200:
            actions.append("Préparer les capacités hospitalières")
    
    if not actions:
        actions.append("Maintenir la stratégie actuelle")
    
    return actions[:3]  # Limiter à 3 actions

def get_medium_term_actions(department, year):
    """Retourne les actions à moyen terme"""
    return [
        "Développer des partenariats locaux",
        "Améliorer la surveillance épidémiologique",
        "Former les professionnels de santé"
    ]

def get_watch_items(department, year):
    """Retourne les éléments à surveiller"""
    return [
        "Évolution des couvertures vaccinales",
        "Tendances saisonnières des urgences",
        "Impact des campagnes de communication"
    ]

def generate_comprehensive_report(department, year):
    """Génère un rapport complet"""
    dept_data = df[(df['departement_vacc'] == department) & (df['annee'] == year)]
    
    if dept_data.empty:
        return f"RAPPORT - {department} ({year})\nAucune donnée disponible"
    
    report = f"""
RAPPORT STRATÉGIQUE GRIPPE - {department.upper()} ({year})
================================================

📊 SITUATION ACTUELLE:
• Couverture vaccinale 65+ ans: {dept_data['grippe_65_ans_et_plus'].iloc[0]:.1f}%
• Taux de passages aux urgences: {dept_data['taux_de_passages_aux_urgences_pour_grippe'].iloc[0]:.0f}
• Score de performance: {calculate_performance_score(department, year):.0f}/100

🎯 RECOMMANDATIONS:
{chr(10).join(['• ' + action for action in get_immediate_actions(department, year)])}

📈 TENDANCES:
• Évolution à surveiller sur les prochaines années

🔮 PERSPECTIVES 2025:
• Prévision urgences: {predict_next_season(department, year):.0f}
• Actions recommandées: Renforcement préventif

Généré le: {datetime.now().strftime('%Y-%m-%d %H:%M')}
    """
    return report

# Header personnalisé
st.markdown('<h1 class="main-header">Dashboard Vaccinations</h1>', unsafe_allow_html=True)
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
        
        # Sélection département avec recherche
        departments = sorted(df['departement_vacc'].unique())
        default_index = departments.index('Paris') if 'Paris' in departments else 0
        selected_dept = st.selectbox(
            "🔍 Sélectionnez un département",
            options=departments,
            index=default_index
        )
        
        # Sélection d'année
        available_years = sorted(df['annee'].unique(), reverse=True)
        selected_year = st.selectbox("📅 Année d'analyse", options=available_years)
        
        # Information DOM
        if selected_dept in ['Martinique', 'Guadeloupe', 'Guyane', 'La Réunion', 'Mayotte']:
            st.info("🗺️ Département d'Outre-Mer sélectionné")
        
        # Prédictions
        st.markdown('<div class="section-header">🔮 Prédictions 2025</div>', unsafe_allow_html=True)
        if st.button("📊 Calculer les prévisions", use_container_width=True):
            with st.spinner("Analyse en cours..."):
                prediction = predict_next_season(selected_dept, selected_year)
                current_urgences = df[(df['departement_vacc'] == selected_dept) & (df['annee'] == selected_year)]['taux_de_passages_aux_urgences_pour_grippe'].iloc[0]
                evolution = ((prediction - current_urgences) / current_urgences) * 100
                st.metric("Urgences prévues 2025", f"{prediction:.0f}", f"{evolution:+.1f}%")
        
        # Alertes automatiques
        st.markdown('<div class="section-header">🚨 Alertes Actives</div>', unsafe_allow_html=True)
        alerts = generate_alerts(selected_dept, selected_year)
        for alert in alerts:
            if "🔴" in alert:
                st.error(alert)
            elif "🟠" in alert:
                st.warning(alert)
            else:
                st.success(alert)

    # Layout principal en grille
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Carte interactive
        st.markdown('<div class="section-header">🗺️ Carte Stratégique de la France</div>', unsafe_allow_html=True)
        
        # Avertissement pour les DOM
        if selected_dept in ['Martinique', 'Guadeloupe', 'Guyane', 'La Réunion', 'Mayotte']:
            st.warning("📍 Affichage du département d'outre-mer sélectionné. Utilisez le zoom pour naviguer.")
        
        fig = create_interactive_map(selected_year, selected_dept)
        st.plotly_chart(fig, use_container_width=True)
        
        # Légende
        st.info("🎨 **Légende :** Carte centrée sur le département sélectionné avec mise en évidence en jaune")
    
    with col2:
        # KPI avancés
        st.markdown('<div class="section-header">📊 Tableau de Bord</div>', unsafe_allow_html=True)
        
        # Score de performance
        score = calculate_performance_score(selected_dept, selected_year)
        st.metric("🏆 Score Performance", f"{score:.0f}/100")
        st.progress(score/100)
        
        # Comparaison nationale
        national_avg = df[df['annee'] == selected_year]['grippe_65_ans_et_plus'].mean()
        dept_data_filtered = df[(df['annee'] == selected_year) & (df['departement_vacc'] == selected_dept)]
        if not dept_data_filtered.empty:
            dept_value = dept_data_filtered['grippe_65_ans_et_plus'].iloc[0]
            st.metric("📈 Vs Moyenne Nationale", f"{dept_value:.1f}%", f"{(dept_value - national_avg):+.1f}%")
        
        # Données détaillées
        dept_data = df[(df['departement_vacc'] == selected_dept) & (df['annee'] == selected_year)]
        if not dept_data.empty:
            dept_data_row = dept_data.iloc[0]
            st.metric("🏥 Taux d'urgences", f"{dept_data_row['taux_de_passages_aux_urgences_pour_grippe']:.0f}")
            if 'grippe_moins_de_65_ans_à_risque' in dept_data_row:
                st.metric("👥 Couverture <65 ans", f"{dept_data_row['grippe_moins_de_65_ans_à_risque']:.1f}%")
        
        # Tendances
        st.markdown('<div class="section-header">📈 Évolution</div>', unsafe_allow_html=True)
        trend_data = calculate_trends(selected_dept)
        if not trend_data.empty:
            st.line_chart(trend_data)
        else:
            st.info("Données d'évolution non disponibles")

    # Section recommandations avancées
    st.markdown('<div class="section-header">💡 Plan d\'Action Intelligent</div>', unsafe_allow_html=True)
    
    rec_col1, rec_col2, rec_col3 = st.columns(3)
    
    with rec_col1:
        st.subheader("🎯 Priorités Immédiates")
        immediate_actions = get_immediate_actions(selected_dept, selected_year)
        for action in immediate_actions:
            st.info(f"• {action}")
    
    with rec_col2:
        st.subheader("📅 Plan à Moyen Terme")
        medium_actions = get_medium_term_actions(selected_dept, selected_year)
        for action in medium_actions:
            st.success(f"• {action}")
    
    with rec_col3:
        st.subheader("🔍 Surveillance Continue")
        watch_items = get_watch_items(selected_dept, selected_year)
        for item in watch_items:
            st.warning(f"• {item}")

    # Export et reporting
    st.markdown('<div class="section-header">📄 Reporting Professionnel</div>', unsafe_allow_html=True)
    
    report_col1, report_col2 = st.columns([3, 1])
    
    with report_col1:
        # Rapport automatique
        report = generate_comprehensive_report(selected_dept, selected_year)
        st.text_area("📋 Rapport Stratégique Complet", report, height=250)
    
    with report_col2:
        st.download_button(
            "💾 Télécharger PDF", 
            report, 
            file_name=f"rapport_grippe_{selected_dept}_{selected_year}.txt",
            use_container_width=True
        )
        st.download_button(
            "📊 Exporter Excel", 
            df.to_csv(), 
            file_name="donnees_completes_grippe.csv",
            use_container_width=True
        )
        
        if st.button("📧 Simuler envoi email", use_container_width=True):
            st.success(f"Rapport pour {selected_dept} envoyé !")

    # Footer
    st.markdown("---")
    st.markdown(
        """
        **Dashboard Actions vaccinations** - Développé pour le Hackathon Epitech  
        
        **📊 Données sources:** Santé Publique France, IQVIA  
        **🔧 Technologies:** Python, Streamlit, Plotly, Scikit-learn  
        **🎯 Objectif:** Optimisation de la stratégie vaccinale contre la grippe
        """
    )

if __name__ == "__main__":
    main()