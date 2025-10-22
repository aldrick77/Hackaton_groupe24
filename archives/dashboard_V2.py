import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import json
import requests

# Configuration de la page
st.set_page_config(
    page_title="Carte Interactive Grippe - Stratégie Vaccinale",
    page_icon="🏥",
    layout="wide"
)

# Titre principal
st.title("🗺️ Carte Interactive de la Stratégie Vaccinale contre la Grippe")
st.markdown("**Visualisation des données de couverture vaccinale et des passages aux urgences**")

# Chargement des données
@st.cache_data
def load_data():
    df = pd.read_csv("cleaned_data/merged_vaccination_emergency.csv")
    
    # Nettoyer les noms de départements pour la correspondance
    if 'departement_vacc' in df.columns:
        df['departement_clean'] = df['departement_vacc'].str.replace(' ', '-').str.lower()
    
    return df

@st.cache_data
def load_geojson():
    """Charge le GeoJSON des départements français"""
    try:
        # GeoJSON des départements français
        url = "https://raw.githubusercontent.com/gregoiredavid/france-geojson/master/departements-avec-outre-mer.geojson"
        response = requests.get(url)
        return response.json()
    except:
        st.error("Impossible de charger la carte de France")
        return None

df = load_data()
geojson_data = load_geojson()

# Sidebar avec contrôles
st.sidebar.header("🎛️ Contrôles de la Carte")

# Sélection de l'année
if 'annee' in df.columns:
    selected_year = st.sidebar.selectbox(
        "📅 Sélectionnez l'année",
        options=sorted(df['annee'].unique(), reverse=True),
        index=0
    )
else:
    selected_year = None

# Sélection de l'indicateur à afficher
indicator_options = {
    'Urgences': 'taux_de_passages_aux_urgences_pour_grippe',
    'Couverture 65+ ans': 'grippe_65_ans_et_plus', 
    'Couverture <65 ans à risque': 'grippe_moins_de_65_ans_à_risque'
}

available_indicators = {k: v for k, v in indicator_options.items() if v in df.columns}

if available_indicators:
    selected_indicator = st.sidebar.selectbox(
        "📊 Indicateur à visualiser",
        options=list(available_indicators.keys())
    )
    indicator_column = available_indicators[selected_indicator]
else:
    st.sidebar.error("Aucun indicateur disponible")
    selected_indicator = None
    indicator_column = None

# Filtre de plage de valeurs
if indicator_column and indicator_column in df.columns:
    min_val = df[indicator_column].min()
    max_val = df[indicator_column].max()
    
    value_range = st.sidebar.slider(
        f"🔧 Plage de valeurs pour {selected_indicator}",
        min_value=float(min_val),
        max_value=float(max_val),
        value=(float(min_val), float(max_val)),
        step=float((max_val - min_val) / 100)
    )

# Section principale - Carte
st.header("🗺️ Carte Interactive de la France")

if selected_year and indicator_column and geojson_data:
    # Filtrer les données par année
    map_data = df[df['annee'] == selected_year].copy()
    
    # Filtrer par plage de valeurs si définie
    if 'value_range' in locals():
        map_data = map_data[
            (map_data[indicator_column] >= value_range[0]) & 
            (map_data[indicator_column] <= value_range[1])
        ]
    
    # Préparer les couleurs selon l'indicateur
    if selected_indicator == 'Urgences':
        color_scale = 'Reds'
        # Pour les urgences, on utilise les percentiles pour éviter les outliers
        color_range = [map_data[indicator_column].quantile(0.05), map_data[indicator_column].quantile(0.95)]
    else:
        color_scale = 'RdYlGn'  # Rouge-Jaune-Vert pour la couverture
        color_range = [map_data[indicator_column].min(), map_data[indicator_column].max()]
    
    # Créer la carte choroplèthe
    fig = px.choropleth_mapbox(
        map_data,
        geojson=geojson_data,
        locations='departement_vacc',
        featureidkey="properties.nom",
        color=indicator_column,
        color_continuous_scale=color_scale,
        range_color=color_range,
        mapbox_style="carto-positron",
        zoom=4.5,
        center={"lat": 46.8, "lon": 2.5},
        opacity=0.8,
        hover_name='departement_vacc',
        hover_data={
            'grippe_65_ans_et_plus': ':.1f',
            'taux_de_passages_aux_urgences_pour_grippe': ':.0f',
            'annee': True
        } if 'grippe_65_ans_et_plus' in map_data.columns else None,
        title=f"{selected_indicator} par Département - {selected_year}"
    )
    
    fig.update_layout(
        height=700,
        margin={"r": 0, "t": 40, "l": 0, "b": 0},
        coloraxis_colorbar=dict(
            title=selected_indicator,
            thickness=15,
            len=0.75
        )
    )
    
    # Afficher la carte
    st.plotly_chart(fig, use_container_width=True)
    
    # Légende explicative
    if selected_indicator == 'Urgences':
        st.info("🎨 **Légende :** Couleur rouge foncé = Taux d'urgences élevé, Couleur claire = Taux d'urgences faible")
    else:
        st.info("🎨 **Légende :** Vert = Bonne couverture vaccinale, Rouge = Faible couverture vaccinale")
        
else:
    st.warning("⚠️ Données insuffisantes pour afficher la carte. Vérifiez que les colonnes 'annee' et les indicateurs sont présents.")

# Section d'analyse détaillée
st.header("🔍 Analyse Détaillée par Département")

if selected_year and indicator_column and not map_data.empty:
    # Métriques principales
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        avg_value = map_data[indicator_column].mean()
        st.metric(
            label=f"Moyenne {selected_indicator}",
            value=f"{avg_value:.1f}{'%' if 'Couverture' in selected_indicator else ''}",
            delta=None
        )
    
    with col2:
        if selected_indicator == 'Urgences':
            high_risk = (map_data[indicator_column] > 1000).sum()
            st.metric(
                label="Départements à haut risque",
                value=f"{high_risk}",
                delta=None
            )
        else:
            low_coverage = (map_data[indicator_column] < 45).sum()
            st.metric(
                label="Départements <45%",
                value=f"{low_coverage}",
                delta=None
            )
    
    with col3:
        max_dept = map_data.loc[map_data[indicator_column].idxmax(), 'departement_vacc']
        max_value = map_data[indicator_column].max()
        st.metric(
            label=f"Maximum ({max_dept[:15]}...)",
            value=f"{max_value:.1f}{'%' if 'Couverture' in selected_indicator else ''}",
            delta=None
        )
    
    with col4:
        min_dept = map_data.loc[map_data[indicator_column].idxmin(), 'departement_vacc']
        min_value = map_data[indicator_column].min()
        st.metric(
            label=f"Minimum ({min_dept[:15]}...)",
            value=f"{min_value:.1f}{'%' if 'Couverture' in selected_indicator else ''}",
            delta=None
        )

    # Tableau des départements prioritaires
    st.subheader("🎯 Départements Prioritaires")

    if selected_indicator == 'Urgences':
        priority_depts = map_data.nlargest(10, indicator_column)[['departement_vacc', indicator_column, 'grippe_65_ans_et_plus']]
        st.write("**Top 10 départements avec le plus d'urgences:**")
    else:
        priority_depts = map_data.nsmallest(10, indicator_column)[['departement_vacc', indicator_column, 'taux_de_passages_aux_urgences_pour_grippe']]
        st.write("**Top 10 départements avec la plus faible couverture:**")

    # Formater l'affichage
    display_df = priority_depts.copy()
    if selected_indicator == 'Urgences':
        display_df[indicator_column] = display_df[indicator_column].round(1)
        if 'grippe_65_ans_et_plus' in display_df.columns:
            display_df['grippe_65_ans_et_plus'] = display_df['grippe_65_ans_et_plus'].round(1)
    else:
        display_df[indicator_column] = display_df[indicator_column].round(1)
        if 'taux_de_passages_aux_urgences_pour_grippe' in display_df.columns:
            display_df['taux_de_passages_aux_urgences_pour_grippe'] = display_df['taux_de_passages_aux_urgences_pour_grippe'].round(0)
    
    st.dataframe(display_df, use_container_width=True)

    # Graphiques complémentaires
    st.header("📈 Analyses Complémentaires")

    col1, col2 = st.columns(2)

    with col1:
        # Distribution de l'indicateur
        if indicator_column in map_data.columns:
            fig_dist = px.histogram(
                map_data, 
                x=indicator_column,
                nbins=30,
                title=f"Distribution de {selected_indicator}",
                color_discrete_sequence=['lightblue']
            )
            st.plotly_chart(fig_dist, use_container_width=True)

    with col2:
        # Relation entre couverture et urgences
        if 'grippe_65_ans_et_plus' in map_data.columns and 'taux_de_passages_aux_urgences_pour_grippe' in map_data.columns:
            fig_scatter = px.scatter(
                map_data,
                x='grippe_65_ans_et_plus',
                y='taux_de_passages_aux_urgences_pour_grippe',
                hover_name='departement_vacc',
                size='taux_de_passages_aux_urgences_pour_grippe',
                title="Relation Couverture Vaccinale vs Urgences",
                color='taux_de_passages_aux_urgences_pour_grippe',
                color_continuous_scale='Reds'
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

    # Évolution temporelle
    st.subheader("📅 Évolution Temporelle")

    if 'annee' in df.columns and indicator_column in df.columns:
        evolution_data = df.groupby('annee')[indicator_column].mean().reset_index()
        
        fig_evolution = px.line(
            evolution_data,
            x='annee',
            y=indicator_column,
            title=f"Évolution de {selected_indicator} au fil des années",
            markers=True
        )
        st.plotly_chart(fig_evolution, use_container_width=True)

    # Section des recommandations
    st.header("💡 Recommandations Stratégiques")

    if selected_indicator == 'Urgences':
        # Recommandations basées sur les urgences
        high_urgences = map_data.nlargest(5, 'taux_de_passages_aux_urgences_pour_grippe')
        
        st.subheader("🔴 Zones Requérant une Attention Immédiate")
        for _, dept in high_urgences.iterrows():
            coverage_info = f" - Couverture: {dept['grippe_65_ans_et_plus']:.1f}%" if 'grippe_65_ans_et_plus' in dept else ""
            st.error(f"**{dept['departement_vacc']}** : {dept['taux_de_passages_aux_urgences_pour_grippe']:.0f} urgences{coverage_info}")

    else:
        # Recommandations basées sur la couverture
        low_coverage = map_data.nsmallest(5, 'grippe_65_ans_et_plus')
        
        st.subheader("🟠 Zones à Faible Couverture Vaccinale")
        for _, dept in low_coverage.iterrows():
            urgences_info = f" - Urgences: {dept['taux_de_passages_aux_urgences_pour_grippe']:.0f}" if 'taux_de_passages_aux_urgences_pour_grippe' in dept else ""
            st.warning(f"**{dept['departement_vacc']}** : {dept['grippe_65_ans_et_plus']:.1f}% de couverture{urgences_info}")

    # Recommandations générales
    st.subheader("🎯 Plan d'Action Global")

    recommendations = [
        "🏥 **Renforcement des capacités hospitalières** dans les départements à haut taux d'urgences",
        "💉 **Campagnes de vaccination ciblées** dans les zones à faible couverture",
        "📢 **Communication adaptée** aux spécificités régionales",
        "🔍 **Surveillance épidémiologique** renforcée pendant la saison grippale",
        "🤝 **Partenariats locaux** avec les professionnels de santé"
    ]

    for rec in recommendations:
        st.markdown(f"- {rec}")

else:
    st.info("📊 Sélectionnez une année et un indicateur pour voir les analyses détaillées")

# Footer informatif
st.markdown("---")
st.markdown(
    """
    **📊 À propos de cette visualisation :**
    - Données : Santé Publique France & IQVIA
    - Période : 2019-2024
    - Objectif : Optimisation de la stratégie vaccinale contre la grippe
    - Développé avec ❤️ pour le Hackathon Epitech
    
    **🎨 Fonctionnalités :**
    - Carte de France interactive avec dégradé de couleurs
    - Filtres par année et indicateur
    - Analyse des départements prioritaires
    - Recommandations stratégiques ciblées
    """
)