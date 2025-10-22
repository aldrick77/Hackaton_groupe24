import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Configuration de la page
st.set_page_config(
    page_title="Dashboard Grippe - Prédiction des Besoins",
    page_icon="🏥",
    layout="wide"
)

# Titre principal
st.title("🏥 Dashboard d'Optimisation de la Stratégie Vaccinale contre la Grippe")
st.markdown("**Leveraging Open Data to Serve Public Interest**")

# Chargement des données
@st.cache_data
def load_data():
    df = pd.read_csv("cleaned_data/merged_vaccination_emergency.csv")
    
    # Debug: Afficher les colonnes disponibles
    print("Colonnes disponibles:", df.columns.tolist())
    
    # Identifier les colonnes de région et département
    region_cols = [col for col in df.columns if 'region' in col.lower()]
    dept_cols = [col for col in df.columns if 'departement' in col.lower()]
    
    print("Colonnes région:", region_cols)
    print("Colonnes département:", dept_cols)
    
    return df, region_cols, dept_cols

df, region_cols, dept_cols = load_data()

# Sélectionner les colonnes par défaut
region_col = region_cols[0] if region_cols else None
dept_col = dept_cols[0] if dept_cols else None

# Sidebar avec filtres
st.sidebar.header("Filtres")

# Vérifier si l'année existe
if 'annee' in df.columns:
    selected_year = st.sidebar.selectbox(
        "Sélectionnez l'année",
        options=sorted(df['annee'].unique(), reverse=True)
    )
else:
    st.sidebar.warning("Colonne 'annee' non trouvée")
    selected_year = None

# Filtre région si disponible
if region_col:
    region_options = ["Toutes"] + list(df[region_col].unique())
    selected_region = st.sidebar.selectbox(
        "Sélectionnez la région",
        options=region_options
    )
else:
    selected_region = "Toutes"

# Appliquer les filtres
filtered_df = df.copy()
if selected_year and 'annee' in df.columns:
    filtered_df = filtered_df[filtered_df['annee'] == selected_year]
if selected_region != "Toutes" and region_col:
    filtered_df = filtered_df[filtered_df[region_col] == selected_region]

# KPI Principaux
st.header("📊 Indicateurs Clés de Performance")

col1, col2, col3, col4 = st.columns(4)

with col1:
    if 'grippe_65_ans_et_plus' in filtered_df.columns:
        avg_coverage = filtered_df['grippe_65_ans_et_plus'].mean()
        # Calculer la variation si possible
        delta_coverage = None
        if selected_year and 'annee' in df.columns and selected_year > min(df['annee']):
            prev_year_data = df[df['annee'] == selected_year-1]
            if not prev_year_data.empty:
                prev_avg = prev_year_data['grippe_65_ans_et_plus'].mean()
                delta_coverage = f"{(avg_coverage - prev_avg):.1f}%"
        
        st.metric(
            label="Couverture Vaccinale Moyenne 65+ ans",
            value=f"{avg_coverage:.1f}%",
            delta=delta_coverage
        )
    else:
        st.metric(
            label="Couverture Vaccinale Moyenne 65+ ans",
            value="N/A",
            delta=None
        )

with col2:
    if 'taux_de_passages_aux_urgences_pour_grippe' in filtered_df.columns:
        avg_emergency = filtered_df['taux_de_passages_aux_urgences_pour_grippe'].mean()
        # Calculer la variation si possible
        delta_emergency = None
        if selected_year and 'annee' in df.columns and selected_year > min(df['annee']):
            prev_year_data = df[df['annee'] == selected_year-1]
            if not prev_year_data.empty:
                prev_avg = prev_year_data['taux_de_passages_aux_urgences_pour_grippe'].mean()
                delta_emergency = f"{(avg_emergency - prev_avg):.0f}"
        
        st.metric(
            label="Taux Moyen de Passages Urgences",
            value=f"{avg_emergency:.0f}",
            delta=delta_emergency
        )
    else:
        st.metric(
            label="Taux Moyen de Passages Urgences",
            value="N/A",
            delta=None
        )

with col3:
    if 'grippe_65_ans_et_plus' in filtered_df.columns:
        low_coverage = (filtered_df['grippe_65_ans_et_plus'] < 45).sum()
        st.metric(
            label="Départements <45% de Couverture",
            value=f"{low_coverage}",
            delta=None
        )
    else:
        st.metric(
            label="Départements <45% de Couverture",
            value="N/A",
            delta=None
        )

with col4:
    if 'taux_de_passages_aux_urgences_pour_grippe' in filtered_df.columns:
        high_risk = (filtered_df['taux_de_passages_aux_urgences_pour_grippe'] > 1000).sum()
        st.metric(
            label="Départements à Haut Risque (>1000 urgences)",
            value=f"{high_risk}",
            delta=None
        )
    else:
        st.metric(
            label="Départements à Haut Risque (>1000 urgences)",
            value="N/A",
            delta=None
        )

# Cartes et Visualisations
st.header("🎯 Cartographie des Risques et Priorités")

tab1, tab2, tab3, tab4 = st.tabs(["Carte de Couverture", "Carte des Urgences", "Analyse des Corrélations", "Recommandations"])

with tab1:
    st.subheader("Carte de Couverture Vaccinale par Département")
    
    if dept_col and 'grippe_65_ans_et_plus' in filtered_df.columns:
        # Préparation des données pour la carte
        coverage_map_data = filtered_df[[dept_col, 'grippe_65_ans_et_plus']].dropna()
        
        if not coverage_map_data.empty:
            # Création d'un bar chart à la place (les cartes choroplèthes nécessitent des codes géographiques spécifiques)
            fig_coverage = px.bar(
                coverage_map_data.nlargest(20, 'grippe_65_ans_et_plus'),
                x=dept_col,
                y='grippe_65_ans_et_plus',
                color='grippe_65_ans_et_plus',
                color_continuous_scale='RdYlGn',
                title=f"Top 20 Départements - Meilleure Couverture Vaccinale ({selected_year})"
            )
            fig_coverage.update_layout(height=500)
            st.plotly_chart(fig_coverage, use_container_width=True)
        else:
            st.warning("Aucune donnée de couverture vaccinale disponible")
    else:
        st.warning("Données insuffisantes pour la carte de couverture")

with tab2:
    st.subheader("Carte des Passages aux Urgences")
    
    if dept_col and 'taux_de_passages_aux_urgences_pour_grippe' in filtered_df.columns:
        emergency_map_data = filtered_df[[dept_col, 'taux_de_passages_aux_urgences_pour_grippe']].dropna()
        
        if not emergency_map_data.empty:
            # Bar chart pour les urgences
            fig_emergency = px.bar(
                emergency_map_data.nlargest(20, 'taux_de_passages_aux_urgences_pour_grippe'),
                x=dept_col,
                y='taux_de_passages_aux_urgences_pour_grippe',
                color='taux_de_passages_aux_urgences_pour_grippe',
                color_continuous_scale='Reds',
                title=f"Top 20 Départements - Plus Hauts Taux d'Urgences ({selected_year})"
            )
            fig_emergency.update_layout(height=500)
            st.plotly_chart(fig_emergency, use_container_width=True)
        else:
            st.warning("Aucune donnée d'urgences disponible")
    else:
        st.warning("Données insuffisantes pour la carte des urgences")

with tab3:
    st.subheader("Analyse des Relations Vaccination-Urgences")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if (dept_col and 
            'grippe_65_ans_et_plus' in filtered_df.columns and 
            'taux_de_passages_aux_urgences_pour_grippe' in filtered_df.columns):
            
            scatter_data = filtered_df[[dept_col, 'grippe_65_ans_et_plus', 'taux_de_passages_aux_urgences_pour_grippe']].dropna()
            
            if not scatter_data.empty:
                # Scatter plot interactif
                fig_scatter = px.scatter(
                    scatter_data,
                    x='grippe_65_ans_et_plus',
                    y='taux_de_passages_aux_urgences_pour_grippe',
                    hover_name=dept_col,
                    size='taux_de_passages_aux_urgences_pour_grippe',
                    title="Relation Couverture Vaccinale vs Urgences",
                    labels={
                        'grippe_65_ans_et_plus': 'Couverture Vaccinale 65+ ans (%)',
                        'taux_de_passages_aux_urgences_pour_grippe': 'Taux de Passages aux Urgences'
                    }
                )
                st.plotly_chart(fig_scatter, use_container_width=True)
            else:
                st.info("Données insuffisantes pour l'analyse de corrélation")
        else:
            st.warning("Colonnes manquantes pour l'analyse de corrélation")
    
    with col2:
        if dept_col and 'taux_de_passages_aux_urgences_pour_grippe' in filtered_df.columns:
            # Top 10 départements à risque
            high_risk_depts = filtered_df.nlargest(10, 'taux_de_passages_aux_urgences_pour_grippe')
            
            if not high_risk_depts.empty:
                fig_bar = px.bar(
                    high_risk_depts,
                    x=dept_col,
                    y='taux_de_passages_aux_urgences_pour_grippe',
                    title="Top 10 Départements - Taux d'Urgences les plus Élevés",
                    labels={
                        dept_col: 'Département',
                        'taux_de_passages_aux_urgences_pour_grippe': 'Taux d\'Urgences'
                    }
                )
                st.plotly_chart(fig_bar, use_container_width=True)
            else:
                st.info("Aucun département à haut risque identifié")
        else:
            st.warning("Données insuffisantes pour le classement des départements")

with tab4:
    st.subheader("💡 Recommandations Stratégiques")
    
    # Analyse des DOM-TOM
    dom_tom = ['Martinique', 'Guadeloupe', 'Guyane', 'La Réunion', 'Mayotte']
    
    if dept_col and 'grippe_65_ans_et_plus' in filtered_df.columns:
        dom_tom_data = filtered_df[filtered_df[dept_col].isin(dom_tom)]
        
        st.markdown("### 🔴 Situation d'Urgence - Départements d'Outre-Mer")
        
        if not dom_tom_data.empty:
            critical_count = 0
            for _, row in dom_tom_data.iterrows():
                if row['grippe_65_ans_et_plus'] < 30:
                    st.error(f"**{row[dept_col]}** : Couverture à {row['grippe_65_ans_et_plus']:.1f}% - Action immédiate requise!")
                    critical_count += 1
                elif row['grippe_65_ans_et_plus'] < 45:
                    st.warning(f"**{row[dept_col]}** : Couverture à {row['grippe_65_ans_et_plus']:.1f}% - Renforcement nécessaire")
                    critical_count += 1
            
            if critical_count == 0:
                st.success("✅ Aucun département d'outre-mer en situation critique")
        else:
            st.info("Aucune donnée disponible pour les départements d'outre-mer")
    
    # Départements à surveiller
    st.markdown("### 🟡 Zones de Surveillance - Bonne couverture mais urgences élevées")
    
    if (dept_col and 
        'grippe_65_ans_et_plus' in filtered_df.columns and 
        'taux_de_passages_aux_urgences_pour_grippe' in filtered_df.columns):
        
        watch_zones = filtered_df[
            (filtered_df['taux_de_passages_aux_urgences_pour_grippe'] > 1000) &
            (filtered_df['grippe_65_ans_et_plus'] > 50)
        ]
        
        if not watch_zones.empty:
            for _, row in watch_zones.head(5).iterrows():
                st.info(f"**{row[dept_col]}** : {row['grippe_65_ans_et_plus']:.1f}% de couverture mais {row['taux_de_passages_aux_urgences_pour_grippe']:.0f} urgences")
        else:
            st.success("✅ Aucune zone nécessitant une surveillance particulière")
    else:
        st.warning("Données insuffisantes pour l'analyse des zones de surveillance")
    
    # Recommandations générales
    st.markdown("### 🎯 Plan d'Action Stratégique")
    
    recommendations = [
        "**1. Cibler les DOM-TOM** : Campagnes de vaccination intensives dans les départements <30% de couverture",
        "**2. Renforcer l'Île-de-France** : Malgré une bonne couverture, les urgences restent très élevées",
        "**3. Surveillance active** : Départements avec bonne couverture mais urgences élevées nécessitent une investigation",
        "**4. Communication ciblée** : Adapter les messages par région selon les spécificités locales",
        "**5. Préparation hospitalière** : Anticiper les pics dans les zones identifiées à haut risque"
    ]
    
    for rec in recommendations:
        st.markdown(f"- {rec}")

# Section Prédictions
st.header("🔮 Prédictions et Modèles")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Performance des Modèles Prédictifs")
    
    model_performance = pd.DataFrame({
        'Modèle': ['Random Forest', 'Gradient Boosting', 'Régression Linéaire'],
        'R²': [0.402, 0.566, 0.074],
        'MAE': [257.5, 227.3, 335.0]
    })
    
    st.dataframe(model_performance, use_container_width=True)
    
    st.markdown("""
    **Interprétation :**
    - Le Gradient Boosting offre les meilleures performances (R² = 0.566)
    - L'année est le facteur le plus prédictif (impact COVID, variations saisonnières)
    - La relation vaccination-urgences est complexe et multifactorielle
    """)

with col2:
    st.subheader("Features les plus Importantes")
    
    feature_importance = pd.DataFrame({
        'Feature': ['Année', 'Écart national <65 ans', 'Couverture <65 ans', 'Couverture globale estimée', 'Écart national 65+ ans'],
        'Importance': [0.505, 0.128, 0.082, 0.085, 0.080]
    })
    
    fig_features = px.bar(
        feature_importance,
        x='Importance',
        y='Feature',
        orientation='h',
        title="Importance des Features dans le Modèle"
    )
    st.plotly_chart(fig_features, use_container_width=True)

# Section données brutes
with st.expander("📋 Aperçu des Données Brutes"):
    st.subheader("Données Utilisées pour l'Analyse")
    st.dataframe(filtered_df, use_container_width=True)
    
    # Informations sur les colonnes
    st.subheader("Informations sur les Colonnes")
    col_info = pd.DataFrame({
        'Colonne': filtered_df.columns,
        'Type': filtered_df.dtypes.values,
        'Valeurs Manquantes': filtered_df.isnull().sum().values,
        'Exemple': [filtered_df[col].iloc[0] if not filtered_df[col].empty else 'N/A' for col in filtered_df.columns]
    })
    st.dataframe(col_info, use_container_width=True)

# Footer
st.markdown("---")
st.markdown(
    """
    **📝 À propos de ce dashboard :**
    - Développé dans le cadre du Hackathon Epitech - Leveraging Open Data
    - Données sources : Santé Publique France, IQVIA
    - Objectif : Optimiser la stratégie vaccinale contre la grippe
    - Technologies : Python, Scikit-learn, Streamlit, Plotly
    
    **🔧 Développement :**
    - Analyse exploratoire des données
    - Modélisation prédictive (R² = 0.566)
    - Feature engineering avancé
    - Visualisation interactive
    """
)