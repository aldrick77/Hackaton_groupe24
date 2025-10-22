import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import requests
from datetime import datetime

# --------- Paramètres page
st.set_page_config(
    page_title="G24 VaxIntelligence",
    page_icon="🧠",  # smart
    layout="wide",
    initial_sidebar_state="expanded"
)

# -- css en force
st.markdown("""
<style>
    .main-header { font-size: 3rem; color: #1f77b4; text-align: center; margin-bottom: 2rem;}
    .metric-card { background-color: #f0f2f6; padding: 1rem; border-radius: 10px; border-left: 4px solid #1f77b4;}
    .alert-critical { background-color: #ff4b4b; color: white; padding: 0.5rem; border-radius: 5px; margin: 0.5rem 0;}
    .section-header { border-bottom: 2px solid #1f77b4; padding-bottom: 0.5rem; margin-bottom: 1rem;}
</style>
""", unsafe_allow_html=True)

# ------------- Chargement données: tout le monde déteste FileNotFound, donc on affiche un message
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("cleaned_data/merged_vaccination_emergency.csv")
        return df
    except FileNotFoundError:
        st.error("❌ Oups, pas de données. Script de nettoyage lancé ?")
        return pd.DataFrame()  # ... Bon, au pire ça fait planter plus loin.

@st.cache_data
def load_geojson():
    # Va chercher le GeoJSON, si le wifi veut bien. Les DOM-TOM sont inclus.
    try:
        url = "https://raw.githubusercontent.com/gregoiredavid/france-geojson/master/departements-avec-outre-mer.geojson"
        resp = requests.get(url)
        return resp.json()
    except Exception:
        st.error("Carte HS... France indisponible sur Google ?")
        return None

# Fonctions un peu “catalogue” mais on fait avec...
def get_top_departments_by_coverage(year, top_n=10):
    # Les cracks du vaccin
    if df.empty:
        return pd.DataFrame()
    ann = df[df['annee'] == year]
    if ann.empty:
        return pd.DataFrame()
    return ann.nlargest(top_n, 'grippe_65_ans_et_plus')[['departement_vacc', 'grippe_65_ans_et_plus', 'taux_de_passages_aux_urgences_pour_grippe']]

def get_bottom_departments_by_coverage(year, top_n=10):
    # Les cancres du vaccin (pas bien !)
    if df.empty:
        return pd.DataFrame()
    ann = df[df['annee'] == year]
    if ann.empty:
        return pd.DataFrame()
    return ann.nsmallest(top_n, 'grippe_65_ans_et_plus')[['departement_vacc', 'grippe_65_ans_et_plus', 'taux_de_passages_aux_urgences_pour_grippe']]

def get_top_departments_by_emergencies(year, top_n=10):
    # Les urgences qui débordent, chaque année c'est pareil...
    if df.empty:
        return pd.DataFrame()
    ann = df[df['annee'] == year]
    if ann.empty:
        return pd.DataFrame()
    return ann.nlargest(top_n, 'taux_de_passages_aux_urgences_pour_grippe')[['departement_vacc', 'taux_de_passages_aux_urgences_pour_grippe', 'grippe_65_ans_et_plus']]

def create_coverage_bar_chart(top_departments, title, color):
    # J'aime bien les barres horizontales, visuellement c'est cool
    if top_departments.empty:
        return go.Figure()
    fig = px.bar(
        top_departments, x='grippe_65_ans_et_plus', y='departement_vacc',
        orientation='h', title=title,
        color_discrete_sequence=[color],
        labels={'grippe_65_ans_et_plus': 'Couverture (%)', 'departement_vacc': 'Département'}
    )
    fig.update_layout(height=400, showlegend=False, yaxis={'categoryorder': 'total ascending'}, margin=dict(t=50, l=0, r=0, b=0))
    return fig

def create_emergency_bar_chart(top_emergencies, title):
    # Rouge = urgence, logique (ou pas)
    if top_emergencies.empty:
        return go.Figure()
    fig = px.bar(
        top_emergencies,
        x='taux_de_passages_aux_urgences_pour_grippe', y='departement_vacc',
        orientation='h', title=title,
        color='taux_de_passages_aux_urgences_pour_grippe', color_continuous_scale='Reds',
        labels={'taux_de_passages_aux_urgences_pour_grippe': "Taux d'urgences", 'departement_vacc': 'Département'}
    )
    fig.update_layout(height=400, showlegend=False, yaxis={'categoryorder': 'total ascending'}, margin=dict(t=50, l=0, r=0, b=0))
    return fig

df = load_data()
geojson_data = load_geojson()

# Quelques helpers “vite fait”
def predict_next_season(department, year):
    # C’est pas magic, mais on prédit quand même (approx.)
    if df.empty:
        return 0
    curr = df[(df['departement_vacc'] == department) & (df['annee'] == year)]
    if curr.empty:
        return 0
    urgences = curr['taux_de_passages_aux_urgences_pour_grippe'].iloc[0]
    couverture = curr['grippe_65_ans_et_plus'].iloc[0] if 'grippe_65_ans_et_plus' in curr.columns else 50
    # Modèle “maison” simpliste...
    if couverture > 55:
        pred = urgences * 0.9
    elif couverture > 45:
        pred = urgences * 0.95
    else:
        pred = urgences * 1.1
    return pred

def generate_alerts(department, year):
    # les alertes
    if df.empty:
        return ["Données non dispo, déso..."]
    alerts = []
    curr = df[(df['departement_vacc'] == department) & (df['annee'] == year)]
    if curr.empty:
        return ["Pas de data, oups..."]
    if 'grippe_65_ans_et_plus' in curr.columns:
        cov = curr['grippe_65_ans_et_plus'].iloc[0]
        if cov < 30: alerts.append("🔴 CRITIQUE: Couverture < 30%")
        elif cov < 45: alerts.append("🟠 Faible: Couverture < 45%")
    if 'taux_de_passages_aux_urgences_pour_grippe' in curr.columns:
        urg = curr['taux_de_passages_aux_urgences_pour_grippe'].iloc[0]
        if urg > 1500: alerts.append("🔴 URGENCES: Taux > 1500")
        elif urg > 1000: alerts.append("🟠 URGENCES: Taux > 1000")
    if not alerts: alerts.append("✅ Tout est sous contrôle")
    return alerts

def calculate_performance_score(department, year):
    # Un peu arbitraire
    if df.empty: return 50
    cur = df[(df['departement_vacc'] == department) & (df['annee'] == year)]
    if cur.empty: return 50
    score = 50
    if 'grippe_65_ans_et_plus' in cur.columns:
        cov = cur['grippe_65_ans_et_plus'].iloc[0]
        if cov > 60: score += 30
        elif cov > 50: score += 15
        elif cov < 30: score -= 20
    if 'taux_de_passages_aux_urgences_pour_grippe' in cur.columns:
        urg = cur['taux_de_passages_aux_urgences_pour_grippe'].iloc[0]
        if urg > 1500: score -= 25
        elif urg > 1000: score -= 15
    return max(0, min(100, score))

def calculate_trends(department):
    # On trace ça sur plusieurs années
    if df.empty or 'annee' not in df.columns: return pd.Series()
    data = df[df['departement_vacc'] == department]
    if data.empty: return pd.Series()
    return data.groupby('annee')['grippe_65_ans_et_plus'].mean()

def create_interactive_map(year, selected_dept=None):
    if df.empty or geojson_data is None: return go.Figure()
    map_data = df[df['annee'] == year].copy()
    fig = px.choropleth_mapbox(
        map_data,
        geojson=geojson_data,
        locations='departement_vacc',
        featureidkey="properties.nom",
        color='taux_de_passages_aux_urgences_pour_grippe',
        color_continuous_scale='Reds',
        range_color=[0, map_data['taux_de_passages_aux_urgences_pour_grippe'].quantile(0.95)],
        mapbox_style="carto-positron", zoom=4.5,
        center={"lat": 46.8, "lon": 2.5}, opacity=0.8,
        hover_name='departement_vacc',
        hover_data={'grippe_65_ans_et_plus': ':.1f', 'taux_de_passages_aux_urgences_pour_grippe': ':.0f'},
        title=f"Taux d'Urgences Grippe par Département - {year}"
    )
    # Petite astuce: on surligne le département choisi en jaune
    if selected_dept:
        selected_data = map_data[map_data['departement_vacc'] == selected_dept]
        if not selected_data.empty:  # On évite les bugs!
            fig.add_trace(go.Choroplethmapbox(
                geojson=geojson_data,
                locations=[selected_dept], z=[100], featureidkey="properties.nom",
                colorscale=[[0, 'yellow'], [1, 'yellow']], showscale=False, marker_opacity=0.5
            ))
    fig.update_layout(height=600, margin={"r": 0, "t": 40, "l": 0, "b": 0}, uirevision='constant')
    return fig

def get_immediate_actions(department, year):
    # Actions
    cur = df[(df['departement_vacc'] == department) & (df['annee'] == year)]
    if cur.empty: return ["RAS!"]
    actions = []
    if 'grippe_65_ans_et_plus' in cur.columns:
        cov = cur['grippe_65_ans_et_plus'].iloc[0]
        if cov < 40: actions.append("!!! URGENCE VACCINATION !!!")
        elif cov < 50: actions.append("vigilance")
    if 'taux_de_passages_aux_urgences_pour_grippe' in cur.columns:
        urg = cur['taux_de_passages_aux_urgences_pour_grippe'].iloc[0]
        if urg > 1200: actions.append("Attention hôpital : prévoyez des lits ! et du personnel !")
    if not actions: actions.append("Maintenir les mesures mises en place 👍")
    return actions[:3]

def get_medium_term_actions(department, year):
    # Moyen terme = on fait ce qu’on peut, mais ça prend du temps
    return [
        "Créer des partenariats locaux (mairie…)",
        "Booster la surveillance épidémio",
        "Former le personnel"
    ]

def get_watch_items(department, year):
    # Ce qu'il faut bien surveiller
    return [
        "Évolution des taux vaccinaux",
        "Tendance des urgences",
        "Effet des campagnes"
    ]

def generate_comprehensive_report(department, year):
    # Rapport “pro” à copier-coller, mais pas trop long
    cur = df[(df['departement_vacc'] == department) & (df['annee'] == year)]
    if cur.empty:
        return f"RAPPORT - {department} ({year}): Désolé, aucune donnée trouvée."
    rpt = f"""
RAPPORT STRATÉGIQUE GRIPPE - {department.upper()} ({year})
========================================

📊 SITUATION:
• Couverture 65+: {cur['grippe_65_ans_et_plus'].iloc[0]:.1f}%
• Urgences: {cur['taux_de_passages_aux_urgences_pour_grippe'].iloc[0]:.0f}
• Score du département: {calculate_performance_score(department, year):.0f}/100

🎯 RECO:
{chr(10).join(['• ' + act for act in get_immediate_actions(department, year)])}

📈 TENDANCE: à surveiller

🔮 Année suivante:
• Prévision urgences: {predict_next_season(department, year):.0f}
• Prévention: renforcer

Généré le: {datetime.now().strftime('%Y-%m-%d %H:%M')}
    """
    return rpt

# -- Le grand titre, sans chichi
st.markdown('<h1 class="main-header">G24 VaxIntelligence</h1>', unsafe_allow_html=True)
st.markdown("**Bienvenue sur le G24 VaxIntelligence!**")

def main():
    # Si pas de data, pas la peine d’aller plus loin
    if df.empty:
        st.error("""❌ Impossible d'afficher. Données manquantes.
        1. Vérifie le CSV `cleaned_data/merged_vaccination_emergency.csv`
        2. Lancer le script clean, merci !""")
        return

    # Sidebar: contrôle, trop d'options? On verra bien.
    with st.sidebar:
        st.markdown('<div class="section-header">🎛️ Centre de Contrôle</div>', unsafe_allow_html=True)
        deps = sorted(df['departement_vacc'].unique())
        default_index = deps.index('Paris') if 'Paris' in deps else 0
        selected_dept = st.selectbox("🔍 Département à observer", options=deps, index=default_index)
        years = sorted(df['annee'].unique(), reverse=True)
        selected_year = st.selectbox("📅 Quel millésime ?", options=years)
        if selected_dept in ['Martinique', 'Guadeloupe', 'Guyane', 'La Réunion', 'Mayotte']:
            st.info("🗺️ DOM-TOM !")
        st.markdown(f'<div class="section-header">🔮 Prévision {selected_year + 1}</div>', unsafe_allow_html=True)
        pred = predict_next_season(selected_dept, selected_year)
        urg_now = df[(df['departement_vacc'] == selected_dept) & (df['annee'] == selected_year)]['taux_de_passages_aux_urgences_pour_grippe'].iloc[0]
        evol = ((pred - urg_now) / urg_now) * 100
        st.metric(f"Urgences {selected_year + 1}", f"{pred:.0f}", f"{evol:+.1f}%")
        if evol > 5:
            st.error("📈 : ça monte !")
        elif evol < -5:
            st.success("📉 Bonne nouvelle !")
        else:
            st.info("➡️ On reste stable")
        st.markdown('<div class="section-header">🚨 Alertes</div>', unsafe_allow_html=True)
        for alert in generate_alerts(selected_dept, selected_year):
            if "🔴" in alert:
                st.error(alert)
            elif "🟠" in alert:
                st.warning(alert)
            else:
                st.success(alert)

    # Layout grille classique
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown('<div class="section-header">🗺️ Carte France</div>', unsafe_allow_html=True)
        if selected_dept in ['Martinique', 'Guadeloupe', 'Guyane', 'La Réunion', 'Mayotte']:
            st.warning("📍 DOM sélectionné: zoom pour voir où c'est !")
        fig = create_interactive_map(selected_year, selected_dept)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('<div class="section-header">🏆 Classements</div>', unsafe_allow_html=True)
        top_cov = get_top_departments_by_coverage(selected_year)
        bot_cov = get_bottom_departments_by_coverage(selected_year)
        top_urg = get_top_departments_by_emergencies(selected_year)
        st.info("🎨 Jaune = département sélectionné")

    with col2:
        st.markdown('<div class="section-header">📊 Tableau de Bord</div>', unsafe_allow_html=True)
        score = calculate_performance_score(selected_dept, selected_year)
        st.metric("🏆 Score du département", f"{score:.0f}/100")
        st.progress(score/100)
        national_avg = df[df['annee'] == selected_year]['grippe_65_ans_et_plus'].mean()
        val = df[(df['annee'] == selected_year) & (df['departement_vacc'] == selected_dept)]['grippe_65_ans_et_plus'].iloc[0]
        st.metric("📈 Taux de couverture local Vs National", f"{val:.1f}%", f"{(val-national_avg):+.1f}%")
        data_det = df[(df['departement_vacc'] == selected_dept) & (df['annee'] == selected_year)]
        if not data_det.empty:
            row = data_det.iloc[0]
            st.metric("🏥 Urgences", f"{row['taux_de_passages_aux_urgences_pour_grippe']:.0f}")
            if 'grippe_moins_de_65_ans_à_risque' in row:
                st.metric("👥 Couverture <65", f"{row['grippe_moins_de_65_ans_à_risque']:.1f}%")
        st.markdown('<div class="section-header">📈 Évolution</div>', unsafe_allow_html=True)
        trend = calculate_trends(selected_dept)
        if not trend.empty:
            st.line_chart(trend)
        else:
            st.info("Pas de tendance dispo 😬")

    # Graphiques top 10 x3
    col1, col2, col3 = st.columns(3)
    with col1:
        st.subheader("🥇 Top Couverture")
        fig_top = create_coverage_bar_chart(top_cov, f"Top 10 Couverture {selected_year}", "#2ecc71")
        st.plotly_chart(fig_top, use_container_width=True)
    with col2:
        st.subheader("📉 Couverture Faible")
        fig_bot = create_coverage_bar_chart(bot_cov, f"Top 10 Faible Couverture {selected_year}", "#e74c3c")
        st.plotly_chart(fig_bot, use_container_width=True)
    with col3:
        st.subheader("🏥 Urgences ++")
        fig_urg = create_emergency_bar_chart(top_urg, f"Top 10 Urgences {selected_year}")
        st.plotly_chart(fig_urg, use_container_width=True)

    # Recommandations style “bar à idées”
    st.markdown('<div class="section-header">💡 Actions à tenter</div>', unsafe_allow_html=True)
    rec_col1, rec_col2, rec_col3 = st.columns(3)
    with rec_col1:
        st.subheader("🎯 Priorités Directes")
        for act in get_immediate_actions(selected_dept, selected_year):
            st.info(f"• {act}")
    with rec_col2:
        st.subheader("📅 Plan Moyen Terme")
        for act in get_medium_term_actions(selected_dept, selected_year):
            st.success(f"• {act}")
    with rec_col3:
        st.subheader("🔍 Surveillance")
        for item in get_watch_items(selected_dept, selected_year):
            st.warning(f"• {item}")

    # Export
    st.markdown('<div class="section-header">📄 Reporting</div>', unsafe_allow_html=True)
    rep_col1, rep_col2 = st.columns([3,1])
    with rep_col1:
        report = generate_comprehensive_report(selected_dept, selected_year)
        st.text_area("📋 Rapport Complet", report, height=250)
    with rep_col2:
        st.download_button("💾 PDF", report, file_name=f"rapport_{selected_dept}_{selected_year}.txt", use_container_width=True)
        st.download_button("📊 Excel", df.to_csv(), file_name="donnees_grippe.csv", use_container_width=True)
        if st.button("📧 Simu email", use_container_width=True):
            st.success(f"Envoyé à {selected_dept} !")

    # Footer ------
    st.markdown("---")
    st.markdown("""
        **Dashboard Actions vaccinations** – G24 Hackathon (si si, on bosse !)
        **Sources :** Santé Publique France, IQVIA
        **Tech:** Python, Streamlit, Plotly
        **Objectif:** Optimiser la vaccination, rendre la grippe moins méchante (c’est déjà pas mal !)
    """)

if __name__ == "__main__":
    # Lancer le dashboard
    main()
