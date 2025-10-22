import pandas as pd
import numpy as np
import os
from datetime import datetime
import re
import json
import glob

def clean_vaccination_coverage(file_path):
    """
    Nettoie le fichier de couverture vaccinale départementale
    """
    print("🧹 Nettoyage des données de couverture vaccinale...")
    
    # Lecture du fichier
    df = pd.read_csv(file_path)
    
    # 1. Supprimer les colonnes très manquantes (>80%)
    missing_threshold = 0.8
    cols_to_drop = []
    for col in df.columns:
        if df[col].isna().mean() > missing_threshold:
            cols_to_drop.append(col)
    
    if cols_to_drop:
        print(f"📉 Suppression des colonnes très manquantes: {cols_to_drop}")
        df = df.drop(columns=cols_to_drop)
    
    # 2. Standardiser les noms de colonnes
    df.columns = [col.lower().replace(' ', '_').replace('é', 'e').replace('è', 'e') for col in df.columns]
    
    # 3. Nettoyer les colonnes géographiques
    if 'departement_code' in df.columns:
        df['departement_code'] = df['departement_code'].astype(str).str.zfill(2)
    
    # 4. Filtrer sur les colonnes grippe (notre focus principal)
    grippe_cols = [col for col in df.columns if 'grippe' in col.lower()]
    other_cols = [col for col in df.columns if col not in grippe_cols and col not in ['annee', 'departement_code', 'departement', 'region', 'region_code']]
    
    print(f"🎯 Colonnes grippe conservées: {grippe_cols}")
    
    # 5. Gérer les valeurs manquantes restantes
    for col in df.columns:
        if df[col].dtype in ['float64', 'int64'] and df[col].isna().sum() > 0:
            # Pour les taux de vaccination, on remplace par la médiane par année
            if 'grippe' in col.lower():
                median_by_year = df.groupby('annee')[col].transform('median')
                df[col] = df[col].fillna(median_by_year)
            else:
                df[col] = df[col].fillna(df[col].median())
    
    # 6. Ajouter des métriques calculées
    if 'grippe_65_ans_et_plus' in df.columns and 'grippe_moins_de_65_ans_a_risque' in df.columns:
        df['grippe_taux_global_estime'] = (df['grippe_65_ans_et_plus'] + df['grippe_moins_de_65_ans_a_risque']) / 2
    
    print(f"✅ Couverture vaccinale nettoyée : {df.shape[0]} lignes, {df.shape[1]} colonnes")
    return df

def clean_iqvia_data(files_pattern):
    """
    Nettoie et combine les données IQVIA (doses-actes)
    """
    print("💊 Nettoyage des données IQVIA (distribution vaccins)...")
    
    # Trouver tous les fichiers doses-actes
    iqvia_files = glob.glob(files_pattern)
    
    if not iqvia_files:
        print("❌ Aucun fichier IQVIA trouvé avec le pattern:", files_pattern)
        return pd.DataFrame()
    
    all_data = []
    
    for file_path in iqvia_files:
        print(f"   - Traitement de {os.path.basename(file_path)}")
        # Extraire l'année du nom de fichier
        year_match = re.search(r'(\d{4})', os.path.basename(file_path))
        year = int(year_match.group(1)) if year_match else None
        
        try:
            df = pd.read_csv(file_path)
            
            # Standardiser les noms de colonnes
            df.columns = [col.lower().replace(' ', '_') for col in df.columns]
            
            # Nettoyer les dates
            if 'date' in df.columns:
                df['date'] = pd.to_datetime(df['date'], errors='coerce')
                if year is None and 'date' in df.columns and not df['date'].isna().all():
                    year = df['date'].dt.year.mode()[0] if not df['date'].isna().all() else None
            
            # Ajouter l'année si manquante
            if year and 'annee' not in df.columns:
                df['annee'] = year
            
            all_data.append(df)
        except Exception as e:
            print(f"❌ Erreur avec {file_path}: {e}")
    
    # Combiner tous les fichiers
    if all_data:
        combined_df = pd.concat(all_data, ignore_index=True)
        
        # Gérer les valeurs manquantes dans les données IQVIA
        if 'valeur' in combined_df.columns:
            combined_df['valeur'] = combined_df['valeur'].fillna(0)
        
        # Agréger par année et type de variable
        if 'variable' in combined_df.columns and 'valeur' in combined_df.columns:
            # Filtrer les variables liées à la grippe
            grippe_variables = combined_df[combined_df['variable'].str.contains('grippe', case=False, na=False)]
            
            if not grippe_variables.empty:
                annual_grippe = grippe_variables.groupby(['annee', 'variable']).agg({
                    'valeur': 'sum'
                }).reset_index()
                
                print(f"✅ Données IQVIA combinées : {annual_grippe.shape[0]} lignes (grippe seulement)")
                return annual_grippe
        
        print(f"✅ Données IQVIA combinées : {combined_df.shape[0]} lignes (toutes variables)")
        return combined_df
    else:
        print("❌ Aucune donnée IQVIA valide trouvée")
        return pd.DataFrame()


def clean_emergency_data_preserve_granularity(file_path):
    """
    Version qui conserve la granularité ET prépare pour le dashboard
    """
    print("🏥 Nettoyage des données urgences/SOS Médecins (dashboard compatible)...")
    
    df = pd.read_csv(file_path)
    df.columns = [col.lower().replace(' ', '_').replace('é', 'e').replace('è', 'e') for col in df.columns]
    
    # Nettoyage dates et codes départementaux
    if '1er_jour_de_la_semaine' in df.columns:
        df['date'] = pd.to_datetime(df['1er_jour_de_la_semaine'], errors='coerce')
        df['annee'] = df['date'].dt.year
        df['mois'] = df['date'].dt.month
        df['semaine'] = df['date'].dt.isocalendar().week
        df['saison'] = df['date'].dt.month.apply(lambda x: 'Hiver' if x in [12, 1, 2] else 
                                                'Printemps' if x in [3, 4, 5] else 
                                                'Été' if x in [6, 7, 8] else 'Automne')
    
    if 'departement_code' in df.columns:
        df['departement_code'] = df['departement_code'].astype(str).str.zfill(2)
    
    # GESTION DES VALEURS MANQUANTES
    taux_columns = [col for col in df.columns if 'taux' in col]
    
    for col in taux_columns:
        if df[col].isna().sum() > 0:
            missing_count = df[col].isna().sum()
            
            # STRATÉGIE PAR DÉPARTEMENT ET SEMAINE
            if 'departement_code' in df.columns and 'semaine' in df.columns:
                df[col] = df.groupby(['departement_code', 'semaine'])[col].transform(
                    lambda x: x.fillna(x.median())
                )
            
            # Si des valeurs manquantes persistent
            remaining_missing = df[col].isna().sum()
            if remaining_missing > 0 and 'departement_code' in df.columns:
                df[col] = df.groupby('departement_code')[col].transform(
                    lambda x: x.fillna(x.median())
                )
            
            # Dernier recours
            remaining_missing = df[col].isna().sum()
            if remaining_missing > 0:
                df[col] = df[col].fillna(df[col].mean())
    
    # Filtrer les données pertinentes
    if 'annee' in df.columns:
        df = df[df['annee'] >= 2018]
    
    print(f"✅ Urgences nettoyées (granularité préservée) : {df.shape[0]} lignes")
    return df

def merge_all_data_dashboard_compatible(vaccination_df, emergency_df, iqvia_df, output_path="cleaned_data/"):
    """
    Fusionne les datasets en créant des versions compatibles dashboard
    """
    print("🔄 Fusion des datasets (compatible dashboard)...")
    
    os.makedirs(output_path, exist_ok=True)
    
    # === VERSION 1: Données détaillées (pour analyse avancée) ===
    if not vaccination_df.empty and not emergency_df.empty:
        vaccination_enhanced = vaccination_df.copy()
        vaccination_enhanced['merge_key'] = vaccination_enhanced['departement_code'] + '_' + vaccination_enhanced['annee'].astype(str)
        
        emergency_enhanced = emergency_df.copy()
        emergency_enhanced['merge_key'] = emergency_enhanced['departement_code'] + '_' + emergency_enhanced['annee'].astype(str)
        
        # Fusion
        merged_detailed = pd.merge(
            emergency_enhanced, 
            vaccination_enhanced, 
            on='merge_key', 
            how='left',
            suffixes=('', '_vacc')  # Garder les noms originaux pour les colonnes d'urgences
        )
        
        # Renommer les colonnes critiques pour le dashboard
        # Colonnes département
        dept_cols = [col for col in merged_detailed.columns if 'departement_code' in col]
        if len(dept_cols) > 0:
            merged_detailed['departement_code'] = merged_detailed[dept_cols[0]]
        
        # Colonnes région
        region_cols = [col for col in merged_detailed.columns if 'region' in col and 'code' not in col]
        if len(region_cols) > 0:
            merged_detailed['region'] = merged_detailed[region_cols[0]]
        
        print(f"✅ Version détaillée : {merged_detailed.shape[0]} lignes")
        merged_detailed.to_csv(os.path.join(output_path, "merged_detailed.csv"), index=False)
    
    # === VERSION 2: Données agrégées mensuelles (pour dashboard performant) ===
    if not emergency_df.empty:
        # Agrégation mensuelle pour le dashboard
        monthly_agg = {
            'taux_de_passages_aux_urgences_pour_grippe': 'mean',
            'taux_d_hospitalisations_apres_passages_aux_urgences_pour_grippe': 'mean',
            'taux_d_actes_medicaux_sos_medecins_pour_grippe': 'mean'
        }
        
        group_cols = ['departement_code', 'departement', 'annee', 'mois', 'region', 'region_code']
        available_group_cols = [col for col in group_cols if col in emergency_df.columns]
        available_agg_cols = {k: v for k, v in monthly_agg.items() if k in emergency_df.columns}
        
        if available_group_cols and available_agg_cols:
            monthly_data = emergency_df.groupby(available_group_cols).agg(available_agg_cols).reset_index()
            
            # Fusion avec vaccination
            if not vaccination_df.empty:
                monthly_data = pd.merge(
                    monthly_data,
                    vaccination_df,
                    on=['departement_code', 'annee'],
                    how='left',
                    suffixes=('', '_vacc')
                )
            
            print(f"✅ Version mensuelle (dashboard) : {monthly_data.shape[0]} lignes")
            monthly_data.to_csv(os.path.join(output_path, "merged_monthly_dashboard.csv"), index=False)
    
    # === VERSION 3: Données annuelles (pour overview) ===
    if not emergency_df.empty:
        annual_agg = {
            'taux_de_passages_aux_urgences_pour_grippe': 'mean',
            'taux_d_hospitalisations_apres_passages_aux_urgences_pour_grippe': 'mean',
            'taux_d_actes_medicaux_sos_medecins_pour_grippe': 'mean'
        }
        
        group_cols = ['departement_code', 'departement', 'annee', 'region', 'region_code']
        available_group_cols = [col for col in group_cols if col in emergency_df.columns]
        available_agg_cols = {k: v for k, v in annual_agg.items() if k in emergency_df.columns}
        
        if available_group_cols and available_agg_cols:
            annual_data = emergency_df.groupby(available_group_cols).agg(available_agg_cols).reset_index()
            
            # Fusion avec vaccination
            if not vaccination_df.empty:
                annual_data = pd.merge(
                    annual_data,
                    vaccination_df,
                    on=['departement_code', 'annee'],
                    how='left'
                )
            
            print(f"✅ Version annuelle (overview) : {annual_data.shape[0]} lignes")
            annual_data.to_csv(os.path.join(output_path, "merged_annual_overview.csv"), index=False)
    
    print("💾 Trois versions créées pour différents usages:")
    print("   - merged_detailed.csv : Données hebdomadaires complètes")
    print("   - merged_monthly_dashboard.csv : Agrégation mensuelle (recommandé pour dashboard)")
    print("   - merged_annual_overview.csv : Vue annuelle synthétique")
    
    return {
        'detailed': merged_detailed if 'merged_detailed' in locals() else pd.DataFrame(),
        'monthly': monthly_data if 'monthly_data' in locals() else pd.DataFrame(),
        'annual': annual_data if 'annual_data' in locals() else pd.DataFrame()
    }

def create_dashboard_mapping(final_datasets, output_path="cleaned_data/"):
    """
    Crée un fichier de mapping pour aider le dashboard
    """
    mapping = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "datasets_available": {},
        "column_mapping": {},
        "recommendations": {
            "primary_dataset": "merged_monthly_dashboard.csv",
            "reasons": [
                "Meilleur équilibre performance/détail",
                "Structure stable pour le dashboard",
                "Noms de colonnes standardisés"
            ]
        }
    }
    
    for name, dataset in final_datasets.items():
        if not dataset.empty:
            mapping["datasets_available"][name] = {
                "shape": dataset.shape,
                "columns": list(dataset.columns),
                "size_mb": round(dataset.memory_usage(deep=True).sum() / (1024 * 1024), 2)
            }
    
    # Mapping des colonnes critiques
    if 'monthly' in final_datasets and not final_datasets['monthly'].empty:
        monthly_df = final_datasets['monthly']
        mapping["column_mapping"] = {
            "departement_code": "departement_code" if "departement_code" in monthly_df.columns else "Trouver colonne département",
            "region": "region" if "region" in monthly_df.columns else "Trouver colonne région",
            "annee": "annee" if "annee" in monthly_df.columns else "Trouver colonne année",
            "taux_urgences": "taux_de_passages_aux_urgences_pour_grippe" if "taux_de_passages_aux_urgences_pour_grippe" in monthly_df.columns else "Trouver colonne urgences",
            "taux_hospitalisations": "taux_d_hospitalisations_apres_passages_aux_urgences_pour_grippe" if "taux_d_hospitalisations_apres_passages_aux_urgences_pour_grippe" in monthly_df.columns else "Trouver colonne hospitalisations",
            "taux_sos_medecins": "taux_d_actes_medicaux_sos_medecins_pour_grippe" if "taux_d_actes_medicaux_sos_medecins_pour_grippe" in monthly_df.columns else "Trouver colonne SOS médecins"
        }
    
    with open(os.path.join(output_path, "dashboard_mapping.json"), 'w', encoding='utf-8') as f:
        json.dump(mapping, f, indent=2, ensure_ascii=False)
    
    print("🗺️  Fichier de mapping dashboard créé")
    return mapping

def main_dashboard_compatible():
    """
    Script principal compatible dashboard
    """
    print("🚀 NETTOYAGE COMPATIBLE DASHBOARD")
    print("=" * 50)
    
    # Chemins
    vaccination_file = "data/couvertures-vaccinales-des-adolescent-et-adultes-departement.csv"
    emergency_file = "data/grippe-passages-aux-urgences-et-actes-sos-medecins-departement.csv"
    iqvia_pattern = "data/doses-actes-*.csv"
    
    if not os.path.exists(vaccination_file) or not os.path.exists(emergency_file):
        print("❌ Fichiers manquants")
        return
    
    # 1. Nettoyage
    vaccination_clean = clean_vaccination_coverage(vaccination_file)
    emergency_clean = clean_emergency_data_preserve_granularity(emergency_file)
    iqvia_clean = clean_iqvia_data(iqvia_pattern)
    
    # 2. Fusion multi-niveaux
    final_datasets = merge_all_data_dashboard_compatible(vaccination_clean, emergency_clean, iqvia_clean)
    
    # 3. Création du mapping dashboard
    mapping = create_dashboard_mapping(final_datasets)
    
    # 4. Rapport final
    print("\n📊 RAPPORT FINAL - COMPATIBLE DASHBOARD")
    print("=" * 40)
    
    for name, dataset in final_datasets.items():
        if not dataset.empty:
            print(f"• {name}: {dataset.shape}")
    
    print(f"\n💾 Données sauvegardées dans: cleaned_data/")
    print("🎯 RECOMMANDATION: Utiliser 'merged_monthly_dashboard.csv' pour le dashboard")
    print("📋 Mapping disponible dans: dashboard_mapping.json")

if __name__ == "__main__":
    main_dashboard_compatible()