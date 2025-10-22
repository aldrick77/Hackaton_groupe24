import pandas as pd
import numpy as np
import os
from datetime import datetime
import re

# Nettoyage des données vaccinales
def clean_vaccination_coverage(file_path):
    print("🧹 On attaque le nettoyage du CSV vaccins...")

    # Lecture du fichier, croisons les doigts
    df = pd.read_csv(file_path)

    #  On vire les colonnes trop vides
    missing_threshold = 0.8
    drop_cols = []
    for col in df.columns:
        if df[col].isna().mean() > missing_threshold:
            drop_cols.append(col)
    if drop_cols:
        print(f"📉 Bye bye colonnes trop vides: {drop_cols}")
        df = df.drop(columns=drop_cols)

    #  Standardisation des noms de colonnes (on fait au plus simple)
    df.columns = [col.lower().replace(' ', '_').replace('é', 'e').replace('è', 'e') for col in df.columns]

    #  Codes départements: on met des zéros devant si besoin
    if 'departement_code' in df.columns:
        df['departement_code'] = df['departement_code'].astype(str).str.zfill(2)

    #  On garde surtout les colonnes grippe, le reste c'est bonus
    grippe_cols = [col for col in df.columns if 'grippe' in col.lower()]
    other_cols = [col for col in df.columns if col not in grippe_cols and col not in ['annee', 'departement_code', 'departement', 'region', 'region_code']]
    print(f"🎯 On garde ces colonnes grippe: {grippe_cols}")

    #  Valeurs manquantes
    for col in df.columns:
        if df[col].dtype in ['float64', 'int64'] and df[col].isna().sum() > 0:
            if 'grippe' in col.lower():
                median_by_year = df.groupby('annee')[col].transform('median')
                df[col] = df[col].fillna(median_by_year)
            else:
                df[col] = df[col].fillna(df[col].median())

    #Calculs maison: taux global estimé 
    if 'grippe_65_ans_et_plus' in df.columns and 'grippe_moins_de_65_ans_a_risque' in df.columns:
        df['grippe_taux_global_estime'] = (df['grippe_65_ans_et_plus'] + df['grippe_moins_de_65_ans_a_risque']) / 2

    print(f"✅ Fini ! {df.shape[0]} lignes, {df.shape[1]} colonnes. On croise les doigts pour la suite.")
    return df

# Nettoyage des urgences
def clean_emergency_data(file_path):
    print("🏥 On nettoie les urgences/SOS Médecins...")

    df = pd.read_csv(file_path)
    df.columns = [col.lower().replace(' ', '_').replace('é', 'e').replace('è', 'e') for col in df.columns]

    # Dates et codes: on essaye de tout remettre au propre
    if '1er_jour_de_la_semaine' in df.columns:
        df['date'] = pd.to_datetime(df['1er_jour_de_la_semaine'], errors='coerce')
        df['annee'] = df['date'].dt.year
        df['mois'] = df['date'].dt.month
        df['semaine'] = df['date'].dt.isocalendar().week

    if 'departement_code' in df.columns:
        df['departement_code'] = df['departement_code'].astype(str).str.zfill(2)

    # Gestion des valeurs manquantes: on fait ce qu'on peut
    taux_cols = [col for col in df.columns if 'taux' in col]
    for col in taux_cols:
        if df[col].isna().sum() > 0:
            print(f"🔍 Manquants dans {col}: {df[col].isna().sum()} / {len(df)}")
            missing_pct = df[col].isna().mean() * 100
            # 1. Peu de manquants: médiane département
            if missing_pct < 5:
                df[col] = df.groupby('departement_code')[col].transform(lambda x: x.fillna(x.median()))
                print("   → Remplacés par médiane départementale")
            # 2. Modéré: médiane région/saison
            elif missing_pct < 20:
                if 'region_code' in df.columns:
                    df[col] = df.groupby(['region_code', 'mois'])[col].transform(lambda x: x.fillna(x.median()))
                    print("   → Médiane région/saison")
                else:
                    df[col] = df.groupby('mois')[col].transform(lambda x: x.fillna(x.median()))
                    print("   → Médiane saisonnière")
            # 3. Beaucoup: on met 0 ou 0.001
            else:
                if 'urgences' in col:
                    df[col] = df[col].fillna(0)
                    print("   → Beaucoup de manquants, on met 0 (pas de cas ?)")
                elif 'hospitalisations' in col:
                    df[col] = df[col].fillna(0.001)
                    print("   → Hospitalisations rares, on met 0.001")
                else:
                    df[col] = df[col].fillna(0)
                    print("   → On met 0, c'est la vie.")

    # Dernière vérif
    for col in taux_cols:
        if df[col].isna().sum() > 0:
            print(f"⚠️  Encore {df[col].isna().sum()} manquants dans {col}, on met la moyenne globale.")
            df[col] = df[col].fillna(df[col].mean())

    # Filtrage sur les années récentes 
    if 'annee' in df.columns:
        df = df[df['annee'] >= 2018]
        print(f"📅 On garde les années 2018+, {df.shape[0]} lignes.")

    # Agrégation annuelle: 
    aggregation = {
        'taux_de_passages_aux_urgences_pour_grippe': 'mean',
        'taux_d_hospitalisations_apres_passages_aux_urgences_pour_grippe': 'mean',
        'taux_d_actes_medicaux_sos_medecins_pour_grippe': 'mean'
    }
    group_cols = ['departement_code', 'departement', 'annee']
    avail_group = [col for col in group_cols if col in df.columns]
    avail_agg = {k: v for k, v in aggregation.items() if k in df.columns}
    if avail_group and avail_agg:
        df_annual = df.groupby(avail_group).agg(avail_agg).reset_index()
        print(f"✅ Urgences agrégées: {df_annual.shape[0]} lignes.")
        return df_annual
    else:
        print("❌ Impossible d'agréger, il manque des colonnes.")
        return df

# Nettoyage IQVIA
def clean_iqvia_data(files_pattern):
    print("💊 Nettoyage IQVIA (doses vaccins)...")
    import glob
    iqvia_files = glob.glob(files_pattern)
    if not iqvia_files:
        print("❌ Aucun fichier IQVIA trouvé, vérifie le pattern !")
        return pd.DataFrame()
    all_data = []
    for file_path in iqvia_files:
        print(f"   → Fichier: {os.path.basename(file_path)}")
        year_match = re.search(r'(\d{4})', os.path.basename(file_path))
        year = int(year_match.group(1)) if year_match else None
        try:
            df = pd.read_csv(file_path)
            df.columns = [col.lower().replace(' ', '_') for col in df.columns]
            if 'date' in df.columns:
                df['date'] = pd.to_datetime(df['date'], errors='coerce')
                if year is None and not df['date'].isna().all():
                    year = df['date'].dt.year.mode()[0]
            if year and 'annee' not in df.columns:
                df['annee'] = year
            all_data.append(df)
        except Exception as e:
            print(f"❌ Erreur sur {file_path}: {e}")
    if all_data:
        combined_df = pd.concat(all_data, ignore_index=True)
        if 'valeur' in combined_df.columns:
            combined_df['valeur'] = combined_df['valeur'].fillna(0)
        if 'variable' in combined_df.columns and 'valeur' in combined_df.columns:
            grippe_vars = combined_df[combined_df['variable'].str.contains('grippe', case=False, na=False)]
            if not grippe_vars.empty:
                annual_grippe = grippe_vars.groupby(['annee', 'variable']).agg({'valeur': 'sum'}).reset_index()
                print(f"✅ IQVIA combiné: {annual_grippe.shape[0]} lignes (grippe)")
                return annual_grippe
        print(f"✅ IQVIA combiné: {combined_df.shape[0]} lignes (tout)")
        return combined_df
    else:
        print("❌ Rien à combiner, dommage.")
        return pd.DataFrame()

# Fusion des datasets ".."
def merge_all_data(vaccination_df, emergency_df, iqvia_df, output_path="cleaned_data/"):
    print("🔄 Fusion des datasets, c'est parti !")
    os.makedirs(output_path, exist_ok=True)
    vaccination_df.to_csv(os.path.join(output_path, "vaccination_clean.csv"), index=False)
    emergency_df.to_csv(os.path.join(output_path, "emergency_clean.csv"), index=False)
    iqvia_df.to_csv(os.path.join(output_path, "iqvia_clean.csv"), index=False)
    print("💾 Sauvegardes faites.")
    if not vaccination_df.empty and not emergency_df.empty:
        merge_cols = ['departement_code', 'annee']
        avail_merge = [col for col in merge_cols if col in vaccination_df.columns and col in emergency_df.columns]
        if avail_merge:
            merged_df = pd.merge(vaccination_df, emergency_df, on=avail_merge, how='inner', suffixes=('_vacc', '_urg'))
            print(f"✅ Fusion OK: {merged_df.shape[0]} lignes.")
            if not iqvia_df.empty:
                print("📊 IQVIA dispo à part (à fusionner plus tard ?)")
            merged_df.to_csv(os.path.join(output_path, "merged_vaccination_emergency.csv"), index=False)
            print("💾 Fusion sauvegardée.")
            return merged_df
        else:
            print("❌ Impossible de fusionner, colonnes manquantes.")
    print("❌ Fusion impossible, vérifie les datasets !")
    return pd.DataFrame()

# Rapport nettoyage, version "tableau de bord"
def generate_cleaning_report(vaccination_df, emergency_df, iqvia_df, merged_df, output_path="cleaned_data/"):
    report = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "datasets": {
            "vaccination": {
                "shape": vaccination_df.shape,
                "columns": list(vaccination_df.columns),
                "memory_mb": round(vaccination_df.memory_usage(deep=True).sum() / (1024 * 1024), 2)
            },
            "emergency": {
                "shape": emergency_df.shape,
                "columns": list(emergency_df.columns),
                "memory_mb": round(emergency_df.memory_usage(deep=True).sum() / (1024 * 1024), 2)
            },
            "iqvia": {
                "shape": iqvia_df.shape,
                "columns": list(iqvia_df.columns) if not iqvia_df.empty else []
            },
            "merged": {
                "shape": merged_df.shape if not merged_df.empty else (0, 0),
                "columns": list(merged_df.columns) if not merged_df.empty else []
            }
        }
    }
    import json
    with open(os.path.join(output_path, "cleaning_report.json"), 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return report

# Main, version à lancer
def main():
    print("🚀 GO! Nettoyage des données, on y croit !")
    print("=" * 60)
    vaccination_file = "data/couvertures-vaccinales-des-adolescent-et-adultes-departement.csv"
    emergency_file = "data/grippe-passages-aux-urgences-et-actes-sos-medecins-departement.csv"
    iqvia_pattern = "data/doses-actes-*.csv"
    if not os.path.exists(vaccination_file):
        print(f"❌ Fichier vaccination absent: {vaccination_file}")
        return
    if not os.path.exists(emergency_file):
        print(f"❌ Fichier urgences absent: {emergency_file}")
        return
    vaccination_clean = clean_vaccination_coverage(vaccination_file)
    emergency_clean = clean_emergency_data(emergency_file)
    iqvia_clean = clean_iqvia_data(iqvia_pattern)
    final_df = merge_all_data(vaccination_clean, emergency_clean, iqvia_clean)
    report = generate_cleaning_report(vaccination_clean, emergency_clean, iqvia_clean, final_df)
    print("\n📊 RAPPORT FINAL DU NETTOYAGE")
    print("=" * 40)
    print(f"• Vaccins: {vaccination_clean.shape}")
    print(f"• Urgences: {emergency_clean.shape}")
    print(f"• IQVIA: {iqvia_clean.shape}")
    if not final_df.empty:
        print(f"• Fusion: {final_df.shape}")
        print(f"• Colonnes finales: {list(final_df.columns)}")
    print(f"\n💾 Données prêtes dans: cleaned_data/")
    print("🎯 On peut passer à l'analyse.")

if __name__ == "__main__":
    main()
