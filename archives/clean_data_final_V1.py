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

def clean_emergency_data_preserve_granularity(file_path):
    """
    Version qui conserve la granularité temporelle des données urgences
    """
    print("🏥 Nettoyage des données urgences/SOS Médecins (granularité préservée)...")
    
    df = pd.read_csv(file_path)
    df.columns = [col.lower().replace(' ', '_').replace('é', 'e').replace('è', 'e') for col in df.columns]
    
    # Nettoyage dates et codes départementaux
    if '1er_jour_de_la_semaine' in df.columns:
        df['date'] = pd.to_datetime(df['1er_jour_de_la_semaine'], errors='coerce')
        df['annee'] = df['date'].dt.year
        df['mois'] = df['date'].dt.month
        df['semaine'] = df['date'].dt.isocalendar().week
    
    if 'departement_code' in df.columns:
        df['departement_code'] = df['departement_code'].astype(str).str.zfill(2)
    
    # GESTION AMÉLIORÉE DES VALEURS MANQUANTES (sans agrégation)
    taux_columns = [col for col in df.columns if 'taux' in col]
    
    for col in taux_columns:
        if df[col].isna().sum() > 0:
            print(f"🔍 Gestion des valeurs manquantes pour {col}:")
            missing_count = df[col].isna().sum()
            total_count = len(df)
            missing_percentage = missing_count/total_count*100
            print(f"   - {missing_count}/{total_count} valeurs manquantes ({missing_percentage:.1f}%)")
            
            # STRATÉGIE PAR DÉPARTEMENT ET SEMAINE
            if 'departement_code' in df.columns and 'semaine' in df.columns:
                # Remplacer par la médiane du même département et même semaine de l'année
                df[col] = df.groupby(['departement_code', 'semaine'])[col].transform(
                    lambda x: x.fillna(x.median())
                )
                print(f"   - Remplacés par médiane département/semaine")
            
            # Si des valeurs manquantes persistent, utiliser la médiane par département
            remaining_missing = df[col].isna().sum()
            if remaining_missing > 0 and 'departement_code' in df.columns:
                df[col] = df.groupby('departement_code')[col].transform(
                    lambda x: x.fillna(x.median())
                )
                print(f"   - Remplacés par médiane départementale (manquants restants)")
            
            # Dernier recours: moyenne globale
            remaining_missing = df[col].isna().sum()
            if remaining_missing > 0:
                df[col] = df[col].fillna(df[col].mean())
                print(f"   - Remplacés par moyenne globale (dernier recours)")
    
    # Filtrer les données pertinentes (période cohérente avec les données vaccinales)
    if 'annee' in df.columns:
        df = df[df['annee'] >= 2018]  # Période récente
        print(f"📅 Filtrage sur période 2018+ : {df.shape[0]} lignes restantes")
    
    print(f"✅ Urgences nettoyées (granularité préservée) : {df.shape[0]} lignes")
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

def merge_all_data_preserved(vaccination_df, emergency_df, iqvia_df, output_path="cleaned_data/"):
    """
    Fusionne tous les datasets en préservant la granularité
    """
    print("🔄 Fusion des datasets (granularité préservée)...")
    
    os.makedirs(output_path, exist_ok=True)
    
    # Sauvegarder les datasets individuels nettoyés
    vaccination_df.to_csv(os.path.join(output_path, "vaccination_clean.csv"), index=False)
    emergency_df.to_csv(os.path.join(output_path, "emergency_clean_preserved.csv"), index=False)
    if not iqvia_df.empty:
        iqvia_df.to_csv(os.path.join(output_path, "iqvia_clean.csv"), index=False)
    print("💾 Datasets individuels sauvegardés")
    
    # Fusionner vaccination et urgences au niveau département-année
    if not vaccination_df.empty and not emergency_df.empty:
        # Option 1: Dupliquer les données vaccinales annuelles sur toutes les semaines
        vaccination_enhanced = vaccination_df.copy()
        # Ajouter une clé pour fusion avec toutes les semaines
        vaccination_enhanced['merge_key'] = vaccination_enhanced['departement_code'] + '_' + vaccination_enhanced['annee'].astype(str)
        
        emergency_enhanced = emergency_df.copy()
        emergency_enhanced['merge_key'] = emergency_enhanced['departement_code'] + '_' + emergency_enhanced['annee'].astype(str)
        
        merged_df = pd.merge(
            emergency_enhanced, 
            vaccination_enhanced, 
            on='merge_key', 
            how='left',
            suffixes=('_urg', '_vacc')
        )
        
        # Vérifier les noms de colonnes après fusion
        print(f"🔍 Colonnes après fusion: {list(merged_df.columns)}")
        
        print(f"✅ Fusion préservant granularité : {merged_df.shape[0]} lignes")
        
        # Sauvegarder le dataset fusionné
        merged_df.to_csv(os.path.join(output_path, "merged_preserved_granularity.csv"), index=False)
        print("💾 Dataset fusionné (granularité préservée) sauvegardé")
        
        return merged_df
    
    print("❌ Impossible de fusionner les datasets")
    return pd.DataFrame()

def generate_cleaning_report(vaccination_df, emergency_df, iqvia_df, merged_df, output_path="cleaned_data/"):
    """
    Génère un rapport détaillé du nettoyage
    """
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
    
    # Sauvegarder le rapport
    with open(os.path.join(output_path, "cleaning_report.json"), 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    return report

def compare_finistere_data():
    """Compare les données du Finistère avant/après nettoyage"""
    
    # Données brutes
    raw_df = pd.read_csv("data/grippe-passages-aux-urgences-et-actes-sos-medecins-departement.csv")
    raw_finistere = raw_df[raw_df['Département Code'] == 29]
    
    print("📊 COMPARAISON FINISTÈRE")
    print("=" * 30)
    print(f"Données brutes : {raw_finistere.shape[0]} observations")
    
    # Après ancien nettoyage (avec agrégation)
    def clean_emergency_data_old(file_path):
        """Ancienne version avec agrégation"""
        df = pd.read_csv(file_path)
        df.columns = [col.lower().replace(' ', '_').replace('é', 'e').replace('è', 'e') for col in df.columns]
        
        if '1er_jour_de_la_semaine' in df.columns:
            df['date'] = pd.to_datetime(df['1er_jour_de_la_semaine'], errors='coerce')
            df['annee'] = df['date'].dt.year
        
        if 'departement_code' in df.columns:
            df['departement_code'] = df['departement_code'].astype(str).str.zfill(2)
        
        # Agrégation annuelle (problème!)
        aggregation = {
            'taux_de_passages_aux_urgences_pour_grippe': 'mean',
            'taux_d_hospitalisations_apres_passages_aux_urgences_pour_grippe': 'mean', 
            'taux_d_actes_medicaux_sos_medecins_pour_grippe': 'mean'
        }
        
        group_columns = ['departement_code', 'departement', 'annee']
        available_group_cols = [col for col in group_columns if col in df.columns]
        available_agg_cols = {k: v for k, v in aggregation.items() if k in df.columns}
        
        if available_group_cols and available_agg_cols:
            return df.groupby(available_group_cols).agg(available_agg_cols).reset_index()
        return df
    
    old_clean = clean_emergency_data_old("data/grippe-passages-aux-urgences-et-actes-sos-medecins-departement.csv")
    old_finistere = old_clean[old_clean['departement_code'] == '29']
    print(f"Ancien nettoyage (agrégé) : {old_finistere.shape[0]} observations")
    
    # Après nouveau nettoyage (granularité préservée)
    new_clean = clean_emergency_data_preserve_granularity("data/grippe-passages-aux-urgences-et-actes-sos-medecins-departement.csv")
    new_finistere = new_clean[new_clean['departement_code'] == '29']
    print(f"Nouveau nettoyage (détaillé) : {new_finistere.shape[0]} observations")
    
    # Comparaison des taux
    if 'taux_de_passages_aux_urgences_pour_grippe' in raw_finistere.columns:
        raw_taux = raw_finistere['taux_de_passages_aux_urgences_pour_grippe']
        new_taux = new_finistere['taux_de_passages_aux_urgences_pour_grippe']
        
        print(f"\n📈 Comparaison des taux de passages urgences:")
        print(f"Brutes - Min: {raw_taux.min():.2f}, Max: {raw_taux.max():.2f}, Moyenne: {raw_taux.mean():.2f}")
        print(f"Nettoyé - Min: {new_taux.min():.2f}, Max: {new_taux.max():.2f}, Moyenne: {new_taux.mean():.2f}")
    
    return raw_finistere, old_finistere, new_finistere

def main():
    """
    Script principal de nettoyage avec granularité préservée
    """
    print("🚀 DÉMARRAGE DU NETTOYAGE AVEC GRANULARITÉ PRÉSERVÉE")
    print("=" * 60)
    
    # Chemins des fichiers (à adapter si nécessaire)
    vaccination_file = "data/couvertures-vaccinales-des-adolescent-et-adultes-departement.csv"
    emergency_file = "data/grippe-passages-aux-urgences-et-actes-sos-medecins-departement.csv"
    iqvia_pattern = "data/doses-actes-*.csv"
    
    # Vérification que les fichiers existent
    if not os.path.exists(vaccination_file):
        print(f"❌ Fichier vaccination introuvable: {vaccination_file}")
        return
    if not os.path.exists(emergency_file):
        print(f"❌ Fichier urgences introuvable: {emergency_file}")
        return
    
    # 0. Comparaison pour le Finistère (optionnel)
    print("\n" + "="*50)
    print("COMPARAISON AVANT/APRÈS NETTOYAGE")
    print("="*50)
    raw_finistere, old_finistere, new_finistere = compare_finistere_data()
    
    print("\n" + "="*50)
    print("NETTOYAGE PRINCIPAL")
    print("="*50)
    
    # 1. Nettoyer chaque dataset
    vaccination_clean = clean_vaccination_coverage(vaccination_file)
    emergency_clean = clean_emergency_data_preserve_granularity(emergency_file)
    iqvia_clean = clean_iqvia_data(iqvia_pattern)
    
    # 2. Fusionner en préservant la granularité
    final_df = merge_all_data_preserved(vaccination_clean, emergency_clean, iqvia_clean)
    
    # 3. Vérification pour le Finistère dans le dataset final
    print("\n🔍 VÉRIFICATION POUR LE FINISTÈRE DANS LE DATASET FINAL")
    print("=" * 45)
    
    if not final_df.empty:
        # Vérifier les noms de colonnes disponibles
        print(f"Colonnes disponibles: {list(final_df.columns)}")
        
        # Chercher la colonne département (peut être renommée)
        dept_cols = [col for col in final_df.columns if 'departement' in col.lower() or 'code' in col.lower()]
        print(f"Colonnes département trouvées: {dept_cols}")
        
        if dept_cols:
            dept_col = dept_cols[0]  # Prendre la première colonne département trouvée
            
            # Vérification pour le Finistère (code 29)
            finistere_final = final_df[final_df[dept_col] == '29']
            
            if not finistere_final.empty:
                print(f"📊 Données Finistère finales : {finistere_final.shape[0]} observations")
                
                taux_cols = [col for col in finistere_final.columns if 'taux' in col and 'urgences' in col]
                for col in taux_cols[:2]:  # Afficher seulement les 2 premières colonnes de taux
                    if col in finistere_final.columns:
                        print(f"• {col}:")
                        print(f"  - Min: {finistere_final[col].min():.2f}")
                        print(f"  - Max: {finistere_final[col].max():.2f}")
                        print(f"  - Moyenne: {finistere_final[col].mean():.2f}")
                        print(f"  - Non-nuls: {finistere_final[col].notna().sum()}/{len(finistere_final)}")
                        
                        # Vérifier si la colonne date existe
                        date_cols = [col for col in finistere_final.columns if 'date' in col]
                        if date_cols:
                            date_col = date_cols[0]
                            print(f"  - Période: {finistere_final[date_col].min()} to {finistere_final[date_col].max()}")
    
    # 4. Générer un rapport détaillé
    report = generate_cleaning_report(vaccination_clean, emergency_clean, iqvia_clean, final_df)
    
    print("\n📊 RAPPORT FINAL DU NETTOYAGE")
    print("=" * 40)
    print(f"• Couverture vaccinale : {vaccination_clean.shape}")
    print(f"• Urgences/SOS Médecins : {emergency_clean.shape} (granularité préservée!)")
    print(f"• Données IQVIA : {iqvia_clean.shape}")
    
    if not final_df.empty:
        print(f"• Dataset fusionné : {final_df.shape}")
        
        # Vérifier les colonnes disponibles pour les statistiques
        date_cols = [col for col in final_df.columns if 'date' in col]
        if date_cols:
            date_col = date_cols[0]
            print(f"• Période couverte : {final_df[date_col].min()} to {final_df[date_col].max()}")
        
        # Compter les départements uniques
        dept_cols = [col for col in final_df.columns if 'departement' in col.lower() or 'code' in col.lower()]
        if dept_cols:
            dept_col = dept_cols[0]
            print(f"• Départements uniques : {final_df[dept_col].nunique()}")
    
    print(f"\n💾 Données sauvegardées dans: cleaned_data/")
    print("✅ NETTOYAGE TERMINÉ AVEC SUCCÈS!")
    print("🎯 GRANULARITÉ TEMPORELLE PRÉSERVÉE - PRÊT POUR L'ANALYSE!")

if __name__ == "__main__":
    main()