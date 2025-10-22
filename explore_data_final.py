import pandas as pd
import numpy as np
import os
import glob
from datetime import datetime

def explore_dataset(file_path):
    """
    Explore un dataset et retourne un rapport détaillé
    """
    try:
        print(f"🔍 Analyse de : {os.path.basename(file_path)}")
        encodings = ['utf-8', 'latin-1', 'iso-8859-1', 'windows-1252']
        df = None

        for encoding in encodings:
            try:
                df = pd.read_csv(file_path, encoding=encoding, low_memory=False)
                break
            except UnicodeDecodeError:
                continue

        if df is None:
            return {
                'file_name': os.path.basename(file_path),
                'error': 'Impossible de lire le fichier (encodage non supporté)'
            }

        def convert_to_native(obj):
            if isinstance(obj, (np.integer, np.int64)):
                return int(obj)
            elif isinstance(obj, (np.floating, np.float64)):
                return float(obj)
            elif isinstance(obj, np.bool_):
                return bool(obj)
            elif isinstance(obj, pd.Timestamp):
                return obj.strftime('%Y-%m-%d')
            return obj

        report = {
            'file_name': os.path.basename(file_path),
            'file_size_ko': round(os.path.getsize(file_path) / 1024, 2),
            'shape': df.shape,
            'columns': df.columns.tolist(),
            'data_types': {col: str(dtype) for col, dtype in df.dtypes.items()},
            'missing_values': {col: int(value) for col, value in df.isnull().sum().items()},
            'missing_percentage': {col: round((value / len(df)) * 100, 2) for col, value in df.isnull().sum().items()},
            'duplicate_rows': int(df.duplicated().sum()),
            'basic_stats': {}
        }

        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            numeric_stats = df[numeric_cols].describe()
            report['basic_stats']['numeric'] = {
                col: {
                    stat: convert_to_native(value) 
                    for stat, value in stats.items()
                } 
                for col, stats in numeric_stats.items()
            }

        categorical_cols = df.select_dtypes(include=['object']).columns
        if len(categorical_cols) > 0:
            categorical_stats = {}
            for col in categorical_cols[:5]:
                unique_vals = df[col].dropna().unique()
                categorical_stats[col] = {
                    'unique_count': len(unique_vals),
                    'sample_values': [convert_to_native(val) for val in unique_vals[:5]]
                }
            report['basic_stats']['categorical'] = categorical_stats

        date_columns = []
        for col in df.columns:
            if any(keyword in col.lower() for keyword in ['date', 'time', 'annee', 'year', 'semaine', 'week', 'jour', 'année']):
                date_columns.append(col)
                try:
                    temp_date = pd.to_datetime(df[col], errors='coerce', format='%Y', exact=False)
                    valid_dates = temp_date.dropna()

                    # Si la colonne contient uniquement des années (ex: 2020), pandas peut ne pas reconnaître le format
                    if valid_dates.empty:
                        # Essai de conversion manuelle si ce sont des années
                        if df[col].dropna().astype(str).str.match(r'^\d{4}$').all():
                            years = pd.to_datetime(df[col].dropna().astype(int), format='%Y')
                            report[f'{col}_time_range'] = {
                                'min': years.min().strftime('%Y'),
                                'max': years.max().strftime('%Y')
                            }
                    else:
                        report[f'{col}_time_range'] = {
                            'min': valid_dates.min().strftime('%Y-%m-%d'),
                            'max': valid_dates.max().strftime('%Y-%m-%d')
                        }
                except Exception:
                    pass

        report['potential_date_columns'] = date_columns
        geo_columns = []
        for col in df.columns:
            if any(keyword in col.lower() for keyword in ['departement', 'region', 'ville', 'city', 'code_postal', 'zip', 'commune', 'territoire','région','département']):
                geo_columns.append(col)

        report['potential_geo_columns'] = geo_columns

        report['sample_data'] = df.head(3).applymap(convert_to_native).to_dict('records')

        return report

    except Exception as e:
        return {
            'file_name': os.path.basename(file_path),
            'error': str(e)
        }

def generate_summary_report(reports, output_file="data_exploration_report.txt"):
    """
    Génère un rapport récapitulatif dans un fichier texte
    """
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("RAPPORT D'EXPLORATION DES DONNÉES - HACKATHON GRIPPE\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Généré le : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Nombre de datasets analysés : {len(reports)}\n\n")

        for i, report in enumerate(reports, 1):
            f.write(f"{i}. {report['file_name']}\n")
            f.write("-" * 50 + "\n")

            if 'error' in report:
                f.write(f"❌ ERREUR : {report['error']}\n\n")
                continue

            f.write(f"📊 Taille : {report['shape'][0]} lignes × {report['shape'][1]} colonnes\n")
            f.write(f"💾 Taille fichier : {report['file_size_ko']} Ko\n")
            f.write(f"🔁 Lignes dupliquées : {report['duplicate_rows']}\n\n")

            f.write("📋 COLONNES :\n")
            for col in report['columns']:
                dtype = report['data_types'].get(col, 'N/A')
                missing_pct = report['missing_percentage'].get(col, 0)
                f.write(f"   - {col} ({dtype}) - {missing_pct}% manquants\n")

            f.write(f"\n📍 Colonnes géographiques détectées : {report['potential_geo_columns']}\n")
            f.write(f"📅 Colonnes temporelles détectées : {report['potential_date_columns']}\n")

            for key in report:
                if 'time_range' in key:
                    col_name = key.replace('_time_range', '')
                    f.write(f"   📅 Période {col_name}: {report[key]['min']} à {report[key]['max']}\n")

            f.write("\n" + "=" * 80 + "\n\n")

def main():
    """
    Fonction principale - explore tous les fichiers CSV du dossier data/
    """
    print("🚀 Démarrage de l'exploration automatique des données...")

    os.makedirs('data', exist_ok=True)
    csv_files = glob.glob('data/*.csv') + glob.glob('data/**/*.csv', recursive=True)

    if not csv_files:
        print("❌ Aucun fichier CSV trouvé dans le dossier 'data/'")
        print("📥 Veuillez télécharger les fichiers et les placer dans le dossier 'data/'")
        return

    print(f"📁 {len(csv_files)} fichiers CSV trouvés")

    reports = []
    for file_path in csv_files:
        report = explore_dataset(file_path)
        reports.append(report)

        if 'error' in report:
            print(f"❌ {report['file_name']} : {report['error']}")
        else:
            print(f"✅ {report['file_name']} : {report['shape'][0]}x{report['shape'][1]}")

    generate_summary_report(reports)

    print(f"\n📄 Rapport généré : data_exploration_report.txt")
    print("🎯 Exploration terminée !")

if __name__ == "__main__":
    main()
