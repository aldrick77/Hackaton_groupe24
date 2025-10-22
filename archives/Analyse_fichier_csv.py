import os
import pandas as pd
from openpyxl import Workbook
from openpyxl.utils.dataframe import dataframe_to_rows

dossier_principal = "sources"
bilan_global = []

for root, dirs, files in os.walk(dossier_principal):
    for file in files:
        if file.lower().endswith(".csv"):
            chemin_complet = os.path.join(root, file)
            chemin_relatif = os.path.relpath(chemin_complet, dossier_principal)
            try:
                df = pd.read_csv(chemin_complet)
                if df.empty:
                    raise ValueError("Le fichier CSV est vide.")
                
                nb_lignes, nb_colonnes = df.shape
                colonnes = list(df.columns)
                types = df.dtypes.astype(str).to_dict()
                manquants = df.isnull().sum().to_dict()
                nb_doublons = df.duplicated().sum()

                bilan_global.append({
                    "Nom du fichier": file,
                    "Chemin relatif": chemin_relatif,
                    "Nombre de lignes": nb_lignes,
                    "Nombre de colonnes": nb_colonnes,
                    "Colonnes": ", ".join(colonnes),
                    "Types de données": str(types),
                    "Valeurs manquantes": str(manquants),
                    "Nombre de doublons": nb_doublons
                })
            except Exception as e:
                bilan_global.append({
                    "Nom du fichier": file,
                    "Chemin relatif": chemin_relatif,
                    "Nombre de lignes": "Erreur",
                    "Nombre de colonnes": "Erreur",
                    "Colonnes": "Erreur",
                    "Types de données": "Erreur",
                    "Valeurs manquantes": "Erreur",
                    "Nombre de doublons": f"Erreur de lecture : {str(e)}"
                })

wb = Workbook()
ws = wb.active
ws.title = "Bilan global"

df_bilan = pd.DataFrame(bilan_global)

if not df_bilan.empty:
    for r in dataframe_to_rows(df_bilan, index=False, header=True):
        ws.append(r)

    for col in ws.columns:
        values = [cell.value for cell in col if cell.value is not None]
        if values:
            max_length = max(len(str(v)) for v in values)
            ws.column_dimensions[col[0].column_letter].width = max_length + 2

wb.save("bilan_exploratoire.xlsx")
print("✅ Fichier 'bilan_exploratoire.xlsx' généré avec succès.")