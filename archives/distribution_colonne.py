import pandas as pd
import matplotlib.pyplot as plt
# Remplace par le chemin réel de ton fichier et le nom de la colonne
chemin_fichier = "C:\\Users\\nelma\\Documents\\epitech\\Hackaton_groupe24\\sources\\Passage_aux_urgences_et_actes_sos_medecins\\Passage_aux_urgences_et_actes_sos_medecins\\grippe-passages-aux-urgences-et-actes-sos-medecins-departement.csv"
nom_colonne = "Taux d'actes médicaux SOS médecins pour grippe"

# Lecture du fichier
df = pd.read_csv(chemin_fichier)

# Vérification et affichage
if nom_colonne in df.columns:
    plt.figure(figsize=(10, 6))
    df[nom_colonne].hist(bins=30, edgecolor='black')
    plt.title(f"Distribution de la colonne '{nom_colonne}'")
    plt.xlabel(nom_colonne)
    plt.ylabel("Fréquence")
    plt.grid(True)
    plt.show()
else:
    print(f"❌ La colonne '{nom_colonne}' n'existe pas dans le fichier.")
