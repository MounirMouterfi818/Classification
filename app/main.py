from fastapi import FastAPI
import joblib
from pathlib import Path
from fastapi import FastAPI, UploadFile, File
import pdfplumber
import io
app = FastAPI()

# Chemin du modèle
chemin_modele = Path(__file__).resolve().parent.parent / "models" / "modele_classification_cv.joblib"

# Chargement du modèle
pipeline = joblib.load(chemin_modele)

@app.get("/")
def accueil():
    return {"message": "Mon API de classification fonctionne !"}

@app.post("/predict")
async def predire(fichier: UploadFile = File(...)):

    contenu = await fichier.read()

    with pdfplumber.open(io.BytesIO(contenu)) as pdf:
        texte_complet = ""

        for page in pdf.pages:
            texte = page.extract_text()

            if texte:
                texte_complet += texte + "\n"

    prediction = pipeline.predict([texte_complet])

    return {
        "nom_fichier": fichier.filename,
        "prediction": str(prediction[0])
    }