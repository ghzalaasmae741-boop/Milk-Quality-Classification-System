import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Qualité du lait cru", page_icon="🥛")

model = joblib.load("best_random_forest_model.joblib")
scaler = joblib.load("scaler.joblib")
df = pd.read_csv("milknew.csv")
df.columns = df.columns.str.strip()

default = [c for c in df.columns if c != "Grade"]
names = list(getattr(scaler, "feature_names_in_", default))

def prepare(data):
    X = data[[n.strip() for n in names]].copy()
    X.columns = names
    Z = scaler.transform(X)
    cols = getattr(model, "feature_names_in_", None)
    return Z if cols is None else pd.DataFrame(Z, columns=cols)

preds = model.predict(prepare(df))
labels = {c: df["Grade"][preds == c].mode().iloc[0].strip().lower()
          for c in model.classes_ if (preds == c).any()}

st.title("🥛 Évaluation de la qualité du lait cru")
st.write("Réalisé par **Asmae Ghzala** (ESTK Kénitra)")
st.write("Encadrant : Pr. Youness Abouqora")

yes_no = {1: "Oui (1)", 0: "Non (0)"}
values = {
    "pH": st.number_input("pH", 3.0, 9.5, 6.6, 0.1),
    "Temprature": st.number_input("Température (°C)", 34, 90, 38),
    "Taste": st.selectbox("Goût normal ?", [1, 0], format_func=yes_no.get),
    "Odor": st.selectbox("Odeur normale ?", [1, 0], format_func=yes_no.get),
    "Fat": st.selectbox("Matière grasse suffisante ?", [1, 0], format_func=yes_no.get),
    "Turbidity": st.selectbox("Turbidité élevée ?", [1, 0], format_func=yes_no.get),
    "Colour": st.number_input("Indice de couleur", 240, 255, 255),
}

if st.button("Analyser le lait", type="primary"):
    result = model.predict(prepare(pd.DataFrame([values])))[0]
    grade = labels.get(result, str(result))
    if grade == "high":
        st.success("Qualité ÉLEVÉE")
    elif grade == "medium":
        st.warning("Qualité MOYENNE")
    else:
        st.error("Qualité FAIBLE")

st.divider()
st.caption("Projet étudiant : ne remplace pas une analyse de laboratoire. "
           "La densité et l'acidité titrable ne sont pas utilisées.")
st.caption("Modèle et données repris de C. N. Asna, F. D. O. Brina et "
           "R. K. D. D. Zayas (University of Mindanao) : "
           "github.com/C-Asn/Milk-Quality-Classification-System")
