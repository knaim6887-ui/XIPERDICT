"""XIPredict - AI-Powered Cyber Threat Prediction"""
import base64, hashlib, hmac, json
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd, plotly.express as px, streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

ROOT = Path(__file__).parent
LOGO = str(ROOT / "assets/xipredict_logo.png")
HISTORY = ROOT / "prediction_history.csv"
DROP = ["attack_type", "is_attack", "sample_id", "timestamp_utc", "src_ip", "dst_ip", "src_port", "service"]
CAT = ["protocol", "dst_port"]
LINEAR = "Linear Regression (référence)"
SCALED = [LINEAR, "Logistic Regression", "SVM"]
COLORS = {"Faible": "#39ff88", "Moyen": "#ffa630", "Élevé": "#ff4057"}
HIGH = {"DDoS", "Ransomware", "Malware", "Botnet", "SQL_Injection", "Man_in_the_Middle"}
ADVICE = {
    "Normal": "Aucune action urgente. Poursuivre la surveillance.",
    "DDoS": "Activer la limitation de débit et le filtrage anti-DDoS, contacter l'hébergeur.",
    "Phishing": "Bloquer l'expéditeur et les liens, réinitialiser les comptes exposés.",
    "SQL_Injection": "Bloquer la source, vérifier les requêtes paramétrées et les journaux de la base.",
    "Brute_Force": "Verrouiller les comptes ciblés et imposer l'authentification multifacteur.",
    "XSS": "Filtrer les entrées, encoder les sorties et renforcer la politique CSP.",
    "Malware": "Isoler la machine et lancer une analyse antimalware complète.",
    "Ransomware": "Isoler immédiatement la machine, préserver les preuves, vérifier les sauvegardes.",
    "Port_Scanning": "Bloquer la source au pare-feu et fermer les ports inutiles.",
    "Man_in_the_Middle": "Vérifier les tables ARP et les certificats, imposer TLS.",
    "Botnet": "Isoler l'hôte et bloquer les communications vers le serveur de commande.",
}

st.set_page_config(page_title="XIPredict", page_icon=LOGO, layout="wide")
bg = base64.b64encode((ROOT / "assets/background.svg").read_bytes()).decode()
st.markdown(f"""<style>
.stApp{{background:#02060d url("data:image/svg+xml;base64,{bg}") center/cover fixed}}
header[data-testid="stHeader"]{{background:transparent}}
[data-testid="stSidebar"],header[data-testid="stHeader"]{{display:none}}
.stMainBlockContainer{{padding-top:.6rem;max-width:1300px}}
div:has(>.st-key-nav),.st-key-nav{{position:sticky;top:0;z-index:999}}
.st-key-nav{{background:#040d18f2;border:1px solid #30e0ff55;border-radius:14px;padding:8px 14px;box-shadow:0 4px 24px #30e0ff33}}
.st-key-nav [role="radiogroup"]{{gap:6px;justify-content:center;flex-wrap:wrap}}
.st-key-nav [role="radiogroup"] label{{margin:0;padding:6px 12px;border:1px solid #30e0ff33;border-radius:20px;cursor:pointer;transition:.25s}}
.st-key-nav [role="radiogroup"] label>div:first-child{{display:none}}
.st-key-nav [role="radiogroup"] label p{{font-size:.85rem}}
.st-key-nav [role="radiogroup"] label:hover{{border-color:#30e0ff;box-shadow:0 0 10px #30e0ff66}}
.st-key-nav [role="radiogroup"] label:has(input:checked){{background:#30e0ff;box-shadow:0 0 14px #30e0ffaa}}
.st-key-nav [role="radiogroup"] label:has(input:checked) p{{color:#02101a;font-weight:700}}
[class*="st-key-page_"],.st-key-login{{animation:in .6s ease both}}
[class*="st-key-page_"]{{background:#030b15b8;padding:1.2rem;border-radius:14px}}
.st-key-login{{background:#040e1bee;padding:2rem;border:1px solid #30e0ff55;border-radius:16px;box-shadow:0 0 40px #30e0ff33}}
[data-testid="stMetric"]{{background:#06121fdd;border:1px solid #30e0ff44;border-radius:10px;padding:12px;box-shadow:0 0 16px #30e0ff22;animation:in .8s ease both}}
[data-testid="stMetricValue"]{{color:#30e0ff}} .stPlotlyChart{{animation:in 1.1s ease both}}
.stButton button{{border:1px solid #30e0ff;box-shadow:0 0 14px #30e0ff55}}
.result{{border:2px solid;border-radius:14px;padding:18px;background:#06121f;animation:in 1s ease both}}
@keyframes in{{from{{opacity:0;transform:translateY(16px)}}to{{opacity:1;transform:none}}}}
.hero{{position:relative;overflow:hidden;border-radius:16px;margin-bottom:1rem;animation:glow 3s ease-in-out infinite alternate}}
.hero img{{width:100%;display:block}} .hero .fx{{position:absolute;inset:0;pointer-events:none}}
@keyframes glow{{from{{box-shadow:0 0 12px #30e0ff44}}to{{box-shadow:0 0 42px #30e0ffaa}}}}
.hero img{{height:300px;object-fit:cover}}
[data-testid="stSlider"]{{padding:0 6px}}
.stButton button{{transition:all .25s}} .stButton button:hover{{transform:translateY(-2px);box-shadow:0 0 28px #30e0ff}}
.stButton button[kind="primary"]{{color:#020a14;font-weight:800;letter-spacing:2px}}
.st-key-nav [role="radiogroup"] label>div>div:not([data-testid="stMarkdownContainer"]){{display:none}}
.st-key-nav [role="radiogroup"]{{flex-wrap:nowrap;overflow-x:auto}} .st-key-nav [role="radiogroup"] label{{white-space:nowrap;padding:5px 10px}}
.st-key-nav [role="radiogroup"] label p{{font-size:.78rem}}
html{{font-size:clamp(16px,1.05vw,24px)}}
.stMainBlockContainer{{max-width:100%!important;padding-left:2.5vw!important;padding-right:2.5vw!important}}
.st-key-nav [role="radiogroup"]{{justify-content:space-evenly}}
.st-key-nav [role="radiogroup"] label p{{font-size:.9rem}}
.st-key-nav img{{min-width:11rem}}
.hero img{{height:40vh;min-height:280px}}
@media(max-width:700px){{html{{font-size:14px}}}}
</style>""", unsafe_allow_html=True)

def login():
    _, mid, _ = st.columns([1, 1.4, 1])
    with mid, st.container(key="login"):
        st.image(LOGO, width="stretch")
        user = st.text_input("Username")
        pwd = st.text_input("Password", type="password")
        if st.button("Login", width="stretch"):
            a = st.secrets["auth"]
            h = hashlib.pbkdf2_hmac("sha256", pwd.encode(), bytes.fromhex(a["salt"]), 200000).hex()
            if hmac.compare_digest(h, a["hash"]) and user == a["username"]:
                st.session_state.auth = True
                st.rerun()
            st.error("Identifiants incorrects.")

@st.cache_data
def load_default():
    return pd.read_csv(ROOT / "dataset.csv")

def load():
    return st.session_state.get("data", load_default())

@st.cache_resource(show_spinner="Entraînement des cinq modèles (quelques minutes au premier lancement)...")
def train_on(data):
    df = data.drop_duplicates().fillna(0)
    le = LabelEncoder()
    y = le.fit_transform(df["attack_type"])
    X = df.drop(columns=DROP, errors="ignore")
    X["dst_port"] = X["dst_port"].astype(int)
    X = pd.get_dummies(X, columns=CAT, dtype=int)
    Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=.30, random_state=42, stratify=y)
    Xva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=.50, random_state=42, stratify=ytmp)
    scaler = StandardScaler().fit(Xtr)
    models = {
        "XGBoost": XGBClassifier(n_estimators=100, max_depth=4, learning_rate=.1, eval_metric="mlogloss", random_state=42, n_jobs=2),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=2),
        "SVM": SVC(kernel="rbf", C=1.0),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        LINEAR: LinearRegression(),
    }
    rows, matrices = [], {}
    for name, m in models.items():
        tr, va, te = [scaler.transform(a) if name in SCALED else a for a in (Xtr, Xva, Xte)]
        m.fit(tr, ytr)
        for split, data, truth in (("Validation", va, yva), ("Test", te, yte)):
            p = m.predict(data)
            if name == LINEAR:
                p = np.clip(np.rint(p), 0, len(le.classes_) - 1).astype(int)
            kw = dict(average="macro", zero_division=0)
            rows.append({"Modèle": name, "Jeu": split, "Accuracy": accuracy_score(truth, p),
                         "Precision": precision_score(truth, p, **kw), "Recall": recall_score(truth, p, **kw),
                         "F1-Score": f1_score(truth, p, **kw)})
        matrices[name] = confusion_matrix(yte, p, labels=range(len(le.classes_)))
    res = pd.DataFrame(rows)
    val = res[(res["Jeu"] == "Validation") & (res["Modèle"] != LINEAR)]
    best = val.loc[val["F1-Score"].idxmax(), "Modèle"]
    return models, scaler, list(X.columns), list(le.classes_), res, matrices, best

def train():
    return train_on(load())

def encode(df, columns):
    X = df.drop(columns=DROP, errors="ignore").fillna(0)
    return pd.get_dummies(X, columns=CAT, dtype=int).reindex(columns=columns, fill_value=0)

def prepare(raw):
    """Vérifie et nettoie un fichier importé."""
    features = list(load_default().drop(columns=DROP).columns)
    missing = [c for c in features + CAT if c not in raw.columns]
    if missing:
        raise ValueError("Colonnes manquantes : " + ", ".join(missing))
    df = raw.copy()
    df[features] = df[features].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    df["dst_port"] = pd.to_numeric(df["dst_port"], errors="coerce").fillna(0).astype(int)
    df["protocol"] = df["protocol"].fillna("0").astype(str)
    return df

def upload():
    st.title("Dataset Upload")
    st.write("Importez un CSV ayant les mêmes colonnes que le dataset d'origine. La colonne attack_type n'est nécessaire que pour entraîner les modèles.")
    st.download_button("Télécharger un exemple de format", load_default().head(20).to_csv(index=False), "exemple.csv")
    if "data" in st.session_state:
        st.success(f"Dataset actif : {st.session_state.source} ({len(st.session_state.data):,} lignes)")
        if st.button("Revenir au dataset d'origine"):
            del st.session_state["data"], st.session_state["source"]
            st.rerun()
    file = st.file_uploader("Votre dataset (CSV)", type="csv")
    if file is None:
        return
    try:
        df = prepare(pd.read_csv(file, on_bad_lines="skip"))
    except Exception as e:
        st.error(f"Fichier non utilisable. {e}")
        return
    if df.empty:
        st.error("Le fichier ne contient aucune ligne.")
        return
    st.write(f"{len(df):,} lignes, {df.shape[1]} colonnes")
    st.dataframe(df.head(), hide_index=True)

    st.subheader("Analyser ce fichier avec les modèles actifs")
    models, scaler, columns, classes, *_, best = train()
    name = st.selectbox("Modèle d'analyse", [m for m in models if m != LINEAR], index=[m for m in models if m != LINEAR].index(best))
    if st.button("Analyser le fichier"):
        X = encode(df, columns)
        p = models[name].predict(scaler.transform(X) if name in SCALED else X)
        out = df.assign(prediction=[classes[int(i)] for i in p])
        count = out["prediction"].value_counts().rename_axis("Classe").reset_index(name="Nombre")
        chart(px.bar(count, x="Classe", y="Nombre", title="Résultats de l'analyse", color_discrete_sequence=["#30e0ff"]))
        if "attack_type" in out:
            known = out.dropna(subset=["attack_type"])
            st.metric("Accord avec vos étiquettes", f"{(known['attack_type'] == known['prediction']).mean():.2%}")
        st.download_button("Télécharger les résultats", out.to_csv(index=False), "resultats.csv", on_click="ignore")

    st.subheader("Utiliser ce fichier dans toute l'application")
    if "attack_type" not in df:
        st.info("Ajoutez une colonne attack_type pour pouvoir entraîner les modèles sur ce fichier.")
        return
    labelled = df.dropna(subset=["attack_type"])
    labelled = labelled.assign(attack_type=labelled["attack_type"].astype(str))
    if len(labelled) > 50000:
        labelled = labelled.sample(50000, random_state=42)
        st.caption("Fichier volumineux : un échantillon de 50 000 lignes sera utilisé.")
    counts = labelled.drop_duplicates().fillna(0)["attack_type"].value_counts()
    if len(counts) < 2 or counts.min() < 10:
        st.warning("L'entraînement demande au moins 2 classes et 10 lignes distinctes par classe.")
    elif st.button("Entraîner sur ce dataset", type="primary"):
        train_on(labelled)
        st.session_state.data, st.session_state.source = labelled, file.name
        st.rerun()

def history():
    cols = ["date", "modele", "resultat", "risque", "confiance", "variables"]
    return pd.read_csv(HISTORY) if HISTORY.exists() else pd.DataFrame(columns=cols)

def chart(fig):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=10, r=10, t=45, b=10), transition_duration=600)
    st.plotly_chart(fig, width="stretch")

def kpis(values):
    for c, (k, v) in zip(st.columns(len(values)), values.items()):
        c.metric(k, v)

def dashboard():
    df = load(); *_, res, _, best = train(); h = history()
    attacks = df[df["attack_type"] != "Normal"]
    kpis({"Échantillons analysés": f"{len(df):,}", "Attaques étiquetées": f"{len(attacks):,}",
          "Classes d'attaques": attacks["attack_type"].nunique(), "Prédictions effectuées": len(h)})
    st.subheader(f"Performance du meilleur modèle : {best} (test)")
    r = res[(res["Modèle"] == best) & (res["Jeu"] == "Test")].iloc[0]
    kpis({k: f"{r[k]:.2%}" for k in ["Accuracy", "Precision", "Recall", "F1-Score"]})
    st.caption("Precision, Recall et F1 en moyenne macro. Données synthétiques : ces scores ne garantissent rien sur un réseau réel.")
    count = attacks["attack_type"].value_counts().rename_axis("Attaque").reset_index(name="Nombre")
    a, b = st.columns(2)
    with a:
        chart(px.bar(count, x="Nombre", y="Attaque", orientation="h", title="Distribution des attaques", color_discrete_sequence=["#30e0ff"]))
    with b:
        chart(px.pie(count, names="Attaque", values="Nombre", hole=.6, title="Répartition des catégories"))
    a, b = st.columns(2)
    with a:
        chart(px.histogram(df.assign(Trafic=np.where(df["attack_type"] == "Normal", "Normal", "Attaque")), x="protocol", color="Trafic", barmode="group", title="Trafic par protocole", color_discrete_sequence=["#30e0ff", "#30e0ff"]))
    with b:
        med = df.groupby("attack_type")["packet_rate_pps"].median().reset_index()
        chart(px.bar(med, x="attack_type", y="packet_rate_pps", log_y=True, title="Débit médian de paquets par classe", color_discrete_sequence=["#30e0ff"]))
    st.subheader("Dernières prédictions")
    if h.empty: st.info("Aucune prédiction. Lancez-en une depuis Attack Prediction.")
    else: st.dataframe(h.drop(columns="variables").tail(8).iloc[::-1], hide_index=True, width="stretch")

def prediction():
    df = load(); models, scaler, columns, classes, res, _, best = train()
    st.title("Attack Prediction")
    attacks = sorted(c for c in df["attack_type"].dropna().unique() if c != "Normal")
    if not attacks:
        st.info("Le dataset actif ne contient aucun type d'attaque.")
        return
    a, b, c = st.columns(3)
    attack = a.selectbox("Scénario d'attaque à construire", attacks)
    name = b.selectbox("Modèle", list(models), index=list(models).index(best))
    start = c.selectbox("Valeurs de départ", ["Médianes de ce scénario", "Médianes de tout le trafic"])
    sub = df[df["attack_type"] == attack] if start == "Médianes de ce scénario" else df
    key = f"{attack}|{start}|{st.session_state.get('source', 'origine')}"

    # variables qui distinguent le plus ce scénario du reste du dataset (écart de rang moyen)
    feats = df.drop(columns=DROP + CAT, errors="ignore")
    feats = feats.loc[:, feats.nunique() > 1]
    rank = feats.rank(pct=True)
    gap = (rank[df["attack_type"] == attack].mean() - rank.mean()).abs().sort_values(ascending=False)
    top = list(gap.index[:9])
    values = {c: float(v) for c, v in sub.drop(columns=DROP + CAT, errors="ignore").median().fillna(0).items()}

    def sliders(cols):
        for n in range(0, len(cols), 3):
            for box, col in zip(st.columns(3), cols[n:n + 3]):
                cast = int if (df[col].dropna() % 1 == 0).all() else float
                with box, st.container(border=True):
                    values[col] = st.slider(col, cast(df[col].min()), cast(df[col].max()), cast(values[col]), key=f"{col}|{key}")
                    st.caption(f"Plage : {cast(df[col].min()):,} à {cast(df[col].max()):,}")

    st.subheader(f"Paramètres clés : {attack}")
    st.caption("Les neuf variables qui séparent le plus ce type d'attaque dans le dataset.")
    sliders(top)
    with st.expander("Autres variables utilisées par le modèle"):
        for col, box in zip(CAT, st.columns(2)):
            opts = sorted(df[col].dropna().unique())
            values[col] = box.selectbox(col, opts, index=opts.index(sub[col].mode()[0]), key=f"{col}|{key}")
        sliders([c for c in feats.columns if c not in top])

    if st.button("LAUNCH PREDICTION", type="primary", width="stretch"):
        row = pd.get_dummies(pd.DataFrame([values]), columns=CAT, dtype=int).reindex(columns=columns, fill_value=0)
        data = scaler.transform(row) if name in SCALED else row
        m, conf, score = models[name], None, None
        out = m.predict(data)[0]
        if name == LINEAR:
            score = float(out)
            out = int(np.clip(np.rint(out), 0, len(classes) - 1))
        elif hasattr(m, "predict_proba"):
            conf = float(m.predict_proba(data)[0].max())
        label = classes[int(out)]
        risk = "Élevé" if label in HIGH else "Moyen" if label != "Normal" else "Faible"
        if risk == "Faible" and (name == LINEAR or (conf is not None and conf < .6)):
            risk = "Moyen"
        entry = {"date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "modele": name, "resultat": label,
                 "risque": risk, "confiance": conf, "variables": json.dumps(values, default=lambda o: o.item())}
        pd.DataFrame([entry]).to_csv(HISTORY, mode="a", header=not HISTORY.exists(), index=False)
        detail = f"Confiance : {conf:.1%}" if conf is not None else "Confiance non disponible pour ce modèle"
        if score is not None:
            detail = f"Sortie numérique de référence : {score:.2f} (pas une probabilité)"
        match = "correspond au" if label == attack else "diffère du"
        st.markdown(f"""<div class="result" style="border-color:{COLORS[risk]};box-shadow:0 0 30px {COLORS[risk]}66">
<p>Prédiction du modèle</p><h2 style="color:{COLORS[risk]}">{label}</h2><p><b>Niveau de risque : {risk}</b> | {detail} | Modèle : {name}</p>
<p>Ce résultat {match} scénario construit ({attack}). Le modèle n'a reçu que les variables de trafic, pas le nom du scénario.</p>
<p><b>Recommandation :</b> {ADVICE.get(label, "Analyser les journaux.")}</p></div>""", unsafe_allow_html=True)

def analytics():
    models, *_, classes, res, matrices, best = train()
    st.title("Model Analytics")
    split = st.radio("Jeu évalué", ["Validation", "Test"], horizontal=True)
    t = res[res["Jeu"] == split].drop(columns="Jeu")
    st.dataframe(t.style.format({c: "{:.2%}" for c in t.columns[1:]}), hide_index=True, width="stretch")
    st.caption(f"Meilleur classifieur choisi sur la validation : {best}. La régression linéaire est une référence : sa sortie arrondie suppose un ordre entre classes qui n'existe pas.")
    chart(px.bar(t.melt("Modèle", var_name="Métrique", value_name="Score"), x="Modèle", y="Score", color="Métrique", barmode="group", title="Comparaison des modèles"))
    name = st.selectbox("Matrice de confusion (test)", list(models))
    chart(px.imshow(matrices[name], x=classes, y=classes, text_auto=True, aspect="auto", color_continuous_scale="Tealgrn", labels=dict(x="Prédit", y="Réel")))

def history_page(alerts=False):
    st.title("Security Alerts" if alerts else "Prediction History")
    h = history()
    if alerts:
        for c, (k, color) in zip(st.columns(3), COLORS.items()):
            c.markdown(f"<h3 style='color:{color}'>Risque {k.lower()} : {(h['risque'] == k).sum()}</h3>", unsafe_allow_html=True)
        h = h[h["risque"] != "Faible"]
    if h.empty:
        st.info("Aucune alerte." if alerts else "Aucune prédiction enregistrée.")
        return
    for c, col in zip(st.columns(3), ["risque", "modele", "resultat"]):
        sel = c.multiselect(col.capitalize(), sorted(h[col].unique()), key=f"{col}{alerts}")
        if sel: h = h[h[col].isin(sel)]
    if h.empty:
        st.info("Aucun événement ne correspond aux filtres.")
        return
    h = h.iloc[::-1]
    st.dataframe(h.drop(columns="variables").style.map(lambda v: f"color:{COLORS.get(v, '')}", subset=["risque"]), hide_index=True, width="stretch")
    i = st.selectbox("Détail d'un événement", h.index, format_func=lambda i: f"{h.at[i, 'date']} - {h.at[i, 'resultat']}")
    st.info(ADVICE.get(h.at[i, "resultat"], ""))
    st.dataframe(pd.DataFrame(json.loads(h.at[i, "variables"]).items(), columns=["Variable", "Valeur"]).astype(str), hide_index=True, width="stretch")
    st.download_button("Télécharger en CSV", h.to_csv(index=False), "xipredict_history.csv")

def about():
    st.image(LOGO, width=520)
    st.markdown("""### About XIPredict
Projet pédagogique de classification de flux réseau : trafic normal et dix types d'attaques.

Chaîne de traitement : suppression des doublons, valeurs manquantes remplacées par 0, encodage du protocole et du port,
découpage stratifié 70/15/15, normalisation ajustée sur l'entraînement seul.

Le niveau de risque est une règle de l'application (selon la classe prédite et la confiance), pas une sortie des modèles.
Les données sont synthétiques.""")

if not st.session_state.get("auth"):
    login()
    st.stop()
PAGES = {"Dashboard": dashboard, "Attack Prediction": prediction, "Model Analytics": analytics,
         "Dataset Upload": upload,
         "Prediction History": history_page, "Security Alerts": lambda: history_page(True), "About XIPredict": about}
with st.container(key="nav"):
    logo, menu, out = st.columns([1.5, 7.4, 1.1], vertical_alignment="center")
    logo.image(str(ROOT / "assets/logo_compact.png"), width=150)
    page = menu.radio("Navigation", list(PAGES), horizontal=True, label_visibility="collapsed")
    if out.button("Quitter", width="stretch"):
        st.session_state.clear()
        st.rerun()
with st.container(key=f"page_{list(PAGES).index(page)}"):
    PAGES[page]()
