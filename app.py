"""
Dashboard Streamlit: Reduksi Dimensi PCA vs LDA pada Dataset Wine (UCI)
Rasyiq Firmansyah - 23670015
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="PCA vs LDA - Wine", page_icon="🍷", layout="wide")

COLORS = {"class_0": "#e41a1c", "class_1": "#377eb8", "class_2": "#4daf4a"}
SCENARIO_COLORS = {"Asli (13 fitur)": "#888888",
                   "PCA (2 komponen)": "#377eb8",
                   "LDA (2 komponen)": "#4daf4a"}


# ---------------------------------------------------------------- implementasi manual
class PCAManual:
    def __init__(self, n_components):
        self.n_components = n_components

    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        cov = np.cov(X - self.mean_, rowvar=False)
        vals, vecs = np.linalg.eigh(cov)
        idx = np.argsort(vals)[::-1]
        self.eigenvalues_ = vals[idx]
        self.components_ = vecs[:, idx][:, : self.n_components].T
        self.explained_variance_ratio_ = self.eigenvalues_ / self.eigenvalues_.sum()
        return self

    def transform(self, X):
        return (X - self.mean_) @ self.components_.T

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class LDAManual:
    def __init__(self, n_components):
        self.n_components = n_components

    def fit(self, X, y):
        d = X.shape[1]
        classes = np.unique(y)
        mean_all = X.mean(axis=0)
        S_W, S_B = np.zeros((d, d)), np.zeros((d, d))
        for c in classes:
            Xc = X[y == c]
            mc = Xc.mean(axis=0)
            S_W += (Xc - mc).T @ (Xc - mc)
            diff = (mc - mean_all).reshape(-1, 1)
            S_B += Xc.shape[0] * (diff @ diff.T)
        vals, vecs = np.linalg.eig(np.linalg.inv(S_W) @ S_B)
        vals, vecs = vals.real, vecs.real
        idx = np.argsort(vals)[::-1]
        self.eigenvalues_ = vals[idx]
        self.scalings_ = vecs[:, idx][:, : self.n_components]
        top = self.eigenvalues_[: len(classes) - 1]
        self.explained_variance_ratio_ = top / top.sum()
        return self

    def transform(self, X):
        return X @ self.scalings_

    def fit_transform(self, X, y):
        return self.fit(X, y).transform(X)


# ---------------------------------------------------------------- data
@st.cache_data
def load_data():
    wine = load_wine()
    df = pd.DataFrame(wine.data, columns=wine.feature_names)
    df["class"] = [wine.target_names[i] for i in wine.target]
    return wine, df


wine, df = load_data()
X, y = wine.data, wine.target
feature_names = list(wine.feature_names)
class_names = list(wine.target_names)

X_std = StandardScaler().fit_transform(X)
pca_sk = PCA(n_components=2).fit(X_std)
Z_pca = pca_sk.transform(X_std)
lda_sk = LDA(n_components=2).fit(X_std, y)
Z_lda = lda_sk.transform(X_std)


def scatter2d(Z, prefix, title):
    d = pd.DataFrame({f"{prefix}1": Z[:, 0], f"{prefix}2": Z[:, 1],
                      "kelas": [class_names[i] for i in y]})
    fig = px.scatter(d, x=f"{prefix}1", y=f"{prefix}2", color="kelas",
                     color_discrete_map=COLORS, title=title, opacity=0.8)
    fig.update_traces(marker=dict(size=9, line=dict(width=1, color="black")))
    fig.update_layout(height=430, legend_title_text="")
    return fig


# ---------------------------------------------------------------- sidebar
st.sidebar.title("⚙️ Pengaturan Evaluasi")
test_size = st.sidebar.slider("Proporsi data uji", 0.1, 0.5, 0.3, 0.05)
seed = st.sidebar.number_input("Random state", 0, 9999, 42)
cv_folds = st.sidebar.slider("Jumlah fold cross-validation", 3, 10, 5)
st.sidebar.caption("Default (0.3, 42, 5) sama dengan pengaturan di notebook.")

st.title("🍷 Reduksi Dimensi PCA vs LDA - Dataset Wine")
st.caption("Rasyiq Firmansyah · 23670015 · 178 sampel, 13 fitur kimia, 3 kultivar")

tab_data, tab_pca, tab_lda, tab_eval, tab_pred = st.tabs(
    ["📊 Data", "🔵 PCA", "🟢 LDA", "✅ Evaluasi Model", "🔮 Coba Prediksi"])

# ================================================================ TAB DATA
with tab_data:
    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah sampel", X.shape[0])
    c2.metric("Jumlah fitur", X.shape[1])
    c3.metric("Missing value", int(df.isnull().sum().sum()))

    left, right = st.columns([1, 2])
    with left:
        cnt = df["class"].value_counts().sort_index().reset_index()
        cnt.columns = ["kelas", "jumlah"]
        fig = px.bar(cnt, x="kelas", y="jumlah", color="kelas",
                     color_discrete_map=COLORS, text="jumlah",
                     title="Distribusi kelas")
        fig.update_layout(height=380, showlegend=False)
        st.plotly_chart(fig, width="stretch")
    with right:
        corr = df.drop(columns="class").corr()
        fig = px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                        title="Korelasi antar 13 fitur", aspect="auto")
        fig.update_layout(height=380)
        st.plotly_chart(fig, width="stretch")

    st.subheader("Skala fitur sangat berbeda → perlu standardisasi")
    st.dataframe(df.drop(columns="class").describe().T[["mean", "std", "min", "max"]]
                 .round(3), width="stretch")
    with st.expander("Lihat data mentah"):
        st.dataframe(df, width="stretch")

# ================================================================ TAB PCA
with tab_pca:
    pca_full = PCAManual(n_components=2).fit(X_std)
    evr = pca_full.explained_variance_ratio_
    cum = np.cumsum(evr)
    n95 = int(np.argmax(cum >= 0.95) + 1)

    c1, c2, c3 = st.columns(3)
    c1.metric("Varians PC1", f"{evr[0]*100:.2f}%")
    c2.metric("Varians PC1 + PC2", f"{cum[1]*100:.2f}%")
    c3.metric("Komponen untuk ≥ 95%", n95)

    left, right = st.columns(2)
    with left:
        st.plotly_chart(scatter2d(Z_pca, "PC", "Proyeksi PCA (unsupervised)"),
                        width="stretch")
    with right:
        fig = go.Figure()
        fig.add_bar(x=[f"PC{i+1}" for i in range(13)], y=evr * 100, name="Per komponen")
        fig.add_scatter(x=[f"PC{i+1}" for i in range(13)], y=cum * 100,
                        mode="lines+markers", name="Kumulatif", line=dict(color="red"))
        fig.add_hline(y=95, line_dash="dash", line_color="gray",
                      annotation_text="Batas 95%")
        fig.update_layout(title="Scree plot", height=430,
                          yaxis_title="Explained variance (%)")
        st.plotly_chart(fig, width="stretch")

    st.subheader("Loading: fitur yang paling berpengaruh")
    load = pd.DataFrame(pca_sk.components_.T, index=feature_names, columns=["PC1", "PC2"])
    load = load.sort_values("PC1", key=abs, ascending=False)
    fig = px.imshow(load.T, color_continuous_scale="RdBu_r", zmin=-0.6, zmax=0.6,
                    aspect="auto", text_auto=".2f")
    fig.update_layout(height=260)
    st.plotly_chart(fig, width="stretch")

    with st.expander("Verifikasi implementasi manual vs scikit-learn"):
        same = np.allclose(np.abs(pca_full.transform(X_std)), np.abs(Z_pca))
        st.write("Explained variance ratio manual :", evr[:2].round(4))
        st.write("Explained variance ratio sklearn:", pca_sk.explained_variance_ratio_.round(4))
        st.success("Proyeksi identik (nilai absolut)." if same else "Proyeksi berbeda!")

# ================================================================ TAB LDA
with tab_lda:
    lda_m = LDAManual(n_components=2).fit(X_std, y)
    evr_l = lda_m.explained_variance_ratio_
    c1, c2 = st.columns(2)
    c1.metric("Varians diskriminan LD1", f"{evr_l[0]*100:.2f}%")
    c2.metric("Varians diskriminan LD2", f"{evr_l[1]*100:.2f}%")

    left, right = st.columns(2)
    with left:
        st.plotly_chart(scatter2d(Z_lda, "LD", "Proyeksi LDA (supervised)"),
                        width="stretch")
    with right:
        st.plotly_chart(scatter2d(Z_pca, "PC", "Pembanding: PCA"),
                        width="stretch")
    st.info("LDA memaksimalkan jarak antar kelas, sehingga kelas terpisah lebih tegas. "
            "Jumlah komponen LDA maksimal C − 1 = 2.")

    with st.expander("Verifikasi implementasi manual vs scikit-learn"):
        Z_m = lda_m.transform(X_std)
        for i in range(2):
            r = abs(np.corrcoef(Z_m[:, i], Z_lda[:, i])[0, 1])
            st.write(f"Korelasi LD{i+1} manual vs sklearn: **{r:.4f}**")

# ================================================================ TAB EVALUASI
with tab_eval:
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=int(seed))

    def build(name):
        steps = [StandardScaler()]
        if name.startswith("PCA"):
            steps.append(PCA(n_components=2))
        elif name.startswith("LDA"):
            steps.append(LDA(n_components=2))
        steps.append(LogisticRegression(max_iter=1000))
        return make_pipeline(*steps)

    @st.cache_data
    def evaluate(test_size, seed, cv_folds):
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=seed)
        rows, preds = [], {}
        for name in SCENARIO_COLORS:
            m = build(name).fit(X_tr, y_tr)
            p = m.predict(X_te)
            cv = cross_val_score(build(name), X, y, cv=cv_folds)
            preds[name] = p
            rows.append({
                "Skenario": name,
                "Akurasi Test": accuracy_score(y_te, p),
                "F1 macro (test)": f1_score(y_te, p, average="macro"),
                "Salah prediksi": int((p != y_te).sum()),
                f"CV {cv_folds}-fold (mean)": cv.mean(),
                "CV (std)": cv.std(),
            })
        return pd.DataFrame(rows), preds, y_te

    res, preds, y_te = evaluate(test_size, int(seed), cv_folds)
    cv_col = f"CV {cv_folds}-fold (mean)"

    st.subheader("Ringkasan perbandingan")
    st.dataframe(
        res.style.format({"Akurasi Test": "{:.2%}", "F1 macro (test)": "{:.4f}",
                          cv_col: "{:.2%}", "CV (std)": "{:.4f}"}),
        width="stretch", hide_index=True)

    left, right = st.columns(2)
    with left:
        fig = go.Figure()
        fig.add_bar(x=res["Skenario"], y=res[cv_col] * 100, error_y=dict(
            type="data", array=res["CV (std)"] * 100),
            marker_color=list(SCENARIO_COLORS.values()),
            text=[f"{v*100:.1f}%" for v in res[cv_col]], textposition="inside")
        fig.update_layout(title=f"Akurasi CV {cv_folds}-fold", height=380,
                          yaxis=dict(range=[80, 102], title="Akurasi (%)"))
        st.plotly_chart(fig, width="stretch")
    with right:
        fig = go.Figure()
        fig.add_bar(x=res["Skenario"], y=res["Akurasi Test"] * 100,
                    marker_color=list(SCENARIO_COLORS.values()),
                    text=[f"{v*100:.1f}%" for v in res["Akurasi Test"]],
                    textposition="inside")
        fig.update_layout(title=f"Akurasi data uji (n={len(y_te)})", height=380,
                          yaxis=dict(range=[80, 102], title="Akurasi (%)"))
        st.plotly_chart(fig, width="stretch")

    st.subheader("Confusion matrix & laporan per kelas")
    pick = st.radio("Pilih skenario", list(SCENARIO_COLORS), horizontal=True)
    p = preds[pick]
    cm = confusion_matrix(y_te, p)
    a, b = st.columns([1, 1])
    with a:
        fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                        x=class_names, y=class_names,
                        labels=dict(x="Prediksi", y="Aktual", color="Jumlah"),
                        title=f"Confusion matrix - {pick}")
        fig.update_layout(height=380)
        st.plotly_chart(fig, width="stretch")
    with b:
        rep = pd.DataFrame(classification_report(
            y_te, p, target_names=class_names, output_dict=True)).T.round(3)
        st.dataframe(rep, width="stretch")

    st.subheader("Decision boundary pada ruang 2D")
    st.caption("Logistic Regression dilatih pada data latih yang sudah diproyeksikan; "
               "titik bulat = data latih, berlian = data uji.")
    cols = st.columns(2)
    for col, (name, prefix) in zip(cols, [("PCA (2 komponen)", "PC"), ("LDA (2 komponen)", "LD")]):
        with col:
            pipe = build(name).fit(X_tr, y_tr)
            proj = pipe[:-1]
            clf = pipe[-1]
            Ztr, Zte = proj.transform(X_tr), proj.transform(X_te)
            allz = np.vstack([Ztr, Zte])
            gx = np.linspace(allz[:, 0].min() - 1, allz[:, 0].max() + 1, 200)
            gy = np.linspace(allz[:, 1].min() - 1, allz[:, 1].max() + 1, 200)
            xx, yy = np.meshgrid(gx, gy)
            zz = clf.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
            fig = go.Figure()
            fig.add_trace(go.Heatmap(
                x=gx, y=gy, z=zz, showscale=False, opacity=0.25, hoverinfo="skip",
                colorscale=[[0, "#e41a1c"], [0.5, "#377eb8"], [1, "#4daf4a"]]))
            for k, cn in enumerate(class_names):
                fig.add_scatter(x=Ztr[y_tr == k, 0], y=Ztr[y_tr == k, 1], mode="markers",
                                name=f"{cn} (latih)", marker=dict(color=COLORS[cn], size=7,
                                line=dict(width=1, color="black")))
                fig.add_scatter(x=Zte[y_te == k, 0], y=Zte[y_te == k, 1], mode="markers",
                                name=f"{cn} (uji)", marker=dict(color=COLORS[cn], size=11,
                                symbol="diamond", line=dict(width=1.5, color="black")))
            fig.update_layout(title=name, height=420, xaxis_title=f"{prefix}1",
                              yaxis_title=f"{prefix}2")
            st.plotly_chart(fig, width="stretch")

    st.subheader("Interpretasi")
    best = res.loc[res[cv_col].idxmax()]
    asli, pca_r, lda_r = res.iloc[0], res.iloc[1], res.iloc[2]
    st.markdown(
        f"- Dengan **{len(y_te)} data uji**, selisih satu sampel salah sudah mengubah akurasi "
        f"sekitar {100/len(y_te):.1f} poin, jadi bandingkan juga hasil cross-validation.\n"
        f"- **LDA 2 komponen**: CV {lda_r[cv_col]:.2%} vs data asli {asli[cv_col]:.2%} "
        f"→ selisih {abs(lda_r[cv_col]-asli[cv_col])*100:.2f} poin dengan fitur berkurang 85%.\n"
        f"- **PCA 2 komponen**: CV {pca_r[cv_col]:.2%}, turun "
        f"{(asli[cv_col]-pca_r[cv_col])*100:.2f} poin dari data asli karena hanya "
        f"{pca_sk.explained_variance_ratio_.sum()*100:.1f}% varians yang dipertahankan.\n"
        f"- Skenario terbaik pada pengaturan ini: **{best['Skenario']}**."
    )

# ================================================================ TAB PREDIKSI
with tab_pred:
    st.subheader("Masukkan kimia sampel anggur, lihat posisinya di ruang 2D")
    sample = {}
    cols = st.columns(3)
    for i, f in enumerate(feature_names):
        lo, hi, mu = float(X[:, i].min()), float(X[:, i].max()), float(X[:, i].mean())
        sample[f] = cols[i % 3].slider(f, lo, hi, mu, (hi - lo) / 200)

    x_new = np.array([[sample[f] for f in feature_names]])
    full = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X, y)
    proba = full.predict_proba(x_new)[0]
    pred = class_names[int(np.argmax(proba))]

    scaler = StandardScaler().fit(X)
    z_std = scaler.transform(x_new)
    zp, zl = pca_sk.transform(z_std), lda_sk.transform(z_std)

    c1, c2 = st.columns([1, 2])
    c1.metric("Prediksi kultivar", pred)
    c1.plotly_chart(px.bar(x=class_names, y=proba, color=class_names,
                           color_discrete_map=COLORS, text=[f"{v:.1%}" for v in proba],
                           labels={"x": "", "y": "Probabilitas"}, title="Probabilitas kelas")
                    .update_layout(height=300, showlegend=False, yaxis_range=[0, 1.05]),
                    width="stretch")
    with c2:
        k1, k2 = st.columns(2)
        for col, (Z, zn, prefix, ttl) in zip([k1, k2], [(Z_pca, zp, "PC", "PCA"),
                                                         (Z_lda, zl, "LD", "LDA")]):
            fig = scatter2d(Z, prefix, ttl)
            fig.add_scatter(x=[zn[0, 0]], y=[zn[0, 1]], mode="markers", name="Sampel baru",
                            marker=dict(symbol="star", size=20, color="gold",
                                        line=dict(width=2, color="black")))
            fig.update_layout(height=340)
            col.plotly_chart(fig, width="stretch")
    st.caption("Model prediksi: Logistic Regression pada 13 fitur asli (dilatih dengan seluruh data).")
