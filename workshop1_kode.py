import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')


# 1. Indlæs data

df = pd.read_csv('/mnt/user-data/uploads/medical_students_dataset.csv')
print("Shape:", df.shape)
print("\nKolonner:", df.columns.tolist())
print("\nDatatyper:\n", df.dtypes)

# 2. Identificer manglende data

missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
missing_df = pd.DataFrame({'Manglende værdier': missing, 'Procent (%)': missing_pct})
print("\n=== Manglende data ===")
print(missing_df[missing_df['Manglende værdier'] > 0])


# 3. Visualiser manglende data

fig, ax = plt.subplots(figsize=(10, 5))
cols_with_missing = missing_df[missing_df['Manglende værdier'] > 0].index.tolist()
pcts = missing_df.loc[cols_with_missing, 'Procent (%)']
bars = ax.bar(cols_with_missing, pcts, color='steelblue', edgecolor='white')
ax.set_title('Andel manglende værdier per kolonne', fontsize=14, fontweight='bold')
ax.set_ylabel('Procent manglende (%)')
ax.set_xlabel('Kolonne')
ax.set_ylim(0, 15)
ax.axhline(y=10, color='red', linestyle='--', alpha=0.7, label='10% grænse')
ax.legend()
plt.xticks(rotation=30, ha='right')
for bar, pct in zip(bars, pcts):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
            f'{pct:.1f}%', ha='center', va='bottom', fontsize=9)
plt.tight_layout()
plt.savefig('/home/claude/fig1_missing_overview.png', dpi=150)
plt.close()
print("Gemt: fig1_missing_overview.png")


# 4. Brug et subset til beregning (200k rækker er tungt for min bærbar)

df_sample = df.sample(n=5000, random_state=42).reset_index(drop=True)

# Numeriske og kategoriske kolonner
num_cols = ['Age', 'Height', 'Weight', 'BMI', 'Temperature', 'Heart Rate', 'Cholesterol']
cat_cols = ['Gender', 'Blood Type', 'Diabetes', 'Smoking']
target_col = 'Diabetes'  # Klassifikations-target

# 5. MCAR-test: Little's MCAR test (simpel approx.)
# Vi tester om manglende data er tilfældige (MCAR) ved at sammenligne
# middelværdier for observerede vs. manglende grupper

print("\n=== MCAR analyse: Sammenligning af middelværdier ===")
for col in num_cols:
    mask_missing = df_sample[col].isnull()
    if mask_missing.sum() > 0:
        for other in num_cols:
            if other != col and df_sample[other].notnull().any():
                mean_observed = df_sample.loc[~mask_missing, other].mean()
                mean_missing = df_sample.loc[mask_missing, other].mean()
                diff = abs(mean_observed - mean_missing)
                if diff > 0.5:
                    print(f"  {col} mangler → {other}: obs={mean_observed:.2f}, miss={mean_missing:.2f} (diff={diff:.2f})")

# 6. Imputeringsmetode 1: Mean/Mode imputation

df_mean = df_sample.copy()

# Numeriske: erstat med middelværdi
num_imputer = SimpleImputer(strategy='mean')
df_mean[num_cols] = num_imputer.fit_transform(df_mean[num_cols])

# Kategoriske: erstat med hyppigste værdi (mode)
cat_imputer = SimpleImputer(strategy='most_frequent')
df_mean[cat_cols] = cat_imputer.fit_transform(df_mean[cat_cols])

print("\nMean/Mode imputation færdig. Manglende værdier tilbage:", df_mean.isnull().sum().sum())

# 7. Imputeringsmetode 2: KNN imputation

df_knn = df_sample.copy()

# Encode kategoriske til numeriske midlertidigt

le = LabelEncoder()
cat_encoded = {}
for col in cat_cols:
    df_knn[col] = df_knn[col].astype(str)
    df_knn[col] = df_knn[col].replace('nan', np.nan)
    non_null = df_knn[col].dropna()
    le.fit(non_null)
    cat_encoded[col] = le
    df_knn[col] = df_knn[col].map(lambda x: le.transform([x])[0] if pd.notna(x) and x in le.classes_ else np.nan)

all_cols = num_cols + cat_cols
knn_imputer = KNNImputer(n_neighbors=5)
df_knn[all_cols] = knn_imputer.fit_transform(df_knn[all_cols])

# Decode kategoriske tilbage
for col in cat_cols:
    df_knn[col] = df_knn[col].round().astype(int)
    le = cat_encoded[col]
    df_knn[col] = df_knn[col].clip(0, len(le.classes_)-1)
    df_knn[col] = le.inverse_transform(df_knn[col])

print("KNN imputation færdig. Manglende værdier tilbage:", df_knn.isnull().sum().sum())

# 8. Visualiser: BMI fordeling før/efter imputation

fig, axes = plt.subplots(1, 3, figsize=(14, 4))

axes[0].hist(df_sample['BMI'].dropna(), bins=40, color='gray', edgecolor='white', alpha=0.8)
axes[0].set_title('BMI – Originalt (med NaN)', fontweight='bold')
axes[0].set_xlabel('BMI')
axes[0].set_ylabel('Antal')

axes[1].hist(df_mean['BMI'], bins=40, color='steelblue', edgecolor='white', alpha=0.8)
axes[1].set_title('BMI – Mean Imputation', fontweight='bold')
axes[1].set_xlabel('BMI')

axes[2].hist(df_knn['BMI'], bins=40, color='darkorange', edgecolor='white', alpha=0.8)
axes[2].set_title('BMI – KNN Imputation', fontweight='bold')
axes[2].set_xlabel('BMI')

plt.suptitle('BMI-fordeling: Original vs. imputeringsmetoder', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('/home/claude/fig2_bmi_distribution.png', dpi=150)
plt.close()
print("Gemt: fig2_bmi_distribution.png")

# 9. Sammenlign med klassifikator (Diabetes-prediktion)

def prepare_features(df_in):
    df_f = df_in.copy()
    le_enc = LabelEncoder()
    for col in ['Gender', 'Blood Type', 'Smoking']:
        df_f[col] = le_enc.fit_transform(df_f[col].astype(str))
    target_le = LabelEncoder()
    y = target_le.fit_transform(df_f[target_col].astype(str))
    X = df_f[num_cols + ['Gender', 'Blood Type', 'Smoking']]
    return X, y

# Ingen imputation (listwise deletion)

df_complete = df_sample.dropna()
df_complete_encoded = df_complete.copy()
le_tmp = LabelEncoder()
for col in ['Gender', 'Blood Type', 'Diabetes', 'Smoking']:
    df_complete_encoded[col] = le_tmp.fit_transform(df_complete_encoded[col].astype(str))
X_raw = df_complete_encoded[num_cols + ['Gender', 'Blood Type', 'Smoking']]
y_raw = df_complete_encoded[target_col]

clf = RandomForestClassifier(n_estimators=50, random_state=42)
score_raw = cross_val_score(clf, X_raw, y_raw, cv=5, scoring='accuracy').mean()

X_mean, y_mean = prepare_features(df_mean)
score_mean = cross_val_score(clf, X_mean, y_mean, cv=5, scoring='accuracy').mean()

X_knn, y_knn = prepare_features(df_knn)
score_knn = cross_val_score(clf, X_knn, y_knn, cv=5, scoring='accuracy').mean()

print(f"\n=== Klassifikationsresultater (Random Forest, 5-fold CV) ===")
print(f"Listwise deletion (ingen imputation): {score_raw:.4f}  (n={len(X_raw)})")
print(f"Mean/Mode imputation:                 {score_mean:.4f}  (n={len(X_mean)})")
print(f"KNN imputation:                       {score_knn:.4f}  (n={len(X_knn)})")

# 10. Visualiser klassifikationsresultater

fig, ax = plt.subplots(figsize=(8, 5))
methods = ['Listwise\nDeletion', 'Mean/Mode\nImputation', 'KNN\nImputation']
scores = [score_raw, score_mean, score_knn]
colors = ['gray', 'steelblue', 'darkorange']
bars = ax.bar(methods, scores, color=colors, edgecolor='white', width=0.5)
ax.set_ylim(0.85, 1.0)
ax.set_title('Random Forest Klassifikationsnøjagtighed\n(5-fold krydsvalidering, target: Diabetes)', fontweight='bold')
ax.set_ylabel('Nøjagtighed (Accuracy)')
for bar, score in zip(bars, scores):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
            f'{score:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=12)
plt.tight_layout()
plt.savefig('/home/claude/fig3_classifier_comparison.png', dpi=150)
plt.close()
print("Gemt: fig3_classifier_comparison.png")

print("\n✅ Alle figurer og resultater er gemt!")
print(f"\nSammenfatning:")
print(f"  Datasæt: {df.shape[0]:,} rækker, {df.shape[1]} kolonner")
print(f"  Manglende data: ~10% i alle kolonner")
print(f"  Bedste metode: {'KNN' if score_knn > score_mean else 'Mean/Mode'} imputation")
