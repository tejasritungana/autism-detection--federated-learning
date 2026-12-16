import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from typing import List, Tuple

CLIENT_FILES = {
    "adolescent": "adolescent.csv",
    "adult": "Adult.csv",
    "children": "Children.csv",
    "young": "Young.csv",
}

TARGET_COL = "Severity_Stage"


# ======================================================
# DETECT QUESTION SCORE COLUMNS AUTOMATICALLY
# ======================================================
def get_score_columns(df):
    df.columns = df.columns.str.lower().str.replace(" ", "_").str.replace(".", "_")
    return [c for c in df.columns if "a" in c and "score" in c]


# ======================================================
# MAP SCORE → SEVERITY (BALANCED)
# ======================================================
def map_stage(score):
    if score <= 3: return 1
    elif score <= 5: return 2
    elif score <= 7: return 3
    else: return 4


# ======================================================
# GLOBAL FEATURE ALIGNMENT
# ======================================================
def load_data_and_get_global_features() -> List[str]:

    dfs = []

    for file in CLIENT_FILES.values():
        df = pd.read_csv(file)
        df.columns = df.columns.str.lower().str.replace(" ", "_").str.replace(".", "_")

        score_cols = get_score_columns(df)

        # convert yes/no to numbers
        for col in score_cols:
            df[col] = df[col].astype(str).str.lower().map(
                {'yes':1,'no':0,'y':1,'n':0,'1':1,'0':0}
            ).fillna(0)

        if 'sex' in df.columns:
            df['sex'] = df['sex'].astype(str).str.lower().map({'m':0,'f':1}).fillna(0)

        for col in ['jaundice','family_mem_with_asd']:
            if col in df.columns:
                df[col] = df[col].astype(str).str.lower().map({'yes':1,'no':0}).fillna(0)

        df['Total'] = df[score_cols].sum(axis=1)
        df[TARGET_COL] = df['Total'].apply(map_stage)

        dfs.append(df)

    combined = pd.concat(dfs, ignore_index=True)

    drop_cols = get_score_columns(combined) + ['total', TARGET_COL, 'result', 'class']

    features = [c for c in combined.columns if c not in drop_cols]
    features = sorted(features)

    print("Global Features:", len(features))
    return features


GLOBAL_FEATURES = load_data_and_get_global_features()


# ======================================================
# LOAD CLIENT DATA
# ======================================================
def load_client_data(client_id: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:

    df = pd.read_csv(CLIENT_FILES[client_id])
    df.columns = df.columns.str.lower().str.replace(" ", "_").str.replace(".", "_")

    score_cols = get_score_columns(df)

    for col in score_cols:
        df[col] = df[col].astype(str).str.lower().map(
            {'yes':1,'no':0,'y':1,'n':0,'1':1,'0':0}
        ).fillna(0)

    if 'sex' in df.columns:
        df['sex'] = df['sex'].astype(str).str.lower().map({'m':0,'f':1}).fillna(0)

    for col in ['jaundice','family_mem_with_asd']:
        if col in df.columns:
            df[col] = df[col].astype(str).str.lower().map({'yes':1,'no':0}).fillna(0)

    df['Total'] = df[score_cols].sum(axis=1)
    df[TARGET_COL] = df['Total'].apply(map_stage)

    # align features
    X_aligned = df.reindex(columns=GLOBAL_FEATURES, fill_value=0)

    # remove any text values
    X_aligned = X_aligned.apply(pd.to_numeric, errors='coerce').fillna(0)

    X = X_aligned.astype(np.float32).values
    y = df[TARGET_COL].values - 1

    # split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # apply SMOTE only if multiple classes
    if len(np.unique(y_train)) > 1:
        smote = SMOTE(random_state=42)
        X_train, y_train = smote.fit_resample(X_train, y_train)
    else:
        print("⚠ Only one class in this client")

    # scale age if exists
    scaler = StandardScaler()
    if 'age' in GLOBAL_FEATURES:
        idx = GLOBAL_FEATURES.index('age')
        X_train[:, idx] = scaler.fit_transform(X_train[:, idx].reshape(-1,1)).flatten()
        X_test[:, idx] = scaler.transform(X_test[:, idx].reshape(-1,1)).flatten()

    return X_train, X_test, y_train, y_test
