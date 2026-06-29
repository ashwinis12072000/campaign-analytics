import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
from sklearn.preprocessing import LabelEncoder
import time

# ── Load Cleaned Data ──────────────────────────────────────────
df = pd.read_csv('campaign_cleaned.csv')

# ── Prepare Features ───────────────────────────────────────────
le = LabelEncoder()
df['Education_enc']      = le.fit_transform(df['Education'])
df['Marital_enc']        = le.fit_transform(df['Marital_Status'])

features = [
    'Income', 'Age', 'TotalSpend', 'TotalPurchases',
    'NumWebVisitsMonth', 'Recency', 'Kidhome', 'Teenhome',
    'Education_enc', 'Marital_enc',
    'NumWebPurchases', 'NumCatalogPurchases',
    'NumStorePurchases', 'NumDealsPurchases'
]

X = df[features]
y = df['AnyConversion']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Training rows: {X_train.shape[0]}")
print(f"Testing rows:  {X_test.shape[0]}")
print("=" * 55)

# ── Random Forest ──────────────────────────────────────────────
print("\n🌲 Training Random Forest...")
start = time.time()
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_time = round(time.time() - start, 2)
rf_pred = rf.predict(X_test)
rf_acc  = round(accuracy_score(y_test, rf_pred) * 100, 2)
rf_auc  = round(roc_auc_score(y_test, rf_pred), 4)
print(f"  Accuracy: {rf_acc}%  |  AUC-ROC: {rf_auc}  |  Time: {rf_time}s")

# ── XGBoost ────────────────────────────────────────────────────
print("\n⚡ Training XGBoost...")
start = time.time()
xgb = XGBClassifier(n_estimators=100, learning_rate=0.1,
                    max_depth=5, random_state=42,
                    eval_metric='logloss', verbosity=0)
xgb.fit(X_train, y_train)
xgb_time = round(time.time() - start, 2)
xgb_pred = xgb.predict(X_test)
xgb_acc  = round(accuracy_score(y_test, xgb_pred) * 100, 2)
xgb_auc  = round(roc_auc_score(y_test, xgb_pred), 4)
print(f"  Accuracy: {xgb_acc}%  |  AUC-ROC: {xgb_auc}  |  Time: {xgb_time}s")

# ── Comparison ─────────────────────────────────────────────────
print("\n" + "=" * 55)
print(f"{'Metric':<20} {'Random Forest':>15} {'XGBoost':>15}")
print("-" * 55)
print(f"{'Accuracy':<20} {rf_acc:>14}% {xgb_acc:>14}%")
print(f"{'AUC-ROC':<20} {rf_auc:>15} {xgb_auc:>15}")
print(f"{'Training Time':<20} {rf_time:>14}s {xgb_time:>14}s")
print("=" * 55)

# ── Feature Importance ─────────────────────────────────────────
fi = pd.DataFrame({
    'Feature':    features,
    'Importance': xgb.feature_importances_
}).sort_values('Importance', ascending=False)
print("\n📊 Top Feature Importances (XGBoost):")
print(fi.to_string(index=False))

# ── Export for Power BI ────────────────────────────────────────

# 1. KPI Summary
kpi = pd.DataFrame([{
    'Total_Customers':   len(df),
    'Total_Conversions': int(df['AnyConversion'].sum()),
    'Conversion_Rate': round(df['AnyConversion'].mean(), 4),
    'Total_Revenue':     round(df['TotalSpend'].sum(), 0),
    'CPA':               round(df['Z_CostContact'].sum() / df['AnyConversion'].sum(), 2),
    'ROAS':              round(df[df['AnyConversion']==1]['Z_Revenue'].sum() /
                               df['Z_CostContact'].sum(), 2),
    'Avg_CLV':           round(df[df['AnyConversion']==1]['TotalSpend'].mean(), 2),
    'Model_Accuracy':    xgb_acc / 100,
    'Model_AUC':         xgb_auc
}])
kpi.to_csv('export_kpi.csv', index=False)

# 2. Channel Performance
channel = pd.DataFrame({
    'Channel':   ['Web', 'Catalog', 'Store', 'Deals'],
    'Purchases': [
        df['NumWebPurchases'].sum(),
        df['NumCatalogPurchases'].sum(),
        df['NumStorePurchases'].sum(),
        df['NumDealsPurchases'].sum()
    ],
    'Avg_Per_Customer': [
        round(df['NumWebPurchases'].mean(), 2),
        round(df['NumCatalogPurchases'].mean(), 2),
        round(df['NumStorePurchases'].mean(), 2),
        round(df['NumDealsPurchases'].mean(), 2)
    ]
})
channel.to_csv('export_channel.csv', index=False)

# 3. Campaign Performance
campaigns = pd.DataFrame({
    'Campaign':         ['Cmp1','Cmp2','Cmp3','Cmp4','Cmp5','Final'],
    'Response_Rate':    [round(df[c].mean()*100,2) for c in
                        ['AcceptedCmp1','AcceptedCmp2','AcceptedCmp3',
                         'AcceptedCmp4','AcceptedCmp5','Response']],
    'Total_Accepted':   [int(df[c].sum()) for c in
                        ['AcceptedCmp1','AcceptedCmp2','AcceptedCmp3',
                         'AcceptedCmp4','AcceptedCmp5','Response']]
})
campaigns.to_csv('export_campaigns.csv', index=False)

# 4. Customer Segments
segment = df.groupby('SpendSegment').agg(
    Customers      = ('ID','count'),
    Avg_Spend      = ('TotalSpend','mean'),
    Conversion_Rate= ('AnyConversion','mean'),
    Avg_Income     = ('Income','mean')
).round(2).reset_index()
segment.to_csv('export_segments.csv', index=False)

# 5. Education Analysis
edu = df.groupby('Education').agg(
    Customers       = ('ID','count'),
    Avg_Spend       = ('TotalSpend','mean'),
    Conversion_Rate = ('AnyConversion','mean')
).round(2).reset_index()
edu.to_csv('export_education.csv', index=False)

# 6. Feature Importance
fi.to_csv('export_feature_importance.csv', index=False)

# 7. Full cleaned data for Power BI
df.to_csv('export_main.csv', index=False)

print("\n✅ All exports saved!")
print("   export_kpi.csv")
print("   export_channel.csv")
print("   export_campaigns.csv")
print("   export_segments.csv")
print("   export_education.csv")
print("   export_feature_importance.csv")
print("   export_main.csv")