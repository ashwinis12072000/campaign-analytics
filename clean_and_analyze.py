import pandas as pd
import numpy as np

# ── Load Data ─────────────────────────────────────────────────
df = pd.read_csv('marketing_campaign.csv', sep=';')
print(f"Raw data: {df.shape}")

# ── Basic Cleaning ─────────────────────────────────────────────
# Drop nulls (only 24 missing Income rows)
df = df.dropna(subset=['Income'])

# Convert date
df['Dt_Customer'] = pd.to_datetime(df['Dt_Customer'], format='mixed', dayfirst=True)
# Customer Age
df['Age'] = 2024 - df['Year_Birth']
df = df[df['Age'] < 90]  # remove outliers

# ── Revenue & Spend ────────────────────────────────────────────
spend_cols = ['MntWines','MntFruits','MntMeatProducts',
              'MntFishProducts','MntSweetProducts','MntGoldProds']
df['TotalSpend'] = df[spend_cols].sum(axis=1)

# ── Channel Performance ────────────────────────────────────────
df['TotalPurchases'] = (df['NumWebPurchases'] +
                        df['NumCatalogPurchases'] +
                        df['NumStorePurchases'] +
                        df['NumDealsPurchases'])

df['WebShare']     = df['NumWebPurchases']     / df['TotalPurchases'].replace(0, np.nan)
df['CatalogShare'] = df['NumCatalogPurchases'] / df['TotalPurchases'].replace(0, np.nan)
df['StoreShare']   = df['NumStorePurchases']   / df['TotalPurchases'].replace(0, np.nan)

# ── Campaign KPIs ──────────────────────────────────────────────
campaign_cols = ['AcceptedCmp1','AcceptedCmp2','AcceptedCmp3',
                 'AcceptedCmp4','AcceptedCmp5','Response']
df['TotalCampaignsAccepted'] = df[campaign_cols].sum(axis=1)
df['AnyConversion'] = (df['TotalCampaignsAccepted'] > 0).astype(int)

# Conversion Rate
total_customers = len(df)
converted = df['AnyConversion'].sum()
conversion_rate = round(converted / total_customers * 100, 2)

# CPA — cost to contact / conversions
total_cost = df['Z_CostContact'].sum()
cpa = round(total_cost / converted, 2)

# ROAS — revenue generated / cost
total_revenue = df[df['AnyConversion']==1]['Z_Revenue'].sum()
roas = round(total_revenue / total_cost, 2)

# CLV — average spend of converted customers
clv = round(df[df['AnyConversion']==1]['TotalSpend'].mean(), 2)

# ── Customer Segments ──────────────────────────────────────────
df['AgeGroup'] = pd.cut(df['Age'],
    bins=[0, 35, 50, 65, 100],
    labels=['18-35', '36-50', '51-65', '65+'])

df['SpendSegment'] = pd.qcut(df['TotalSpend'],
    q=4,
    labels=['Low','Medium','High','Premium'])

# ── Funnel ─────────────────────────────────────────────────────
funnel = {
    'Contacted':       total_customers,
    'Web Visitors':    df[df['NumWebVisitsMonth'] > 0].shape[0],
    'Made Purchase':   df[df['TotalPurchases'] > 0].shape[0],
    'Converted':       converted
}

# ── Print Summary ──────────────────────────────────────────────
print("\n========== CAMPAIGN KPI SUMMARY ==========")
print(f"Total Customers       : {total_customers:,}")
print(f"Total Conversions     : {converted:,}")
print(f"Conversion Rate       : {conversion_rate}%")
print(f"Total Revenue         : ${df['TotalSpend'].sum():,.0f}")
print(f"Cost Per Acquisition  : ${cpa}")
print(f"ROAS                  : {roas}x")
print(f"Avg CLV (converted)   : ${clv}")

print("\n========== CHANNEL PERFORMANCE ===========")
print(f"Web Purchases         : {df['NumWebPurchases'].sum():,}")
print(f"Catalog Purchases     : {df['NumCatalogPurchases'].sum():,}")
print(f"Store Purchases       : {df['NumStorePurchases'].sum():,}")
print(f"Deal Purchases        : {df['NumDealsPurchases'].sum():,}")

print("\n========== CAMPAIGN RESPONSE RATES ========")
for col in campaign_cols:
    rate = round(df[col].mean() * 100, 2)
    print(f"{col:<20}: {rate}%")

print("\n========== FUNNEL ==========================")
for stage, count in funnel.items():
    pct = round(count / total_customers * 100, 1)
    print(f"{stage:<20}: {count:,} ({pct}%)")

print("\n========== TOP SPEND BY EDUCATION =========")
print(df.groupby('Education')['TotalSpend'].mean().round(0).sort_values(ascending=False))

print("\n========== CONVERSION BY MARITAL STATUS ===")
print(df.groupby('Marital_Status')['AnyConversion'].mean().mul(100).round(2).sort_values(ascending=False))

# ── Save cleaned file ──────────────────────────────────────────
df.to_csv('campaign_cleaned.csv', index=False)
print(f"\n✅ Cleaned data saved: {len(df)} rows")