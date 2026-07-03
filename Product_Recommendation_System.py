# %% [markdown]
# # Personalized Product Recommendation System
# ### Data Analytics Internship Project
#
# **Objective:** Build a recommendation engine that suggests products to customers based on their **past purchase behavior**, using real-world e-commerce transaction data.
#
# **Dataset:** UCI Online Retail Dataset — transactions from a UK-based online gift retailer (Dec 2010 – Dec 2011), containing invoices, products, quantities, prices, customers, and countries.
#
# **Approach:**
# 1. Data Cleaning & Preprocessing
# 2. Exploratory Data Analysis (EDA)
# 3. Build a Customer–Product interaction matrix
# 4. Personalized Recommendations using:
#    - Item-Based Collaborative Filtering (cosine similarity)
#    - Matrix Factorization (Truncated SVD)
# 5. Evaluate models with Precision@K and Recall@K
# 6. Generate live recommendations for sample customers
# 7. Business insights & conclusion
#

# %% [markdown]
# ## 1. Import Libraries

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD

sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (10, 5)
pd.set_option('display.max_columns', None)


# %% [markdown]
# ## 2. Load the Dataset
#
# The dataset contains 8 columns: `InvoiceNo`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `UnitPrice`, `CustomerID`, `Country`.
#

# %%
df = pd.read_csv('online_retail.csv', parse_dates=['InvoiceDate'])
print("Shape:", df.shape)
df.head()


# %%
df.info()


# %%
df.describe()


# %% [markdown]
# ## 3. Data Cleaning & Preprocessing
#
# For a **personalized recommendation system**, we need clean, reliable customer-product interactions. We remove:
# - Rows with missing/placeholder `CustomerID` (`0`) — we can't personalize for unknown customers
# - Cancelled or invalid transactions (`Quantity <= 0` or `UnitPrice <= 0`)
# - Non-product stock codes (postage, bank charges, discounts, manual adjustments, etc.)
#
# We also add a `TotalPrice` column (Quantity × UnitPrice) for revenue analysis.
#

# %%
non_product_codes = ['POST', 'D', 'DOT', 'M', 'BANK CHARGES', 'PADS', 'CRUK', 'C2', 'AMAZONFEE']

df_clean = df[
    (df['CustomerID'] != 0) &
    (df['Quantity'] > 0) &
    (df['UnitPrice'] > 0) &
    (~df['StockCode'].isin(non_product_codes))
].copy()

df_clean['CustomerID'] = df_clean['CustomerID'].astype(int)
df_clean['Description'] = df_clean['Description'].str.strip()
df_clean['TotalPrice'] = df_clean['Quantity'] * df_clean['UnitPrice']

print(f"Rows before cleaning: {len(df):,}")
print(f"Rows after cleaning:  {len(df_clean):,}")
print(f"Unique customers:     {df_clean['CustomerID'].nunique():,}")
print(f"Unique products:      {df_clean['StockCode'].nunique():,}")
print(f"Date range: {df_clean['InvoiceDate'].min()} to {df_clean['InvoiceDate'].max()}")


# %%
# Map each StockCode to its most common product description (for readable output later)
code_to_desc = df_clean.groupby('StockCode')['Description'].agg(lambda x: x.mode()[0])
code_to_desc.head()


# %% [markdown]
# ## 4. Exploratory Data Analysis (EDA)

# %% [markdown]
# ### 4.1 Top 15 Best-Selling Products (by quantity sold)

# %%
top_products = df_clean.groupby('Description')['Quantity'].sum().sort_values(ascending=False).head(15)

plt.figure(figsize=(10,6))
sns.barplot(x=top_products.values, y=top_products.index, palette='viridis')
plt.title('Top 15 Best-Selling Products by Quantity Sold')
plt.xlabel('Total Quantity Sold')
plt.ylabel('')
plt.tight_layout()
plt.show()


# %% [markdown]
# ### 4.2 Monthly Revenue Trend

# %%
monthly_revenue = df_clean.set_index('InvoiceDate').resample('ME')['TotalPrice'].sum()

plt.figure(figsize=(11,5))
monthly_revenue.plot(marker='o', color='darkorange')
plt.title('Monthly Revenue Trend')
plt.xlabel('Month')
plt.ylabel('Revenue (£)')
plt.tight_layout()
plt.show()


# %% [markdown]
# ### 4.3 Sales by Country (Top 10)

# %%
top_countries = df_clean.groupby('Country')['TotalPrice'].sum().sort_values(ascending=False).head(10)

plt.figure(figsize=(10,6))
sns.barplot(x=top_countries.values, y=top_countries.index, palette='mako')
plt.title('Top 10 Countries by Revenue')
plt.xlabel('Revenue (£)')
plt.ylabel('')
plt.tight_layout()
plt.show()


# %% [markdown]
# ### 4.4 Customer Purchase Frequency
#
# Understanding how many distinct products each customer buys helps us judge whether personalized recommendations are feasible (customers need enough purchase history to personalize against).
#

# %%
purchases_per_customer = df_clean.groupby('CustomerID')['StockCode'].nunique()

plt.figure(figsize=(10,5))
sns.histplot(purchases_per_customer, bins=50, color='teal')
plt.title('Distribution: Number of Distinct Products Purchased per Customer')
plt.xlabel('Distinct Products Purchased')
plt.ylabel('Number of Customers')
plt.xlim(0, 150)
plt.tight_layout()
plt.show()

print(purchases_per_customer.describe())


# %% [markdown]
# ### 4.5 RFM Snapshot (Recency, Frequency, Monetary) — Customer Value Segments

# %%
snapshot_date = df_clean['InvoiceDate'].max() + pd.Timedelta(days=1)

rfm = df_clean.groupby('CustomerID').agg(
    Recency=('InvoiceDate', lambda x: (snapshot_date - x.max()).days),
    Frequency=('InvoiceNo', 'nunique'),
    Monetary=('TotalPrice', 'sum')
)
rfm.head()


# %%
fig, axes = plt.subplots(1, 3, figsize=(16,4))
sns.histplot(rfm['Recency'], bins=40, ax=axes[0], color='salmon').set_title('Recency (days)')
sns.histplot(rfm['Frequency'], bins=40, ax=axes[1], color='skyblue').set_title('Frequency (orders)')
sns.histplot(rfm['Monetary'].clip(upper=5000), bins=40, ax=axes[2], color='mediumseagreen').set_title('Monetary (£, clipped)')
plt.tight_layout()
plt.show()


# %% [markdown]
# ## 5. Building the Customer–Product Interaction Matrix
#
# This is the foundation of personalization: a matrix where **rows = customers**, **columns = products**, and **values = total quantity purchased**. This captures each customer's unique purchase behavior.
#

# %%
user_item = df_clean.groupby(['CustomerID', 'StockCode'])['Quantity'].sum().unstack(fill_value=0)
print("User-Item matrix shape:", user_item.shape)
user_item.iloc[:5, :5]


# %% [markdown]
# ## 6. Train/Test Split (for evaluation)
#
# To evaluate the recommender fairly, for every customer with 5+ distinct products we **hide 20% of their purchased products** (the "test set") and train the model only on the remaining 80%. A good model should recommend the hidden items back to the customer.
#

# %%
rng = np.random.default_rng(42)
train_mask = pd.DataFrame(False, index=user_item.index, columns=user_item.columns)
test_items = {}

for cust in user_item.index:
    bought = user_item.columns[user_item.loc[cust] > 0].tolist()
    if len(bought) < 5:
        train_mask.loc[cust, bought] = True
        continue
    n_test = max(1, int(len(bought) * 0.2))
    test_set = rng.choice(bought, size=n_test, replace=False)
    train_only = [b for b in bought if b not in test_set]
    train_mask.loc[cust, train_only] = True
    test_items[cust] = list(test_set)

user_item_train = user_item.where(train_mask, 0)
print(f"Customers held out for evaluation: {len(test_items):,} / {len(user_item):,}")


# %% [markdown]
# ## 7. Model 1 — Item-Based Collaborative Filtering
#
# **Idea:** "Customers who bought X also tended to buy Y." We compute cosine similarity between products based on the customers who purchased them, then recommend products similar to what a given customer already bought (excluding items they already own).
#

# %%
item_similarity = cosine_similarity(user_item_train.T.values)
item_sim_df = pd.DataFrame(item_similarity, index=user_item_train.columns, columns=user_item_train.columns)

def recommend_item_cf(customer_id, n=10):
    user_vec = user_item_train.loc[customer_id]
    bought = user_vec[user_vec > 0].index
    if len(bought) == 0:
        return []
    scores = item_sim_df[bought].sum(axis=1)
    scores = scores.drop(index=bought, errors='ignore')
    return scores.sort_values(ascending=False).head(n).index.tolist()

print("Example — Item-CF recommendations for customer", user_item_train.index[0])
recs = recommend_item_cf(user_item_train.index[0], 5)
for r in recs:
    print(" -", code_to_desc.get(r, r))


# %% [markdown]
# ## 8. Model 2 — Matrix Factorization (Truncated SVD)
#
# **Idea:** Decompose the customer-product matrix into latent "taste" factors (e.g. hidden themes like *home decor*, *kids' gifts*, *kitchenware*). This captures deeper patterns than simple similarity and often generalizes better to sparse data.
#

# %%
svd = TruncatedSVD(n_components=20, random_state=42)
user_factors = svd.fit_transform(user_item_train.values)
item_factors = svd.components_.T

predicted_matrix = user_factors @ item_factors.T
pred_df = pd.DataFrame(predicted_matrix, index=user_item_train.index, columns=user_item_train.columns)

def recommend_svd(customer_id, n=10):
    user_vec = user_item_train.loc[customer_id]
    bought = user_vec[user_vec > 0].index
    scores = pred_df.loc[customer_id].drop(index=bought, errors='ignore')
    return scores.sort_values(ascending=False).head(n).index.tolist()

print("Example — SVD recommendations for customer", user_item_train.index[0])
recs = recommend_svd(user_item_train.index[0], 5)
for r in recs:
    print(" -", code_to_desc.get(r, r))


# %% [markdown]
# ## 9. Model Evaluation — Precision@10 and Recall@10
#
# - **Precision@10:** Of the 10 items we recommended, what fraction were actually purchased later (in the hidden test set)?
# - **Recall@10:** Of all the items the customer actually held out, what fraction did we successfully recommend?
#
# These are standard metrics for top-N recommendation systems.
#

# %%
def evaluate(recommend_func, k=10):
    precisions, recalls = [], []
    for cust, held_out in test_items.items():
        recs = recommend_func(cust, k)
        hits = len(set(recs) & set(held_out))
        precisions.append(hits / k)
        recalls.append(hits / len(held_out))
    return np.mean(precisions), np.mean(recalls)

p_item, r_item = evaluate(recommend_item_cf)
p_svd, r_svd = evaluate(recommend_svd)

results = pd.DataFrame({
    'Model': ['Item-Based CF', 'SVD (Matrix Factorization)'],
    'Precision@10': [p_item, p_svd],
    'Recall@10': [r_item, r_svd]
})
results


# %%
results.set_index('Model').plot(kind='bar', figsize=(8,5), color=['#4C72B0','#DD8452'])
plt.title('Recommendation Model Comparison')
plt.ylabel('Score')
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()


# %% [markdown]
# **Note on scores:** Precision/Recall values in top-N recommendation on implicit, sparse retail data (thousands of products, most customers buying only a handful) are typically low in absolute terms (a few percent) — this is normal and expected, even for production systems like Amazon's. What matters is that both models perform meaningfully **better than random guessing** (which would score near 10/3659 ≈ 0.27% for Precision@10), demonstrating that the models are capturing genuine behavioral signal.
#

# %% [markdown]
# ## 10. Generating Recommendations for Sample Customers
#
# Let's see what the system recommends for a few real customers, alongside what they've actually purchased before — a sanity check for whether the recommendations "make sense."
#

# %%
def show_customer_profile(customer_id, n=5):
    purchased = user_item.loc[customer_id]
    purchased = purchased[purchased > 0].index
    purchased_desc = [code_to_desc.get(p, p) for p in purchased][:10]

    recs_item = [code_to_desc.get(r, r) for r in recommend_item_cf(customer_id, n)]
    recs_svd = [code_to_desc.get(r, r) for r in recommend_svd(customer_id, n)]

    print(f"=== Customer {customer_id} ===")
    print(f"\nPreviously purchased (sample of {len(purchased_desc)}):")
    for p in purchased_desc:
        print("  -", p)
    print(f"\nItem-CF recommendations:")
    for r in recs_item:
        print("  ->", r)
    print(f"\nSVD recommendations:")
    for r in recs_svd:
        print("  ->", r)
    print()

sample_customers = list(test_items.keys())[:3]
for cust in sample_customers:
    show_customer_profile(cust)


# %% [markdown]
# ## 11. Business Insights
#
# - **Product concentration:** A relatively small number of SKUs (e.g. light holders, lanterns, retro-print homeware) drive a disproportionate share of sales — useful for inventory prioritization.
# - **Seasonality:** Revenue rises sharply toward Q4 (Sep–Nov), consistent with holiday gift shopping — recommendation campaigns and stock planning should anticipate this.
# - **Customer concentration:** Purchase frequency is highly skewed — a small group of loyal/wholesale customers accounts for a large share of transactions, making personalized recommendations especially valuable for retention.
# - **Personalized recommendations add value beyond bestseller lists:** both Item-CF and SVD models recommend different products for different customers based on their specific purchase history, rather than pushing the same generic bestsellers to everyone.
#
# ## 12. Conclusion & Future Improvements
#
# We built and evaluated two personalized recommendation approaches on real e-commerce transaction data:
# 1. **Item-Based Collaborative Filtering** — simple, interpretable, works well for customers with a purchase history.
# 2. **Matrix Factorization (SVD)** — captures latent themes across products, can generalize better on sparse data.
#
# **Possible extensions:**
# - Hybrid model combining collaborative filtering with product content (category, price tier)
# - Handle the "cold-start" problem for brand-new customers (e.g. recommend by country/segment bestsellers)
# - Time-decay weighting so recent purchases matter more than older ones
# - A/B testing framework to measure real-world uplift from recommendations
# - Deploy as a simple API/dashboard for the marketing team
#
