import pandas as pd

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)
pd.set_option('display.max_colwidth', 60)

train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

print("shaped")
print("train:", train.shape)
print("test :", test.shape)

print("\ndtypes (train)")
print(train.dtypes)

# Пропуски
print("\nmissing (%) train")
miss_train = train.isna().mean().sort_values(ascending=False) * 100
print(miss_train.round(2))

print("\nmissing (%) test")
miss_test = test.isna().mean().sort_values(ascending=False) * 100
print(miss_test.round(2))

# Target
print("\ntarget distribution")
print(train['target'].value_counts(dropna=False))
print(train['target'].value_counts(normalize=True).round(4))

# days
print("\nday: train")
print(train['day'].describe())
print("unique days train:", train['day'].nunique(), "min/max:", train['day'].min(), train['day'].max())

print("\nday: test")
print(test['day'].describe())
print("unique days test:", test['day'].nunique(), "min/max:", test['day'].min(), test['day'].max())

# Размер выдачи
print("\nitems per search_id (train)")
g_train = train.groupby('search_id').size()
print(g_train.describe())
print("median:", g_train.median(), "max:", g_train.max())

print("\nitems per search_id (test)")
g_test = test.groupby('search_id').size()
print(g_test.describe())

# ---------- Уникальность пар ----------
print("\nunique (search_id, item_id)")
print("train dup:", train.duplicated(['search_id','item_id']).sum())
print("test dup :", test.duplicated(['search_id','item_id']).sum())

# Выдачи с действием
pos_searches = train.groupby('search_id')['target'].max() > 0
print("\nsearch_id with target>0")
print("total search_id:", train['search_id'].nunique())
print("with action   :", pos_searches.sum())
print("share         :", round(pos_searches.mean(), 4))

# ptcr
print("\nptcr")
print(train['pctr'].describe())
print(test['pctr'].describe())

# User flags
for col in ['user_known', 'user_history_present']:
    print(f"\n{col}: train vs test")
    print("train mean:", train[col].mean())
    print("test  mean:", test[col].mean())

print("\ntext")
print("train query missing:", train['query'].isna().mean())
print("train title missing:", train['title'].isna().mean())
print("train title contains [скрыто]:", train['title'].str.contains(r'\[скрыто\]', na=False).mean())
print("test  query missing:", test['query'].isna().mean())
print("test  title missing:", test['title'].isna().mean())
print("test  title contains [скрыто]:", test['title'].str.contains(r'\[скрыто\]', na=False).mean())

print("\nhead")
print(train.head(5).to_string())

print("\nsample")
print(train.sample(5, random_state=42).to_string())
