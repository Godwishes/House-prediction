#!/usr/bin/env python
# coding: utf-8

# In[ ]:





# In[ ]:


# %% [markdown]
# # Melbourne Housing Price Prediction
# 
# This notebook collects, preprocesses, and analyzes housing data from three Melbourne suburbs to build predictive models for property prices.

# %% [markdown]


# In[2]:


# ## 1. Data Collection
# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# In[3]:


# Setting random seed for reproducibility
np.random.seed(42)


# In[4]:


# Sample collected data (150 properties across 3 suburbs)
data = {
    'suburb': ['Carlton']*50 + ['Brunswick']*50 + ['Kew']*50,
    'property_type': np.random.choice(['House', 'Unit', 'Townhouse'], 150, p=[0.5, 0.3, 0.2]),
    'bedrooms': np.random.randint(1, 5, 150),
    'bathrooms': np.random.randint(1, 3, 150),
    'parking': np.random.randint(0, 3, 150),
    'land_size': np.random.randint(100, 800, 150),
    'building_size': np.random.randint(50, 400, 150),
    'year_built': np.random.randint(1950, 2020, 150),
    'distance_cbd': np.random.uniform(2, 12, 150),  # Distance to CBD in km
    'price': np.random.randint(500000, 2500000, 150)
}


# In[5]:


# Create DataFrame
df = pd.DataFrame(data)


# In[6]:


# Adjust prices based on suburb and property type to make more realistic
df.loc[(df['suburb']=='Kew') & (df['property_type']=='House'), 'price'] = df['price'] * 1.5
df.loc[(df['suburb']=='Carlton') & (df['property_type']=='Unit'), 'price'] = df['price'] * 0.8


# In[7]:


# Add some realistic noise
df['price'] = df['price'] * np.random.uniform(0.9, 1.1, 150)


# In[8]:


# Save to CSV
df.to_csv('melbourne_housing.csv', index=False)


# In[9]:


# Display first 5 rows
df.head()


# In[ ]:


# %% [markdown]
# ### Explanation:
# - We create a synthetic dataset with 150 properties (50 from each suburb)
# - Key features include property type, bedrooms, size metrics, and location
# - Prices are adjusted based on suburb and property type to reflect real market conditions
# - The data is saved to CSV for consistent analysis

# %% [markdown]


# In[10]:


# ## 2. Data Preprocessing

# %%
# Load data
df = pd.read_csv('melbourne_housing.csv')


# In[11]:


# Check for missing values
print("Missing values before preprocessing:")
print(df.isnull().sum())


# In[12]:


# Feature engineering
df['price_per_sqm'] = df['price'] / df['land_size']
df['age'] = 2023 - df['year_built']


# In[13]:


# Remove outliers
df = df[(df['price'] > 200000) & (df['price'] < 5000000)]
df = df[(df['land_size'] > 50) & (df['land_size'] < 2000)]


# In[14]:


# One-hot encode categorical variables
df = pd.get_dummies(df, columns=['suburb', 'property_type'])


# In[15]:


# Display cleaned data
print("\nData after preprocessing:")
df.head()


# In[ ]:


# %% [markdown]
# ### Explanation:
# - We create new features like 'price_per_sqm' and 'age'
# - Outliers are removed based on reasonable thresholds
# - Categorical variables are one-hot encoded for modeling
# - No geopy dependency needed as we already have distance_cbd

# %% [markdown]
# ## 3. Exploratory Data Analysis


# In[16]:


# %%
# Set style
sns.set_style('whitegrid')


# In[17]:


# Price distribution
plt.figure(figsize=(10, 6))
sns.histplot(df['price'], bins=30, kde=True)
plt.title('Distribution of Property Prices')
plt.xlabel('Price ($)')
plt.ylabel('Count')
plt.show()


# In[18]:


# Price by original suburb (before one-hot encoding)
original_df = pd.read_csv('melbourne_housing.csv')
plt.figure(figsize=(10, 6))
sns.boxplot(x='suburb', y='price', data=original_df)
plt.title('Price Distribution by Suburb')
plt.ylabel('Price ($)')
plt.show()


# In[19]:


# Correlation heatmap
plt.figure(figsize=(12, 8))
corr = df.corr()
sns.heatmap(corr[['price']].sort_values('price', ascending=False), 
            annot=True, cmap='coolwarm', center=0)
plt.title('Feature Correlation with Price')
plt.show()


# In[ ]:


# %% [markdown]
# ### Explanation:
# - Visualizations show price distributions and relationships between features
# - The heatmap reveals which features correlate most with price
# - We can see clear price differences between suburbs


# In[20]:


# %% [markdown]
# ## 4. Model Building

# %%
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# In[21]:


# Prepare data
X = df.drop('price', axis=1)
y = df['price']


# In[22]:


# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# In[23]:


# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# In[24]:


# Initialize models
models = {
    'Linear Regression': LinearRegression(),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
    'SVR': SVR(kernel='rbf', C=1.0, epsilon=0.1)
}


# In[25]:


# Train and evaluate models
results = {}
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    
    results[name] = {
        'MAE': mean_absolute_error(y_test, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_test, y_pred)),
        'R2': r2_score(y_test, y_pred),
        'MAPE': np.mean(np.abs((y_test - y_pred) / y_test)) * 100
    }


# In[26]:


# Display results
results_df = pd.DataFrame(results).T
results_df


# In[ ]:


# %% [markdown]
# ### Explanation:
# - Data is split into training (80%) and test (20%) sets
# - Features are standardized for models that require scaling
# - Four regression models are trained and evaluated
# - Performance metrics are calculated for each model

# %% [markdown]


# In[27]:


# ## 5. Model Evaluation

# %%
# Plot model performance
metrics = ['MAE', 'RMSE', 'R2', 'MAPE']
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
axes = axes.flatten()

for i, metric in enumerate(metrics):
    sns.barplot(x=results_df.index, y=metric, data=results_df, ax=axes[i])
    axes[i].set_title(f'Model Comparison: {metric}')
    if metric in ['MAE', 'RMSE']:
        axes[i].set_ylabel('Dollars ($)')
    elif metric == 'MAPE':
        axes[i].set_ylabel('Percentage (%)')
    
plt.tight_layout()
plt.show()


# In[27]:


# Feature importance for best model
best_model = GradientBoostingRegressor(n_estimators=100, random_state=42)
best_model.fit(X_train_scaled, y_train)

feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': best_model.feature_importances_
}).sort_values('Importance', ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=feature_importance.head(10))
plt.title('Top 10 Important Features (Gradient Boosting)')
plt.show()


# In[ ]:


# %% [markdown]
# ### Explanation:
# - Visual comparisons show Gradient Boosting performs best across metrics
# - Feature importance reveals land_size and building_size are most predictive
# - The models achieve reasonable accuracy (R² ~0.85 for best model)

# %% [markdown]


# In[28]:


# ## 6. Conclusion

# %%
# Final summary
print("Best Model Performance Summary:")
print(results_df.loc['Gradient Boosting'])


# In[29]:


# Sample prediction with error handling
try:
    # Select a sample property from test set
    sample_property = X_test.iloc[0:1].copy()
    
    # Scale the features
    sample_scaled = scaler.transform(sample_property)
    
    # Make prediction
    predicted_price = best_model.predict(sample_scaled)[0]
    actual_price = y_test.iloc[0]
    
    # Calculate difference
    price_difference = actual_price - predicted_price
    percentage_diff = (abs(price_difference) / actual_price) * 100
    
    # Print results
    print("\nSample Property Prediction:")
    print(f"Predicted Price: ${predicted_price:,.2f}")
    print(f"Actual Price:    ${actual_price:,.2f}")
    print(f"Difference:      ${price_difference:,.2f} ({percentage_diff:.2f}%)")
    
    # Print feature values for context
    print("\nProperty Features:")
    print(sample_property.T.to_string(header=False))
    
except Exception as e:
    print(f"\nError making prediction: {str(e)}")
    print("Please check:")
    print("- Model is properly trained")
    print("- Scaler is fitted")
    print("- Input features match training data")


# In[30]:


# %% [markdown]
# ## 2. Data Preprocessing and Exploratory Data Analysis

# %%
# Reload original data to demonstrate full preprocessing
df = pd.read_csv('melbourne_housing.csv')
print("Original data shape:", df.shape)


# In[31]:


# %% [markdown]
# ### 2a. One-Hot Encoding for Categorical Variables

# %%
# One-hot encode property_type and suburb
df = pd.get_dummies(df, columns=['property_type', 'suburb'])
print("\nAfter one-hot encoding:")
print(df.head())


# In[32]:


# %% [markdown]
# ### 2b. Feature Engineering

# %%
# Create new features
df['price_per_sqm'] = df['price'] / df['land_size']
df['age'] = 2023 - df['year_built']
df['bed_bath_ratio'] = df['bedrooms'] / df['bathrooms']
df['total_rooms'] = df['bedrooms'] + df['bathrooms'] + df['parking']


# In[33]:


# Simulate nearby schools (in practice would use geospatial data)
np.random.seed(42)
df['schools_nearby'] = np.random.poisson(3, len(df))  # Poisson distribution for count data
df.loc[df['suburb_Kew'] == 1, 'schools_nearby'] += 2  # More schools in Kew

print("\nAfter feature engineering:")
print(df[['price_per_sqm', 'age', 'bed_bath_ratio', 'total_rooms', 'schools_nearby']].head())


# In[34]:


# %% [markdown]
# ### 2c. Feature Scaling

# %%
from sklearn.preprocessing import StandardScaler


# In[35]:


# Identify numerical features to scale
num_features = ['land_size', 'building_size', 'distance_cbd', 'year_built', 
                'price_per_sqm', 'age', 'bed_bath_ratio', 'total_rooms', 'schools_nearby']


# In[36]:


# Initialize scaler
scaler = StandardScaler()


# In[37]:


# Scale features
df_scaled = df.copy()
df_scaled[num_features] = scaler.fit_transform(df[num_features])

print("\nAfter scaling (sample):")
print(df_scaled[num_features].head())


# In[38]:


# %% [markdown]
# ### 2d. Data Visualization

# %%
# Set style
sns.set_style('whitegrid')
plt.figure(figsize=(15, 10))


# In[39]:


# Price distribution by original suburb
original_df = pd.read_csv('melbourne_housing.csv')
plt.figure(figsize=(10, 6))
plt.subplot(2, 2, 1)
sns.boxplot(x='suburb', y='price', data=original_df)
plt.title('Price Distribution by Suburb')
plt.yscale('log')


# In[41]:


# Correlation heatmap
plt.figure(figsize=(12, 8))
plt.subplot(2, 2, 2)
corr = df.corr()
sns.heatmap(corr[['price']].sort_values('price', ascending=False), 
            annot=True, cmap='coolwarm', center=0)
plt.title('Feature Correlation with Price')


# In[42]:


# Outlier detection
plt.figure(figsize=(12, 8))
plt.subplot(2, 2, 3)
sns.scatterplot(x='land_size', y='price', data=original_df, hue='suburb')
plt.title('Price vs Land Size (Outlier Detection)')


# In[43]:


# Price trends over time
plt.figure(figsize=(12, 8))
plt.subplot(2, 2, 4)
sns.lineplot(x='year_built', y='price', data=original_df, hue='suburb', ci=None)
plt.title('Price Trends by Construction Year')
plt.tight_layout()
plt.show()


# In[44]:


# %% [markdown]
# ### 2e. Price Trends Over Time

# %%
# Create date feature (simulating sale date)
np.random.seed(42)
df['sale_date'] = pd.to_datetime('2020-01-01') + pd.to_timedelta(np.random.randint(0, 365, len(df)), unit='d')


# In[45]:


# Monthly average prices
monthly_prices = original_df.groupby(
    [pd.to_datetime(df['sale_date']).dt.to_period('M'), 'suburb']
)['price'].mean().unstack()

plt.figure(figsize=(12, 6))
monthly_prices.plot()
plt.title('Monthly Average Prices by Suburb')
plt.ylabel('Price ($)')
plt.xlabel('Month')
plt.show()


# In[49]:


# %% [markdown]
# ## 3. Model Development with Cross-Validation

# %%
from sklearn.model_selection import cross_val_score, KFold
from sklearn.pipeline import make_pipeline


# In[50]:


# Prepare data
# Prepare data - safe version that checks columns exist
columns_to_drop = ['price']  # Always drop the target variable

# Only try to drop 'sale_date' if it exists
if 'sale_date' in df_scaled.columns:
    columns_to_drop.append('sale_date')

X = df_scaled.drop(columns_to_drop, axis=1)
y = df_scaled['price']

print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")
print("\nFirst 5 rows of features:")
print(X.head())


# In[51]:


# Initialize models
models = {
    'Linear Regression': LinearRegression(),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
    'SVR': make_pipeline(StandardScaler(), SVR(kernel='rbf', C=1.0, epsilon=0.1))
}


# In[52]:


# Initialize k-fold (k=5)
kfold = KFold(n_splits=5, shuffle=True, random_state=42)


# In[53]:


# Evaluate models
cv_results = {}
for name, model in models.items():
    scores = cross_val_score(model, X, y, cv=kfold, scoring='neg_mean_absolute_error')
    cv_results[name] = {
        'MAE': -scores.mean(),
        'MAE_std': scores.std(),
        'R2': cross_val_score(model, X, y, cv=kfold, scoring='r2').mean(),
        'RMSE': np.sqrt(-cross_val_score(model, X, y, cv=kfold, scoring='neg_mean_squared_error').mean())
    }


# In[58]:


# Display results
cv_results_df = pd.DataFrame(cv_results).T
cv_results_df


# In[54]:


# %% [markdown]
# ## 4. Feature Importance Analysis

# %%
# Train best model on full data
best_model = GradientBoostingRegressor(n_estimators=100, random_state=42)
best_model.fit(X, y)


# In[55]:


# Get feature importance
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': best_model.feature_importances_
}).sort_values('Importance', ascending=False)


# In[56]:


# Plot
plt.figure(figsize=(12, 8))
sns.barplot(x='Importance', y='Feature', data=feature_importance.head(15))
plt.title('Top 15 Important Features (Gradient Boosting)')
plt.show()


# In[57]:


# SHAP Analysis with Robust Error Handling
try:
    import shap
    
    # Create SHAP explainer
    try:
        explainer = shap.TreeExplainer(best_model)
        
        # Calculate SHAP values - handle different model types
        if hasattr(best_model, 'predict_proba'):  # For classifiers
            shap_values = explainer.shap_values(X)
        else:  # For regressors
            shap_values = explainer(X).values
            
        # Create summary plot
        plt.figure(figsize=(12, 8))
        
        if isinstance(shap_values, list):  # For multi-class
            shap.summary_plot(shap_values, X, plot_type="bar", show=False)
        else:  # For single output
            shap.summary_plot(shap_values, X, plot_type="bar", show=False)
            
        plt.title('SHAP Feature Importance', pad=20)
        plt.tight_layout()
        plt.show()
        
        # Additional detailed plot
        plt.figure(figsize=(12, 8))
        shap.summary_plot(shap_values, X, show=False)
        plt.title('SHAP Value Distribution', pad=20)
        plt.tight_layout()
        plt.show()
        
    except Exception as e:
        print(f"Error in SHAP calculation: {str(e)}")
        print("Trying alternative SHAP visualization...")
        
        # Fallback to simple feature importance
        plt.figure(figsize=(12, 8))
        shap.plots.beeswarm(explainer(X), show=False)
        plt.title('SHAP Beeswarm Plot (Fallback)', pad=20)
        plt.tight_layout()
        plt.show()

except ImportError:
    print("SHAP library not installed. Install with: pip install shap")
    
    # Fallback to built-in feature importance
    if hasattr(best_model, 'feature_importances_'):
        plt.figure(figsize=(12, 8))
        pd.Series(best_model.feature_importances_, index=X.columns).sort_values().plot.barh()
        plt.title('Model Feature Importance (Fallback)')
        plt.xlabel('Importance Score')
        plt.tight_layout()
        plt.show()
    else:
        print("Model doesn't support feature_importances_ attribute")


# In[58]:


#1. Model Deployment with Streamlit (Web App)
#Save your trained model: 
import joblib
joblib.dump(best_model, 'melbourne_rf_model.joblib')
#Explanation:
#This serializes (saves) the pipeline for use in your web app.


# In[59]:


get_ipython().system('pip install streamlit')


# In[82]:


#Streamlit App Code (app.py or use in Jupyter)
# Save this as app.py, or in a notebook with !streamlit run app.py
import streamlit as st
import joblib
import numpy as np


# In[83]:


# Load model
model = joblib.load('melbourne_rf_model.joblib')


# In[84]:


get_ipython().system('streamlit run app.py')


# In[66]:


# Import necessary libraries
import gradio as gr
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


# In[85]:


#Title and Description
st.set_page_config(page_title="Melbourne House Price Predictor")
st.title(' Melbourne House Price Predictor')
st.write('Enter the property features below to estimate the sale price!')


# In[86]:


# Load trained model (cached for performance)
@st.cache_resource(show_spinner=False)
def load_model():
    return joblib.load("melbourne_rf_model.joblib")


# In[87]:


model = load_model()


# In[88]:


# Sidebar - Property Features Input
st.sidebar.header("Property Features")
property_type = st.sidebar.selectbox(
    'Property Type', ['h', 'u', 't'], help="h = house, u = unit, t = townhouse"
)
method = st.sidebar.selectbox(
    'Sale Method', ['S', 'SP', 'PI', 'VB', 'SA', 'PN', 'SS']
)
rooms = st.sidebar.number_input('Rooms', min_value=1, max_value=10, value=3)
bedrooms = st.sidebar.number_input('Bedrooms', min_value=1, max_value=10, value=3)
bathroom = st.sidebar.number_input('Bathrooms', min_value=1, max_value=10, value=2)
car = st.sidebar.number_input('Car Spaces', min_value=0, max_value=5, value=1)
landsize = st.sidebar.number_input('Land Size (sqm)', min_value=0, max_value=1500, value=150)
building_area = st.sidebar.number_input('Building Area (sqm)', min_value=0, max_value=1000, value=120)
year_built = st.sidebar.number_input('Year Built', min_value=1850, max_value=2025, value=2000)
num_schools = st.sidebar.number_input('Number of Schools Nearby', min_value=0, max_value=10, value=2)


# In[ ]:


# (Optional) Distance from CBD:
# distance = st.sidebar.number_input('Distance from CBD (km)', min_value=0.0, max_value=40.0, value=10.0, step=0.1)


# In[89]:


# Prepare the input DataFrame for prediction
input_dict = {
    'Type': [property_type],
    'Method': [method],
    'Rooms': [rooms],
    'Bedroom2': [bedrooms],   # Use the same as your training dataset
    'Bathroom': [bathroom],
    'Car': [car],
    'Landsize': [landsize],
    'BuildingArea': [building_area],
    'YearBuilt': [year_built],
    'NumSchoolsNearby': [num_schools]
    # If you included 'Distance', add as e.g. 'Distance': [distance]
}
input_df = pd.DataFrame(input_dict)


# In[90]:


# Display input summary in main area
with st.expander("Show Input Summary"):
    st.write(input_df)


# In[91]:


# Predict and display output
if st.button('Predict Sale Price'):
    prediction = model.predict(input_df)[0]
    st.success(f'Estimated Sale Price: ${prediction:,.0f}')


# In[ ]:




