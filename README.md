# 🛍️ Customer Segmentation Using K-Means Clustering

An end-to-end **Machine Learning and Business Analytics project** that segments e-commerce customers based on their purchasing behavior using **K-Means Clustering, RFM Analysis, PCA, and Flask**.

The project transforms raw customer information into actionable business segments that can help organizations improve **customer retention, personalized marketing, loyalty programs, and revenue strategies**.

---

## 📌 Project Overview

Not every customer behaves in the same way.

Some customers purchase frequently and spend more, while others may purchase only once or become inactive over time.

The goal of this project is to automatically group customers with similar behavior using **unsupervised machine learning**.

The final system identifies five customer segments:

- 💎 Champions
- 🥇 Loyal Customers
- ⚠️ At Risk
- 🆕 New Customers
- 😴 Lost Customers

Each segment can be targeted with a different marketing strategy.

---

## 🎯 Project Objective

The main objectives are to:

- Analyze customer purchasing behavior
- Perform RFM-based customer analysis
- Standardize customer features
- Find an appropriate number of customer clusters
- Train a K-Means clustering model
- Evaluate clustering quality using Silhouette Score
- Visualize clusters using PCA
- Convert clusters into meaningful business segments
- Analyze revenue contribution by segment
- Display insights through an interactive Flask dashboard

---

## 📊 Dataset

The notebook generates a **synthetic e-commerce dataset containing 500 customers**.

The data simulates different types of customer purchasing behavior.

### Main Features

| Feature | Description |
|---|---|
| CustomerID | Unique customer identifier |
| Age | Customer age |
| Annual Income | Estimated yearly income |
| Recency Days | Days since the customer's last purchase |
| Frequency | Number of purchases/orders |
| Monetary Value | Customer spending value |

The notebook also contains a `True_Segment` field as part of the synthetic data generation process.

---

## 💡 What is Customer Segmentation?

Customer segmentation means dividing customers into groups based on similar characteristics or behavior.

Instead of treating all customers equally, businesses can develop different strategies for different groups.

For example:

```text
High-value customer
        ↓
Champion Segment
        ↓
VIP Rewards
        ↓
Higher Customer Retention
```

---

## 🔄 Machine Learning Workflow

```text
Customer Dataset
       ↓
Exploratory Data Analysis
       ↓
RFM Feature Engineering
       ↓
Feature Selection
       ↓
StandardScaler
       ↓
Elbow Method
       ↓
Silhouette Analysis
       ↓
K-Means Clustering
       ↓
5 Customer Clusters
       ↓
Business Segment Labeling
       ↓
PCA Visualization
       ↓
Business Insights
       ↓
Flask Dashboard
```

---

# 🔍 Exploratory Data Analysis

EDA is performed before clustering to understand the customer dataset.

The project analyzes:

- Age distribution
- Annual income distribution
- Recency distribution
- Purchase frequency
- Monetary value
- Feature relationships
- Correlation between numerical variables

Generated visualizations include:

```text
dist_plot.png
corr_heatmap.png
```

---

# 📊 RFM Analysis

The project performs **RFM Feature Engineering**.

RFM stands for:

### R — Recency

How recently did the customer make a purchase?

Lower recency generally indicates a more recently active customer.

### F — Frequency

How frequently does the customer purchase?

Higher frequency indicates a more active customer.

### M — Monetary

How much money does the customer spend?

Higher monetary value indicates a higher-value customer.

---

## RFM Scoring

Each RFM component is converted into a score from:

```text
1 → Low
2
3
4
5 → High
```

An overall RFM score is then calculated from:

```text
RFM Score = R Score + F Score + M Score
```

This helps summarize customer purchasing behavior.

---

# ⚙️ Data Preprocessing

Five features are selected for clustering:

```python
features_for_clustering = [
    "Age",
    "Annual_Income",
    "Recency_Days",
    "Frequency",
    "Monetary_Value"
]
```

Because these features have different numerical ranges, **StandardScaler** is applied.

```python
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

Scaling is important because K-Means relies on distance calculations.

Without scaling, features containing larger numerical values could influence the clustering more strongly.

---

# 🤖 K-Means Clustering

The main machine learning algorithm used in this project is:

## K-Means Clustering

K-Means is an **unsupervised learning algorithm**.

Unlike classification, it does not require predefined target labels during training.

It groups similar customers based on their feature values.

### How K-Means Works

```text
Choose Number of Clusters (K)
           ↓
Initialize Cluster Centroids
           ↓
Calculate Customer-to-Centroid Distance
           ↓
Assign Customers to Nearest Cluster
           ↓
Update Centroids
           ↓
Repeat Until Stable
           ↓
Final Customer Clusters
```

---

# 🔎 Finding the Optimal Number of Clusters

The project evaluates cluster counts from:

```text
K = 2 to 10
```

Two important techniques are used.

## 1. Elbow Method

The Elbow Method analyzes **inertia / within-cluster sum of squares (WCSS)**.

It helps identify a useful cluster count where increasing K produces diminishing improvements.

## 2. Silhouette Score

The Silhouette Score measures how well customers fit within their assigned cluster compared with neighboring clusters.

Generally:

```text
Closer to +1 → Better separated clusters
Around 0     → Overlapping clusters
Closer to -1 → Potentially incorrect clustering
```

The project analyzes these metrics and trains the final business segmentation model with:

```text
K = 5
```

---

# 🎯 Final K-Means Model

The final model uses:

```python
KMeans(
    n_clusters=5,
    random_state=42,
    n_init=10,
    max_iter=300
)
```

Each customer receives a cluster number.

Example:

```text
Customer 1001 → Cluster 0
Customer 1002 → Cluster 3
Customer 1003 → Cluster 1
```

These numerical clusters are then converted into meaningful business segment names.

---

# 👥 Customer Segments

| Segment | Meaning | Recommended Business Action |
|---|---|---|
| 💎 Champions | Highest-value customers | VIP rewards, loyalty perks and early access |
| 🥇 Loyal Customers | Regular valuable buyers | Upselling and referral programs |
| ⚠️ At Risk | Previously valuable but becoming inactive | Win-back campaigns and targeted discounts |
| 🆕 New Customers | Recently acquired customers | Onboarding and nurturing |
| 😴 Lost Customers | Long-inactive customers | Re-engagement campaigns |

---

# 🗺️ PCA — Cluster Visualization

Customer data contains multiple dimensions, making direct visualization difficult.

The project uses:

**Principal Component Analysis (PCA)**

to reduce the scaled features to **2 dimensions**.

```text
5 Features
    ↓
   PCA
    ↓
2 Principal Components
    ↓
2D Cluster Visualization
```

The resulting visualization displays:

- Individual customers
- Customer clusters
- Cluster centroids
- Separation between groups

The visualization is saved as:

```text
cluster_plot.png
```

---

# 📦 RFM Segment Analysis

Boxplots are generated for:

- Recency
- Frequency
- Monetary Value

This helps compare purchasing behavior across the customer segments.

Output:

```text
rfm_boxplot.png
```

---

# 💰 Revenue Analysis

The project calculates total monetary value contributed by each customer segment.

A revenue contribution chart is generated:

```text
revenue_pie.png
```

This helps identify which customer segments contribute the most business value.

---

# 💼 Business Insights

The machine learning results are converted into practical business recommendations.

### 💎 Champions

Best/high-value customers.

**Strategy:** VIP benefits, loyalty rewards and exclusive offers.

### 🥇 Loyal Customers

Customers who purchase regularly.

**Strategy:** Upselling, premium recommendations and referral programs.

### ⚠️ At Risk

Customers showing signs of reduced engagement.

**Strategy:** Win-back campaigns and personalized discounts.

### 🆕 New Customers

Recently acquired customers.

**Strategy:** Onboarding campaigns and nurturing.

### 😴 Lost Customers

Customers who have been inactive for a long period.

**Strategy:** Re-engagement campaigns or low-cost reactivation strategies.

---

# 📈 Model Evaluation

Because K-Means is an **unsupervised learning algorithm**, traditional classification accuracy is not the main evaluation metric.

The project uses:

### Silhouette Score

Measures cluster separation and cohesion.

### Inertia

Measures how closely customers are grouped around their cluster centroids.

### Elbow Method

Helps analyze the appropriate number of clusters.

### PCA Visualization

Provides a visual understanding of cluster separation.

---

# 🌐 Flask Web Dashboard

The machine learning analysis is integrated into a **Flask web application**.

The Flask server runs on:

```text
http://localhost:8000
```

The dashboard provides an interactive way to explore customer segmentation results.

---

# 🔌 API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Dashboard homepage |
| GET | `/api/stats` | Model and customer segment statistics |
| GET | `/api/scatter` | PCA scatter plot data |
| POST | `/api/predict` | Predict customer segment |
| GET | `/api/table` | Customer records with pagination |

---

# 📂 Project Structure

```text
customer_segmentation/
│
├── app.py
│
├── notebooks/
│   └── customer_segmentation.ipynb
│
├── static/
│   ├── dist_plot.png
│   ├── corr_heatmap.png
│   ├── elbow_silhouette.png
│   ├── cluster_plot.png
│   ├── rfm_boxplot.png
│   ├── revenue_pie.png
│   ├── segmented_customers.csv
│   └── model_stats.json
│
└── templates/
    └── index.html
```

---

# 📊 Generated Outputs

The notebook generates:

```text
dist_plot.png
corr_heatmap.png
elbow_silhouette.png
cluster_plot.png
rfm_boxplot.png
revenue_pie.png
segmented_customers.csv
```

The final segmented customer dataset contains the original customer information along with:

- Cluster assignment
- Business segment
- PCA components

---

# 🛠️ Technologies Used

### Programming

- Python

### Machine Learning

- Scikit-learn
- K-Means Clustering
- StandardScaler
- PCA
- Silhouette Score

### Data Analysis

- Pandas
- NumPy

### Visualization

- Matplotlib
- Seaborn
- Plotly
- Chart.js

### Web Development

- Flask
- HTML
- CSS
- JavaScript

### Development Environment

- Jupyter Notebook

---

# 🚀 Installation & Setup

## 1. Clone Repository

```bash
git clone <your-repository-url>
cd customer_segmentation
```

## 2. Install Dependencies

```bash
pip install flask pandas numpy scikit-learn matplotlib seaborn plotly jupyter
```

## 3. Run the Flask Application

```bash
python app.py
```

Open:

```text
http://localhost:8000
```

## 4. Run the Jupyter Notebook

```bash
cd notebooks
jupyter notebook customer_segmentation.ipynb
```

Run all notebook cells sequentially.

---

# 🎯 Skills Demonstrated

This project demonstrates:

- Unsupervised Machine Learning
- K-Means Clustering
- Customer Segmentation
- RFM Analysis
- Feature Engineering
- Data Preprocessing
- StandardScaler
- Exploratory Data Analysis
- Elbow Method
- Silhouette Score
- PCA
- Business Analytics
- Customer Behavior Analysis
- Data Visualization
- Flask Web Development
- REST API Development

---

# 💡 Business Value

Customer segmentation can help businesses move from a **one-size-fits-all marketing strategy** toward targeted customer engagement.

Instead of sending the same campaign to everyone:

```text
Customer Data
      ↓
K-Means Segmentation
      ↓
Customer Groups
      ↓
Personalized Strategy
      ↓
Better Targeting & Customer Engagement
```

For example, a business can reward Champions, upsell to Loyal Customers, attempt to recover At-Risk customers, nurture New Customers, and run re-engagement campaigns for Lost Customers.

---

# 🔮 Future Improvements

The project can be extended by:

- Using a real transactional e-commerce dataset
- Automatically calculating RFM features from transaction history
- Saving and loading the trained clustering pipeline
- Adding real-time customer prediction
- Comparing K-Means with DBSCAN and Hierarchical Clustering
- Adding interactive Plotly visualizations
- Connecting the dashboard to a database
- Deploying the Flask application to the cloud
- Adding Docker containerization
- Adding automated model monitoring

---

# ⚠️ Important Note

The current notebook uses a **synthetically generated e-commerce dataset** designed to simulate different customer groups.

For a production system, the same workflow should be trained and validated using real customer transaction data.

---

# 👩‍💻 Author

**Sameeksha**

AI/ML & Data Science Enthusiast

---

# ⭐ Conclusion

This project demonstrates an end-to-end **customer segmentation and business analytics workflow** using K-Means clustering.

It combines **RFM analysis, feature scaling, optimal cluster analysis, K-Means, Silhouette Score, PCA visualization, revenue analysis, business recommendations, and Flask dashboard development**.

The project shows how unsupervised machine learning can transform customer behavioral data into meaningful segments that businesses can use for targeted marketing and customer relationship strategies.

