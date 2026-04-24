# 🛍️ Customer Segmentation using K-Means Clustering

## Project Overview
An end-to-end E-Commerce customer segmentation project using K-Means clustering with a full Flask web dashboard.

## Project Structure
```
customer_segmentation/
├── app.py                          # Flask web application (port 8000)
├── notebooks/
│   └── customer_segmentation.ipynb # Full Jupyter notebook
├── static/
│   ├── dist_plot.png               # Feature distributions
│   ├── corr_heatmap.png            # Correlation heatmap
│   ├── elbow_silhouette.png        # Optimal K selection
│   ├── cluster_plot.png            # PCA cluster visualization
│   ├── rfm_boxplot.png             # RFM analysis boxplots
│   ├── revenue_pie.png             # Revenue by segment
│   ├── segmented_customers.csv     # Exported dataset
│   └── model_stats.json            # Model performance stats
└── templates/
    └── index.html                  # Dashboard UI
```

## Setup & Run

### 1. Install Dependencies
```bash
pip install flask pandas numpy scikit-learn matplotlib seaborn plotly jupyter
```

### 2. Run Flask Dashboard
```bash
python app.py
# Open: http://localhost:8000
```

### 3. Run Jupyter Notebook
```bash
cd notebooks
jupyter notebook customer_segmentation.ipynb
```

## Skills Demonstrated
| Skill | Implementation |
|---|---|
| **Unsupervised Learning** | K-Means clustering with optimal K=5 |
| **Feature Engineering** | RFM scoring (Recency, Frequency, Monetary) |
| **Dimensionality Reduction** | PCA for 2D visualization |
| **Model Evaluation** | Elbow method + Silhouette score |
| **Data Visualization** | Matplotlib, Seaborn, Chart.js |
| **Business Analytics** | Segment labeling, revenue analysis |
| **Web Development** | Flask REST API + Interactive Dashboard |

## Customer Segments
| Segment | Description | Action |
|---|---|---|
| 💎 Champions | High spend, frequent, recent | Reward with VIP perks |
| 🥇 Loyal Customers | Regular buyers, good value | Upsell & referral programs |
| ⚠️ At Risk | Past buyers, now inactive | Win-back campaigns |
| 🆕 New Customers | First-time buyers | Onboarding & nurturing |
| 😴 Lost Customers | Long inactive | Aggressive re-engagement |

## API Endpoints
- `GET /` — Dashboard homepage
- `GET /api/stats` — Model statistics & segment data
- `GET /api/scatter` — PCA scatter data for visualization
- `POST /api/predict` — Predict segment for new customer
- `GET /api/table` — Paginated customer records
