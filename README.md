# CryptoPunks Price Prediction Tool  

## Project Overview  
This project was developed as my **Digital Futures Academy Capstone**, marking the conclusion of my time at the Academy and bringing together the technical and analytical skills I gained.  

The aim was to build a **prototype price prediction tool for NFTs**, focusing on **CryptoPunks**, one of the most iconic NFT collections in existence. Despite their huge cultural and financial impact, **pricing in the NFT space is often left to speculation and hype**.  

This project takes a step toward solving that problem by creating a **machine learning–driven tool** to forecast CryptoPunk values based on their traits and past sales. While just a prototype, it sets the foundation for tools that could make NFT trading more transparent and accessible.  

---

## Why NFT Price Prediction Matters  
- **Profit Potential** – NFT trading can be highly lucrative, but prices are unpredictable.  
- **Every Punk is Unique** – Traits and rarity make direct comparisons tricky.  
- **Transparency** – Most people can’t easily judge NFT value, leaving them excluded from the market.  
- **Market Growth** – Data-driven pricing is a step toward a more mature NFT ecosystem.  

---

## Features  
- **Data Preprocessing**: Cleaned and structured historical CryptoPunks sales data.  
- **Exploratory Data Analysis (EDA)**: Looked into trading volumes, trends, and pricing patterns.  
- **Machine Learning Models**:  
  - Linear Regression  
  - Logistic Regression  
  - Random Forest Regressor  
- **Trait-Based Predictions**: Considered Punk-specific attributes in price forecasts.  
- **Visualizations**: Built charts with `matplotlib`, `seaborn`, and `plotly` to bring findings to life.  

---

## Dataset  
- **Collection**: CryptoPunks  
- **Source**: Kaggle dataset (snapshot, October 2021)  
- **Format**: JSONL transaction history file  
- **Limitation**: Outdated data, not reflective of current market trends  

---

## Approach Overview  
1. **Dataset Acquisition** – Gathered and structured historical CryptoPunks sales.  
2. **Analysis** – Explored data to identify what drives value.  
3. **Prediction Models** – Built regression models to forecast Punk prices based on traits and history.  

---

## Limitations  
- Uses an old, static dataset.  
- Does not yet factor in:  
  - Wider crypto market trends  
  - NFT ecosystem health  
  - Seller reputation (e.g., multiple NFT ownership)  
  - Social buzz and community influence  

---

## Future Directions  
This project is just the beginning. Potential improvements include:  

1. **Real-Time Data** – Pulling in live sales from APIs like OpenSea or LooksRare.  
2. **Expanded Application** – Applying the same framework to other collections (e.g., Bored Ape Yacht Club, Azuki).  
3. **Smarter Models** – Trying deep learning (LSTMs, Transformers) for time-series forecasting.  
4. **User-Friendly Deployment** – Creating a web app (Flask, FastAPI, or Streamlit) for interactive valuation.  
5. **Richer Features** – Incorporating social and market ecosystem data for more realistic predictions.  

---

## Tech Stack  
- **Language**: Python  
- **Libraries**:  
  - Data: `pandas`, `numpy`  
  - Models: `scikit-learn`, `statsmodels`  
  - Viz: `matplotlib`, `seaborn`, `plotly`  

---

## Project Structure  
```
Capstone Final Project.ipynb   # Main notebook with analysis and models
txn_history-2021-10-07.jsonl   # Historical dataset
README.md                      # Project notes
```

---

## Disclaimer  
This project is a **prototype created for learning purposes only**.  
The predictions are not intended for financial use.  
