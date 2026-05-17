🚗 AutoVal — Car Price Estimator

AutoVal is a modern AI-powered web application built with Streamlit that predicts used car prices based on vehicle specifications such as year, mileage, fuel type, transmission, and ownership history.

It uses a trained machine learning regression model to estimate the market value of a car and provides an interactive, visually rich user experience.

✨ Features
🚘 Accurate price prediction using a trained ML model
📊 Interactive input form (year, mileage, fuel, etc.)
⚡ Instant prediction with dynamic UI updates
📈 Residual value & market positioning analysis
🧠 AI-powered insights (buying recommendations)
🕘 Prediction history tracking (session-based)
🎨 Modern dark UI with custom styling
📱 Fully responsive Streamlit interface
🧩 Embedded HTML components for rich result visualization
🧠 Machine Learning Model

The model is trained on structured car dataset features:

Input Features:
Present_Price
Driven_kms
Owner
Car_Age
Km_per_year
Fuel_Type (One-hot encoded)
Transmission (One-hot encoded)
Output:
Estimated selling price (in lakhs ₹)

The model is loaded from:
models/model.pkl

Feature mapping is handled using:
models/model_columns.pkl

🏗️ Project Structure
CodeAlpha_CarPricePrediction/
│
├── app.py                  # Main Streamlit application
├── models/
│   ├── model.pkl           # Trained ML model
│   └── model_columns.pkl   # Feature columns used by model
├── src/
│   ├── train.py
│
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation

🚀 Installation & Setup
1. Clone the repository
git clone https://github.com/Oumaima-boujlaib/CodeAlpha_CarPricePrediction.git
cd CodeAlpha_CarPricePrediction
2. Create virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate   # Mac/Linux
venv\Scripts\activate      # Windows
3. Install dependencies
pip install -r requirements.txt
4. Run the app
streamlit run app.py
📦 Requirements
streamlit
pandas
numpy
scikit-learn
pickle-mixin
📸 Application Overview
🔹 Input Interface

Users can enter:

Car manufacturing year
Mileage (km driven)
Number of previous owners
Fuel type (Petrol / Diesel / CNG)
Transmission type (Manual / Automatic)
🔹 Output Interface

The system displays:

💰 Estimated price
📊 Market category (Budget / Mid-range / Premium)
📉 Residual value percentage
📈 Market positioning bar
🧠 AI recommendation tip
🕘 Prediction history
🧠 Key Functionalities
🔹 Feature Engineering
Car Age = Current Year - Year
Km per Year = Driven_kms / Car_Age
🔹 Encoding Strategy
One-hot encoding for categorical variables
Alignment with trained model columns
🔹 Log Transformation Handling
Prediction is converted using:
np.expm1(prediction)
🎨 UI / UX Highlights
Custom dark theme design
Glassmorphism-style cards
Animated sections & smooth transitions
Embedded HTML result visualization
Responsive layout (2-column design)
📊 Example Output
Estimated Price: ₹5.8 lakhs
Category: Mid-range
Car Age: 6 years
Km/year: 8.2k
Residual Value: 72%
💡 Future Improvements
🌍 Deploy on Streamlit Cloud / Render
📡 Add real-time dataset updates
📊 Add charts (price distribution, trends)
🤖 Improve model accuracy (XGBoost / LightGBM)
📱 Convert to mobile-friendly PWA
🧾 Export report as PDF