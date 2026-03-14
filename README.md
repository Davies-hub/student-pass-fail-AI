# Student Pass/Fail Predictor

A modern, visually impressive web application that predicts whether a student will pass or fail based on their attendance, homework completion, midterm score, and study hours. Built with Flask and scikit-learn, this project demonstrates both machine learning and UI/UX best practices.

---

## Features

- **Pass/Fail Prediction**: Enter student metrics and receive a prediction (PASS/FAIL) and the probability of passing.
- **Modern UI**: Responsive, mobile-first design with a sophisticated, playful aesthetic. Uses Nunito font, glassmorphism, and a high-contrast color palette.
- **Model Transparency**: The platform uses a Logistic Regression model for predictions, ensuring interpretability and reliability.
- **Learning with Random Forest**: A Random Forest model was also trained and evaluated for comparison, but is not available in the web interface. This was included for educational and benchmarking purposes.

---

## Demo

![Screenshot of the app](screenshot.png)

---

## Getting Started

### 1. Clone the Repository

```sh
git clone https://github.com/yourusername/student-pass-fail-ai.git
cd student-pass-fail-ai
```

### 2. Install Dependencies

It is recommended to use a virtual environment:

```sh
python -m venv .venv
.venv\Scripts\activate  # On Windows
# Or: source .venv/bin/activate  # On Mac/Linux
pip install -r requirements.txt
```

### 3. Prepare Data

- The dataset is located at `data/raw/Student-Pass-Fail-Data.csv`.
- You can check the dataset using the script:

```sh
python scripts/check_dataset.py
```

### 4. Train Models (Optional)

- To retrain and compare models:

```sh
python src/compare_models.py
```

- This will train both Logistic Regression and Random Forest models, saving them to `models/pipe_lr.joblib` and `models/pipe_rf.joblib` respectively.
- **Note:** Only the Logistic Regression model is used in the web app. Random Forest is included for learning and comparison.

### 5. Run the Web App

```sh
python src/app.py
```

- Open your browser and go to [http://127.0.0.1:5000](http://127.0.0.1:5000)

---

## Project Structure

```
├── data/
│   └── raw/Student-Pass-Fail-Data.csv
├── models/
│   ├── pipe_lr.joblib
│   └── pipe_rf.joblib
├── scripts/
│   └── check_dataset.py
├── src/
│   ├── app.py
│   ├── compare_models.py
│   ├── evaluate.py
│   ├── quick_predict.py
│   ├── train.py
│   ├── static/
│   │   └── style.css
│   └── templates/
│       └── index.html
├── requirements.txt
└── README.md
```

---

## Model Details

- **Logistic Regression**: Used in the web app for its interpretability and reliability in binary classification.
- **Random Forest**: Trained and evaluated for comparison, but not used in the deployed app. Results and code are available for reference in `src/compare_models.py`.

---

## Design System

- **Colors**: Charcoal (#171e19), Vibrant Red (#ca0013), Gray-Green (#b7c6c2), Off-White (#eeebe3), White (#ffffff)
- **Typography**: Nunito (400-900)
- **UI**: Glassmorphism, large border radii, soft shadows, and responsive layout
- **No pure black**: Always use #171e19 for dark elements

---

## License

This project is for educational/demo purposes. Please see `LICENSE` if included, or contact the author for usage details.

---

## Acknowledgements

- [scikit-learn](https://scikit-learn.org/)
- [Flask](https://flask.palletsprojects.com/)
- [RandomUser.me](https://randomuser.me/) for profile images
- Design inspiration from modern health and parenting apps

---

## Contact

For questions or contributions, please open an issue or pull request on GitHub.
