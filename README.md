# Heart Attack Prediction

Machine learning web application built with Flask and five trained scikit-learn classifiers (`Decision Tree`, `SVM`, `Logistic Regression`, `KNN`, `Random Forest`).

## Upload to GitHub

> **Note on file size:** `r_model.pkl` is ~29 MB, which exceeds GitHub's 25 MB browser drag-and-drop limit, so push using **Git** (`git push` supports up to 100 MB per file).

1. Install Git if not already installed (`winget install --id Git.Git -e` or from https://git-scm.com).
2. Create a new repository on GitHub (for example, `heart-attack-prediction`).
3. Push from this folder:
   ```bash
   git init
   git add .
   git commit -m "Initial commit: Heart Attack Prediction app"
   git branch -M main
   git remote add origin https://github.com/<your-username>/heart-attack-prediction.git
   git push -u origin main
   ```

## Deploy on Render

1. Sign in to [Render](https://render.com) and click **New + → Web Service** (or **Blueprint** to use `render.yaml` automatically).
2. Connect your GitHub repository.
3. Verify the settings:
   - **Runtime**: `Python 3`
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `gunicorn app:app --bind 0.0.0.0:$PORT`
4. Under **Environment Variables**, set:
   - `FLASK_SECRET_KEY` (any long random string)
   - `ADMIN_USERNAME` (`ROHAN`)
   - `ADMIN_PASSWORD` (`1460`)
5. Click **Deploy Web Service**. Render will build and provide your permanent public `https://*.onrender.com` URL.
