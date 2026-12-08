
import pickle
from pathlib import Path

model_files = {
    "Decision Tree": "d_model.pkl",
    "SVM": "s_model.pkl",
    "Logistic Regression": "l_model.pkl",
    "KNN": "k_model.pkl",
    "Random Forest": "r_model.pkl"
}

for name, filename in model_files.items():

    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    try:
        with open(filename, "rb") as file:
            model = pickle.load(file)

        print("Model type:", type(model).__name__)

        print("Expected number of features:",
              getattr(model, "n_features_in_", "Not available"))

        print("Expected feature names:",
              getattr(model, "feature_names_in_", "Not available"))

        if hasattr(model, "steps"):
            print("Pipeline steps:", model.steps)

        print("Model loaded successfully!")

    except Exception as error:
        print("ERROR:", repr(error))
