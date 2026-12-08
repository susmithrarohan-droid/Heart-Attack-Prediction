
import pickle
import pandas as pd

FEATURES = [
    "Age",
    "Gender",
    "Diabetes",
    "Smoking",
    "Alcohol_Consumption",
    "Physical_Activity",
    "Cholesterol_Level",
    "LDL_Level",
    "HDL_Level",
    "Diastolic_BP",
    "Family_History",
    "Heart_Attack_History"
]

# Test input only - not a real patient assessment
test_data = pd.DataFrame([[
    45, 1, 0, 0, 0, 1,
    200, 120, 50, 80, 0, 0
]], columns=FEATURES)

model_files = {
    "Decision Tree": "d_model.pkl",
    "SVM": "s_model.pkl",
    "Logistic Regression": "l_model.pkl",
    "KNN": "k_model.pkl",
    "Random Forest": "r_model.pkl"
}

for name, filename in model_files.items():

    print("\n" + "=" * 45)
    print(name)
    print("=" * 45)

    try:
        with open(filename, "rb") as file:
            model = pickle.load(file)

        prediction = model.predict(test_data)

        print("PREDICTION:", prediction[0])

        if hasattr(model, "predict_proba"):
            probability = model.predict_proba(test_data)
            print("PROBABILITY:", probability[0])

        print("STATUS: SUCCESS")

    except Exception as error:
        print("STATUS: FAILED")
        print("ERROR:", repr(error))
