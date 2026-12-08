document.addEventListener("DOMContentLoaded", function () {

    const form = document.getElementById("predictionForm");
    const resultSection = document.getElementById("resultSection");
    const resultMessage = document.getElementById("resultMessage");
    const predictBtn = document.getElementById("predictBtn");
    const presetLowBtn = document.getElementById("presetLowRisk");
    const presetHighBtn = document.getElementById("presetHighRisk");

    if (!form || !resultSection || !resultMessage || !predictBtn) {
        console.error("Required HTML elements are missing.");
        return;
    }

    const FEATURES = [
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
    ];

    const MODEL_NAMES = [
        "Decision Tree",
        "SVM",
        "Logistic Regression",
        "KNN",
        "Random Forest"
    ];

    const SAMPLE_PRESETS = {
        low: {
            Age: 42,
            Gender: 0,
            Diabetes: 0,
            Smoking: 1,
            Alcohol_Consumption: 0,
            Physical_Activity: 0,
            Cholesterol_Level: 248,
            LDL_Level: 93,
            HDL_Level: 42,
            Diastolic_BP: 119,
            Family_History: 0,
            Heart_Attack_History: 0
        },
        high: {
            Age: 22,
            Gender: 1,
            Diabetes: 0,
            Smoking: 0,
            Alcohol_Consumption: 0,
            Physical_Activity: 1,
            Cholesterol_Level: 277,
            LDL_Level: 150,
            HDL_Level: 23,
            Diastolic_BP: 109,
            Family_History: 0,
            Heart_Attack_History: 0
        }
    };

    function clearPresetHighlight() {
        if (presetLowBtn) presetLowBtn.classList.remove("is-active");
        if (presetHighBtn) presetHighBtn.classList.remove("is-active");
    }

    function applyPreset(sample, activeBtn) {
        FEATURES.forEach(function (feature) {
            const field = document.getElementById(feature);
            if (field && sample[feature] !== undefined) {
                field.value = String(sample[feature]);
            }
        });
        clearPresetHighlight();
        if (activeBtn) {
            activeBtn.classList.add("is-active");
        }
        resultSection.hidden = true;
        resultMessage.innerHTML = "";
    }

    if (presetLowBtn) {
        presetLowBtn.addEventListener("click", function () {
            applyPreset(SAMPLE_PRESETS.low, presetLowBtn);
        });
    }

    if (presetHighBtn) {
        presetHighBtn.addEventListener("click", function () {
            applyPreset(SAMPLE_PRESETS.high, presetHighBtn);
        });
    }

    form.addEventListener("input", clearPresetHighlight);

    // FORM SUBMISSION
    form.addEventListener("submit", async function (event) {

        event.preventDefault();

        const inputData = {};

        // GET ALL 12 INPUT VALUES
        for (const feature of FEATURES) {

            const field = document.getElementById(feature);

            if (!field || field.value.trim() === "") {
                showError("Missing input: " + feature);
                return;
            }

            const value = Number(field.value);

            if (!Number.isFinite(value)) {
                showError("Invalid value: " + feature);
                return;
            }

            inputData[feature] = value;
        }

        // VALIDATE BINARY INPUTS
        const binaryFields = [
            "Gender",
            "Diabetes",
            "Smoking",
            "Alcohol_Consumption",
            "Physical_Activity",
            "Family_History",
            "Heart_Attack_History"
        ];

        for (const field of binaryFields) {

            if (![0, 1].includes(inputData[field])) {
                showError(field + " must be 0 or 1.");
                return;
            }
        }

        if (inputData.Age < 1 || inputData.Age > 120) {
            showError("Age must be between 1 and 120.");
            return;
        }

        // LOADING
        predictBtn.disabled = true;
        predictBtn.textContent = "Predicting...";

        resultSection.hidden = false;

        resultMessage.innerHTML = `
            <div class="result-summary">
                <div class="summary-title">Generating predictions...</div>
            </div>
        `;

        try {

            // SEND DATA TO FLASK
            const response = await fetch("/predict", {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify(inputData)
            });

            const rawText = await response.text();

            let data;

            try {
                data = JSON.parse(rawText);
            } catch (error) {
                throw new Error(
                    "Flask did not return JSON. Response: " +
                    rawText.slice(0, 400)
                );
            }

            console.log("HTTP STATUS:", response.status);
            console.log("FLASK RESPONSE:", data);

            if (!response.ok) {
                throw new Error(
                    data.message || "Server error: " + response.status
                );
            }

            if (!data.results) {
                throw new Error(
                    "Prediction results are missing from Flask response."
                );
            }

            // DISPLAY ALL FIVE MODEL RESULTS
            let cardsHTML = "";
            let tableRowsHTML = "";
            let successful = 0;
            let positiveCount = 0;
            let negativeCount = 0;

            MODEL_NAMES.forEach(function (modelName) {

                const result = data.results[modelName];

                if (
                    result &&
                    result.prediction !== null &&
                    result.prediction !== undefined &&
                    (result.error === null || result.error === undefined)
                ) {

                    successful++;

                    const predInfo = formatPredictionInfo(result);

                    if (predInfo.isPositive) {
                        positiveCount++;
                    } else if (predInfo.isNegative) {
                        negativeCount++;
                    }

                    let probZeroText = "N/A";
                    let probOneText = "N/A";

                    if (result.probability) {
                        if (result.probability["0"] !== undefined) {
                            probZeroText = (Number(result.probability["0"]) * 100).toFixed(1) + "%";
                        }
                        if (result.probability["1"] !== undefined) {
                            probOneText = (Number(result.probability["1"]) * 100).toFixed(1) + "%";
                        }
                    }

                    tableRowsHTML += `
                        <tr>
                            <td class="table-model-name">${escapeHTML(modelName)}</td>
                            <td>
                                <span class="prediction-badge ${predInfo.badgeClass}">
                                    ${escapeHTML(predInfo.label)}
                                </span>
                            </td>
                            <td>${escapeHTML(probZeroText)}</td>
                            <td>${escapeHTML(probOneText)}</td>
                        </tr>
                    `;

                    cardsHTML += `
                        <div class="result-card ${predInfo.cardClass}">
                            <div class="result-card-header">
                                <h3>${escapeHTML(modelName)}</h3>
                                <span class="prediction-badge ${predInfo.badgeClass}">
                                    ${escapeHTML(predInfo.label)}
                                </span>
                            </div>
                    `;

                    // SHOW CLASS PROBABILITIES
                    if (result.probability) {

                        cardsHTML += `<div class="probability-details">`;

                        Object.entries(result.probability).forEach(
                            function ([label, probability]) {

                                const percentageNum = Number(probability) * 100;
                                const percentage = percentageNum.toFixed(2);
                                const isClassOne = String(label).trim() === "1";
                                const friendlyLabel = formatClassLabel(label);
                                const fillClass = isClassOne
                                    ? "fill-high-risk"
                                    : "fill-low-risk";

                                cardsHTML += `
                                    <div class="probability-item">
                                        <div class="probability-header">
                                            <span>${escapeHTML(friendlyLabel)}</span>
                                            <strong>${percentage}%</strong>
                                        </div>
                                        <div class="probability-bar">
                                            <div class="probability-fill ${fillClass}"
                                                 style="width: ${Math.min(100, Math.max(0, percentageNum))}%">
                                            </div>
                                        </div>
                                    </div>
                                `;
                            }
                        );

                        cardsHTML += `</div>`;
                    } else {
                        cardsHTML += `
                            <div class="probability-details probability-unavailable">
                                <span>Probability scores not enabled for this model.</span>
                            </div>
                        `;
                    }

                    cardsHTML += `</div>`;

                } else {

                    const errorText = result
                        ? result.error || "Prediction unavailable."
                        : "Model result missing from Flask response.";

                    tableRowsHTML += `
                        <tr>
                            <td class="table-model-name">${escapeHTML(modelName)}</td>
                            <td colspan="3" class="prediction-error">Prediction failed</td>
                        </tr>
                    `;

                    cardsHTML += `
                        <div class="result-card card-error">
                            <div class="result-card-header">
                                <h3>${escapeHTML(modelName)}</h3>
                            </div>
                            <p class="prediction-error">
                                Prediction failed
                            </p>

                            <small class="error-details">
                                ${escapeHTML(errorText)}
                            </small>
                        </div>
                    `;
                }
            });

            const totalLoaded = Number(data.total_loaded) || 0;

            const overallText =
                positiveCount > negativeCount
                    ? "Heart Attack Possibility"
                    : negativeCount > positiveCount
                        ? "No Heart Attack Possibility"
                        : "Inconclusive";
            const overallClass =
                positiveCount > negativeCount
                    ? "summary-high-risk"
                    : "summary-low-risk";

            resultMessage.innerHTML = `
                <div class="result-summary ${overallClass}">
                    <div class="summary-title">${escapeHTML(overallText)}</div>
                    <p class="summary-sub">
                        ${positiveCount} of ${successful} models predicted Heart Attack Possibility;
                        ${negativeCount} predicted No Heart Attack Possibility.
                    </p>

                    <div class="summary-kpis">
                        <div class="kpi-chip">
                            <span>Models Evaluated</span>
                            <strong>${successful} / ${totalLoaded}</strong>
                        </div>
                        <div class="kpi-chip kpi-high">
                            <span>Heart Attack Possibility</span>
                            <strong>${positiveCount}</strong>
                        </div>
                        <div class="kpi-chip kpi-low">
                            <span>No Heart Attack Possibility</span>
                            <strong>${negativeCount}</strong>
                        </div>
                    </div>
                </div>

                <div class="comparison-table-wrapper">
                    <div class="table-scroll">
                        <table class="comparison-table">
                            <thead>
                                <tr>
                                    <th>Model</th>
                                    <th>Prediction</th>
                                    <th>No Heart Attack Prob.</th>
                                    <th>Heart Attack Prob.</th>
                                </tr>
                            </thead>
                            <tbody>
                                ${tableRowsHTML}
                            </tbody>
                        </table>
                    </div>
                </div>

                <div class="results-grid">
                    ${cardsHTML}
                </div>
            `;

            resultSection.scrollIntoView();
            refreshUserHistory();

        } catch (error) {

            console.error("PREDICTION ERROR:", error);

            showError(error.message);

        } finally {

            predictBtn.disabled = false;
            predictBtn.textContent = "Predict";
        }
    });


    // RESET FORM
    form.addEventListener("reset", function () {

        clearPresetHighlight();
        resultSection.hidden = true;
        resultMessage.innerHTML = "";

    });


    // REFRESH USER PERSONAL PREDICTION HISTORY
    async function refreshUserHistory() {
        const container = document.getElementById("userHistoryContainer");
        if (!container) return;

        try {
            const resp = await fetch("/api/my-predictions");
            if (!resp.ok) return;
            const payload = await resp.json();
            const items = payload.predictions || [];

            if (!items.length) {
                container.innerHTML = `<p class="empty-state">You have no previous predictions yet. Fill out the form above and click Predict to save your first result.</p>`;
                return;
            }

            const rowsHTML = items.map(function (item) {
                const isRisk = item.consensus === "Heart Attack Possibility";
                const badgeClass = isRisk ? "badge-high-risk" : "badge-low-risk";

                let inputsHTML = "";
                if (item.inputs) {
                    const inputItems = Object.entries(item.inputs).map(function ([k, v]) {
                        return `<div class="detail-item"><span>${escapeHTML(k.replace(/_/g, " "))}:</span><strong>${escapeHTML(v)}</strong></div>`;
                    }).join("");
                    inputsHTML = `<div class="details-section"><strong>Patient Inputs</strong><div class="details-grid">${inputItems}</div></div>`;
                }

                let modelsHTML = "";
                if (item.model_results) {
                    const modelItems = Object.entries(item.model_results).map(function ([m, res]) {
                        return `<div class="detail-item"><span>${escapeHTML(m)}:</span><strong>${escapeHTML(res)}</strong></div>`;
                    }).join("");
                    modelsHTML = `<div class="details-section"><strong>Model Predictions</strong><div class="details-grid">${modelItems}</div></div>`;
                }

                return `
                    <tr>
                        <td>${escapeHTML(item.timestamp)}</td>
                        <td>${escapeHTML(item.age)}</td>
                        <td>${escapeHTML(item.gender)}</td>
                        <td>${escapeHTML(item.cholesterol)}</td>
                        <td>${escapeHTML(item.diastolic_bp)}</td>
                        <td><span class="prediction-badge ${badgeClass}">${escapeHTML(item.consensus)}</span></td>
                        <td>
                            <details class="details-toggle">
                                <summary>View Details</summary>
                                <div class="details-box">${inputsHTML}${modelsHTML}</div>
                            </details>
                        </td>
                    </tr>
                `;
            }).join("");

            container.innerHTML = `
                <div class="table-scroll">
                    <table class="comparison-table">
                        <thead>
                            <tr>
                                <th>Date &amp; Time</th>
                                <th>Age</th>
                                <th>Gender</th>
                                <th>Cholesterol</th>
                                <th>Diastolic BP</th>
                                <th>Result</th>
                                <th>Details</th>
                            </tr>
                        </thead>
                        <tbody>${rowsHTML}</tbody>
                    </table>
                </div>
            `;
        } catch (err) {
            console.error("Failed to refresh user history:", err);
        }
    }


    // DISPLAY ERROR
    function showError(message) {

        resultSection.hidden = false;

        resultMessage.innerHTML = `
            <div class="result-card card-error">
                <p class="prediction-error">
                    Prediction Error: ${escapeHTML(message)}
                </p>
            </div>
        `;
    }


    // MAP MODEL PREDICTION (0 / 1) TO HUMAN-READABLE LABEL
    function formatPredictionInfo(result) {

        const rawCode =
            result.prediction_code !== undefined && result.prediction_code !== null
                ? result.prediction_code
                : result.prediction;

        const normalized = String(rawCode).trim().toLowerCase();

        if (normalized === "1" || normalized === "1.0" || normalized === "positive" || normalized === "heart attack possibility") {
            return {
                label: "Heart Attack Possibility",
                isPositive: true,
                isNegative: false,
                badgeClass: "badge-high-risk",
                cardClass: "card-high-risk"
            };
        }

        if (normalized === "0" || normalized === "0.0" || normalized === "negative" || normalized === "no heart attack possibility") {
            return {
                label: "No Heart Attack Possibility",
                isPositive: false,
                isNegative: true,
                badgeClass: "badge-low-risk",
                cardClass: "card-low-risk"
            };
        }

        return {
            label: String(result.prediction),
            isPositive: false,
            isNegative: false,
            badgeClass: "badge-low-risk",
            cardClass: "card-low-risk"
        };
    }


    // MAP CLASS PROBABILITY KEY (0 / 1) TO LABEL
    function formatClassLabel(label) {

        const normalized = String(label).trim().toLowerCase();

        if (normalized === "1" || normalized === "1.0") {
            return "Heart Attack Possibility";
        }

        if (normalized === "0" || normalized === "0.0") {
            return "No Heart Attack Possibility";
        }

        return "Class " + label;
    }


    // SAFE HTML OUTPUT
    function escapeHTML(value) {

        return String(value).replace(/[&<>"']/g, function (character) {

            const replacements = {
                "&": "&amp;",
                "<": "&lt;",
                ">": "&gt;",
                '"': "&quot;",
                "'": "&#039;"
            };

            return replacements[character];
        });
    }

});
