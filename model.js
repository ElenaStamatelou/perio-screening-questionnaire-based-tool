/*
 * Periodontitis screening model — logistic regression, 5 features.
 *
 * Exported from models_score\perio_binary_LR_2026-12-08_nijland/ in the
 * Questionnaire_validation research repo (model.pkl + scaler.pkl +
 * metadata.json), full precision, by src/export_model_js.py.
 * Training cohorts: 0N, 1N (n=341, 56 events).
 * LASSO (L1) model: Q7_floss_use, Q8_mouthwash_use have a coefficient of exactly 0 and are left out of the score (the tool still asks them, for completeness).
 * Predictor selection: lasso. Selected by calibrated_auc on pooled nested CV (cohorts ['0N', '1N'], severe_vs_nonsevere, engineering=yes): AUC 0.772, slope 1.13, O:E 1.00.
 * Do not hand-edit these numbers — re-export from the bundle if the shipped model changes.
 */

const MODEL = {
  intercept: -4.318686190806435,
  coefficients: {
    symptom_count: 3.1534698289406564,
    Age: 1.937359936760697,
    Sex: 0.11120710649340171,
    Smoking: 0.98443046885156,
    Q2_own_teeth_gum_health: 0.9530633383505348,
  },
  // MinMaxScaler bounds from training data, applied before the dot product.
  scaler: {
    symptom_count: { min: 0.0, max: 5.0 },
    Age: { min: 18.0, max: 90.0 },
    Sex: { min: 0.0, max: 1.0 },
    Smoking: { min: 0.0, max: 1.0 },
    Q2_own_teeth_gum_health: { min: 1.0, max: 5.0 },
  },
  // Referral cut-off on the predicted probability (metadata.json operating_threshold).
  operatingThreshold: 0.18,
  // Mean SCALED value of each feature over the 341 training patients: the reference of
  // explainSevereRisk() (SHAP values with the training data as background).
  trainingMeans: {
    symptom_count: 0.1906158357771261,
    Age: 0.5163734115347018,
    Sex: 0.5395894428152492,
    Smoking: 0.15542521994134897,
    Q2_own_teeth_gum_health: 0.5439882697947214,
  },
  // Share answering yes to each symptom question in the training cohort: the explanation
  // is given per question (they add up to the symptom count's value).
  symptomItemMeans: {
    Q1_gum_disease: 0.20527859237536658,
    Q3_gum_treatment: 0.2375366568914956,
    Q4_loose_teeth: 0.16422287390029325,
    Q5_bone_loss: 0.1906158357771261,
    Q6_tooth_appearance: 0.15542521994134897,
  },
};

// The five yes/no symptom questions summed into `symptom_count`.
const SYMPTOM_KEYS = ['Q1_gum_disease', 'Q3_gum_treatment', 'Q4_loose_teeth',
                       'Q5_bone_loss', 'Q6_tooth_appearance'];

/**
 * answers: { Q1_gum_disease (bool), Q3_gum_treatment (bool), Q4_loose_teeth (bool), Q5_bone_loss (bool), Q6_tooth_appearance (bool), Age, Sex ('male'|'female'), Smoking (bool), Q2_own_teeth_gum_health }
 *
 * Returns the model's inputs before scaling, keyed by feature.
 */
function modelInputs(answers) {
  const symptom_count = SYMPTOM_KEYS.reduce(
    (sum, key) => sum + (answers[key] ? 1 : 0), 0);
  return {
    symptom_count,
    Age: answers.Age,
    Sex: answers.Sex === 'male' ? 1 : 0,
    Smoking: answers.Smoking ? 1 : 0,
    Q2_own_teeth_gum_health: answers.Q2_own_teeth_gum_health,
  };
}

function scaledInput(raw, key) {
  const { min, max } = MODEL.scaler[key];
  return (raw[key] - min) / (max - min);
}

/**
 * Returns P(severe periodontitis), a number in [0, 1].
 */
function predictSevereRisk(answers) {
  const raw = modelInputs(answers);
  let logit = MODEL.intercept;
  for (const key in MODEL.coefficients) {
    logit += MODEL.coefficients[key] * scaledInput(raw, key);
  }
  return 1 / (1 + Math.exp(-logit));
}

/**
 * Why this result: the SHAP value of each feature, on the log-odds scale, relative to the average
 * training patient. For this logistic regression they are exact (coefficient x (scaled value - training
 * mean)); positive raises the predicted probability, negative lowers it. They add up to
 * logit(prediction) - logit(average patient). Returns { values: {feature: shap}, inputs: raw inputs }.
 * The symptom count is reported per question (MODEL.symptomItemMeans): the count is a sum, so each question
 * has the coefficient of the count divided by its range, and the five values add up to the count's value.
 */
function explainSevereRisk(answers) {
  const raw = modelInputs(answers);
  const values = {};
  for (const key in MODEL.coefficients) {
    if (key === 'symptom_count' && MODEL.symptomItemMeans) {
      const { min, max } = MODEL.scaler[key];
      const perItem = MODEL.coefficients[key] / (max - min);
      for (const item in MODEL.symptomItemMeans) {
        values[item] = perItem * ((answers[item] ? 1 : 0) - MODEL.symptomItemMeans[item]);
      }
      continue;
    }
    values[key] = MODEL.coefficients[key] * (scaledInput(raw, key) - MODEL.trainingMeans[key]);
  }
  return { values, inputs: raw };
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { predictSevereRisk, MODEL, SYMPTOM_KEYS, explainSevereRisk };
}
