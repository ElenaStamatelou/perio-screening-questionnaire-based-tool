/*
 * Periodontitis screening model — logistic regression, 8 features.
 *
 * Exported from models_lasso\perio_binary_LR_2026-11-30_nijland/ in the
 * Questionnaire_validation research repo (model.pkl + scaler.pkl +
 * metadata.json), full precision, by src/export_model_js.py.
 * Training cohorts: 0N, 1N (n=341, 56 events).
 * LASSO (L1) model: Q6_tooth_appearance, Q7_floss_use, Q8_mouthwash_use have a coefficient of exactly 0 and are left out (the tool does not ask them).
 * Predictor selection: lasso. Selected by calibrated_auc on pooled nested CV (cohorts ['0N', '1N'], severe_vs_nonsevere, engineering=no): AUC 0.772, slope 1.09, O:E 1.00.
 * Do not hand-edit these numbers — re-export from the bundle if the shipped model changes.
 */

const MODEL = {
  intercept: -3.9271872314904224,
  coefficients: {
    Age: 1.3043938440355975,
    Sex: 0.0013719427086051508,
    Smoking: 0.8650291505076418,
    Q1_gum_disease: 0.5053976896942923,
    Q2_own_teeth_gum_health: 1.0061876356235833,
    Q3_gum_treatment: 1.1653752958690484,
    Q4_loose_teeth: 0.9144692867492107,
    Q5_bone_loss: 0.35205062293606376,
  },
  // MinMaxScaler bounds from training data, applied before the dot product.
  scaler: {
    Age: { min: 18.0, max: 90.0 },
    Sex: { min: 0.0, max: 1.0 },
    Smoking: { min: 0.0, max: 1.0 },
    Q1_gum_disease: { min: 0.0, max: 1.0 },
    Q2_own_teeth_gum_health: { min: 1.0, max: 5.0 },
    Q3_gum_treatment: { min: 0.0, max: 1.0 },
    Q4_loose_teeth: { min: 0.0, max: 1.0 },
    Q5_bone_loss: { min: 0.0, max: 1.0 },
  },
  // Referral cut-off on the predicted probability (metadata.json operating_threshold).
  operatingThreshold: 0.17,
  // Mean SCALED value of each feature over the 341 training patients: the reference of
  // explainSevereRisk() (SHAP values with the training data as background).
  trainingMeans: {
    Age: 0.5163734115347018,
    Sex: 0.5395894428152492,
    Smoking: 0.15542521994134897,
    Q1_gum_disease: 0.20527859237536658,
    Q2_own_teeth_gum_health: 0.5439882697947214,
    Q3_gum_treatment: 0.2375366568914956,
    Q4_loose_teeth: 0.16422287390029325,
    Q5_bone_loss: 0.1906158357771261,
  },
};

/**
 * answers: { Age, Sex ('male'|'female'), Smoking (bool), Q1_gum_disease (bool), Q2_own_teeth_gum_health, Q3_gum_treatment (bool), Q4_loose_teeth (bool), Q5_bone_loss (bool) }
 *
 * Returns the model's inputs before scaling, keyed by feature.
 */
function modelInputs(answers) {
  return {
    Age: answers.Age,
    Sex: answers.Sex === 'male' ? 1 : 0,
    Smoking: answers.Smoking ? 1 : 0,
    Q1_gum_disease: answers.Q1_gum_disease ? 1 : 0,
    Q2_own_teeth_gum_health: answers.Q2_own_teeth_gum_health,
    Q3_gum_treatment: answers.Q3_gum_treatment ? 1 : 0,
    Q4_loose_teeth: answers.Q4_loose_teeth ? 1 : 0,
    Q5_bone_loss: answers.Q5_bone_loss ? 1 : 0,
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
  module.exports = { predictSevereRisk, MODEL, explainSevereRisk };
}
