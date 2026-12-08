# Periodontitis risk screening — prototype

**Live tool: <https://periodontitisscreening.nl>**

A single static page: eleven questions in (flossing and mouthwash use are asked but carry no weight), an estimated risk of severe
periodontitis out. No backend — the logistic regression model runs entirely
in the browser (`model.js`), so nothing typed into the form is sent or
stored anywhere. Anonymous page-visit counts (not form answers) are tracked
via [GoatCounter](https://www.goatcounter.com/) — see "Usage stats" below.

**Status: prototype / demo.** This is not a validated clinical tool. The
model was trained on Dutch cohort data using the validated Dutch wording of
Verhulst et al. (2019); the English questions on this page are an
unvalidated adaptation for demonstration purposes. See the "About this tool"
panel on the result screen for the full caveats, and
`docs/web_tool_design.md` in the source research repo
(`Questionnaire_validation`, private) for the underlying design decisions.

## Run locally

No build step. Either open `index.html` directly in a browser, or serve it:

```
python3 -m http.server 8000
```

then visit `http://localhost:8000`.

## Correctness check

`model.js` is exported (via the research repo's `src/export_model_js.py`) from
the newest `perio_binary_LR_*` bundle in the source research repo's `models/`,
at full floating-point precision. `test/verify_against_python.py` finds that
same latest bundle itself — it no longer hardcodes a bundle date, which is what
let it go stale against this file once already — loads it with joblib, and
checks that `model.js`'s predictions agree with `model.predict_proba()` to
within 1e-9, for six fixed test patients. Run it whenever `model.js` is
regenerated:

```
python3 test/verify_against_python.py
```

(Requires the research repo's venv — joblib, scikit-learn, pandas — and
access to the model bundle.)

## "Why this result?"

The result screen shows which answers raised or lowered the predicted
probability. These are the SHAP values of the model (training cohort as
background). For a logistic regression they are exact: coefficient ×
(scaled answer − training mean), computed by `explainSevereRisk()` in
`model.js` from the training means that `export_model_js.py` writes into it.
On 300 random answer sets they agreed with Python's `shap.LinearExplainer`
to within 1e-15.

## Deploying to GitHub Pages

1. Push this directory to a public GitHub repo.
2. Repo Settings → Pages → Deploy from branch → `main`, root.
3. The page is served at `https://<user>.github.io/<repo>/`.
4. Custom domain: the `CNAME` file holds `periodontitisscreening.nl`. At the DNS
   provider, the apex has the four GitHub Pages A records (185.199.108.153 to
   185.199.111.153) and `www` is a CNAME to `elenastamatelou.github.io`.

No GitHub Actions or build step needed — it's plain HTML/CSS/JS.

## Usage stats

GitHub's own repo Insights → Traffic tab does not track visits to the
published Pages site, only visits to the repo on github.com. Instead,
`index.html` loads [GoatCounter](https://www.goatcounter.com/), a free,
privacy-first analytics script (no cookies, no personal data) that counts
page visits, referrers, and browsers only — never form answers. View the
numbers at `https://perio-screening.goatcounter.com`.
