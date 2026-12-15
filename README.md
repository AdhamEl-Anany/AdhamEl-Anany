<h1 align="center">Adham Hany</h1>
<h3 align="center">Machine Learning & NLP Engineer (in training) · CS Student · Educator</h3>

<p align="center">
  <a href="https://adham-hany.com/en"><img src="https://img.shields.io/badge/Platform-adham--hany.com-000000?style=for-the-badge&logo=googlechrome&logoColor=white" /></a>
  <a href="https://www.youtube.com/@adhamhanyofficial"><img src="https://img.shields.io/badge/YouTube-Channel-FF0000?style=for-the-badge&logo=youtube&logoColor=white" /></a>
  <a href="https://www.linkedin.com/in/adham-hany-93878933a"><img src="https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white" /></a>
</p>

---

## About me

- **Focus:** Machine Learning, NLP with Transformers, and AI Agents. I care about measured results: every model I ship is compared against a baseline on a held-out test set.
- **Data, end to end:** cleaning, EDA, statistics and hypothesis testing, feature engineering, modeling, and evaluation.
- **Deployment:** my full-stack background (FastAPI, Docker, React) is how I put models in front of real users, with live demos.
- **Teaching:** I explain Computer Science **in Arabic** on my [learning platform](https://adham-hany.com/ar) and [YouTube](https://www.youtube.com/@adhamhanyofficial): 280+ videos and 40+ courses and university lecture series (ML, AI, data analysis, databases, algorithms), with PDF notes.
- B.Sc. Computer Science student at **Helwan National University**.

---

## Featured AI / ML Projects

### 1. [Trip Duration Prediction (NYC Taxi ETA)](https://github.com/AdhamEl-Anany/trip-duration-prediction) · [Live demo](https://adhamel-anany.github.io/trip-duration-prediction/)
Team regression project on **1.45M NYC taxi trips**: predict travel time from pickup/drop-off location, time, OSRM road routes and weather. 13 models trained on the same features and the same 289k-trip test set, then the best one served in a real-time web app that runs fully in the browser.

| Model | RMSLE ↓ | R² (log) ↑ | MAE |
|---|---|---|---|
| Baseline (mean) | 0.729 | 0.000 | 443 s |
| Linear Regression | 0.448 | 0.622 | 274 s |
| Random Forest | 0.319 | 0.808 | 176 s |
| XGBoost | 0.297 | 0.835 | 162 s |
| **CatBoost** (final) | **0.285** | **0.847** | **154 s** |

**Engineering decisions**
- **One shared pipeline:** the same split, imputer, scaler and feature code for every model, so the comparison is fair.
- **Log target:** trained on `log1p(duration)` so RMSE equals RMSLE and long trips don't dominate the loss.
- **Tuned with GridSearchCV + early stopping**; CatBoost wins on all four metrics.
- **Published the cleaned dataset on Kaggle** (1.45M rows × 42 columns) so the team trains from one source.

`pandas` `scikit-learn` `XGBoost` `LightGBM` `CatBoost` `GridSearchCV`

### 2. [Barça Data Project: xG and a G+A Prediction Model](https://github.com/AdhamEl-Anany/barcelona-squad-analysis) · [Live dashboards](https://adhamel-anany.github.io/barcelona-squad-analysis/)
Started as a squad comparison for FC Barcelona and grew into a pipeline over **7 European leagues** and **132 clubs**, with shot-level expected goals (xG) and a model that predicts a player's **next-season goals + assists per 90**.

| Model (5-fold CV) | MAE | R² |
|---|---|---|
| Baseline: repeat last season | 0.118 | 0.42 |
| Baseline: last season's npxG + xA | 0.105 | 0.53 |
| **Ridge regression** (final) | **0.096** | **0.63** |

**Results**
- **19% lower error** than assuming a player repeats last season; shot volume is the strongest predictor.
- **Calibrated:** the 80% prediction intervals contain 80% of actual outcomes.
- **Back-tested scouting score:** the top 40 "undervalued" players improved next season (+0.11 G+A/90, 29 of 40 improved), while the top 40 by current G+A fell (−0.23).
- Linked Understat and FBref players with **99.7% match rate**; 6 interactive dashboards.

`pandas` `scikit-learn` `SciPy` `Matplotlib` `Seaborn`

### 3. [Sarcasm Detection in News Headlines](https://github.com/AdhamEl-Anany/Sarcasm-Detection) · [Live demo](https://adhamel-anany.github.io/Sarcasm-Detection/)
Binary text classification on 28.5k news headlines (The Onion vs HuffPost). Fine-tuned and benchmarked 6 transformers against a classical baseline, then served the models through an API and a real-time web app.

| Model | Test F1 | Size | CPU latency |
|---|---|---|---|
| TF-IDF + Logistic Regression (baseline) | 0.772 | 0.7 MB | 0.05 ms |
| **RoBERTa-base** (best accuracy) | **0.934** | 503 MB | 20.7 ms |
| **ALBERT-base-v2** (best size / accuracy trade-off) | 0.922 | 49 MB | 24.3 ms |
| **ELECTRA-small + INT8** (fastest transformer on CPU) | 0.900 | 25 MB | 3.3 ms |

**Engineering decisions**
- **Fair comparison:** every model gets the same stratified 80/10/10 split, the same training budget (lr 2e-5, 3 epochs, batch 32, seed 42), and the best epoch is chosen on validation F1. The test set is used only once.
- **Kept stopwords for transformers:** words like *not*, *why* and *just* often carry the sarcasm. Stopwords are removed only for the TF-IDF baseline.
- **Measured size and latency, not just F1:** BERT, DeBERTa, DistilBERT and ALBERT all land within 0.5 F1 points (run-to-run noise), so size and speed decide. ALBERT matches them at 10x smaller than RoBERTa.
- **Dynamic INT8 quantization** on ELECTRA-small halved the model size (-53%) for only -0.25 F1.

`PyTorch` `Hugging Face Transformers` `scikit-learn` `FastAPI` `Docker`

### 4. [Employee Turnover Analysis](https://github.com/AdhamEl-Anany/Employee-Turnover-Analysis) · [Open in Colab](https://colab.research.google.com/github/AdhamEl-Anany/Employee-Turnover-Analysis/blob/main/notebooks/Employee_Turnover_Analysis.ipynb)
Team project on the IBM HR Attrition dataset (1,470 employees, 16.1% left): find what makes employees leave and turn it into recommendations and an attrition-risk tool.

**Results**
- **Overtime is the strongest driver:** 30.5% of overtime workers leave vs 10.4% (Chi-square p ≈ 8e-21). Overtime **and** low salary together: about 58%.
- **Leavers earn less:** confirmed with a t-test on log income (p ≈ 1.7e-14), after Shapiro-Wilk and Levene checks to choose the right test.
- **Attrition model:** feature selection reduced 41 features to 11 with test **ROC-AUC 0.81**. PCA with 9 components kept 90% of the variance and reached **ROC-AUC 0.823**.
- **K-Means on the PCA space** found 4 employee profiles, from Sales Representatives (41% attrition) to senior high earners (10%).

**Engineering decisions**
- Log-transformed skewed salary and tenure before t-tests and PCA, and standardized features so PCA is not dominated by salary.
- Compared filter, wrapper (RFE, forward selection) and regularization (Lasso, Ridge, Elastic Net) methods, then checked the final 11 features once on a test set the selection never saw.
- Reported the low silhouette score (0.17) honestly: the clusters are read as overlapping profiles, not hard groups. Correlations are reported as associations, not causes.

`pandas` `SciPy` `scikit-learn` `Seaborn` `ipywidgets`

### 5. [Invisibility Cloak](https://github.com/AdhamEl-Anany/Invisiblility-Cloak-Project)
Real-time **computer vision** effect with OpenCV: color masking (red / blue / green cloak) and background replacement from a live camera feed.

### 6. [Knight's Tour Solver](https://github.com/AdhamEl-Anany/Knight-s-tour)
Classic AI search problem: a knight visits every square of an n×n board exactly once. Backtracking for exact solutions and a **Genetic Algorithm** for larger boards.

---

## Supporting Skills: Full-Stack & Web

| Project | Description | Links |
|---|---|---|
| **NexarCart** | E-commerce platform with cart, checkout, admin & seller dashboards, multi-language | [Repo](https://github.com/AdhamEl-Anany/NexarCart-Shopping-Web) · [Live](https://adhamel-anany.github.io/NexarCart-Shopping-Web/) |
| **GOshare** | Cloud file-sharing platform on Firebase (Auth, Firestore, Storage) with subscriptions & admin panel | [Repo](https://github.com/AdhamEl-Anany/GOshare) |
| **Facebook Clone** | Social feed UI in React 19 + Vite: posts, reactions, stories | [Repo](https://github.com/AdhamEl-Anany/Facebook-Clone-Web) · [Live](https://adhamel-anany.github.io/Facebook-Clone-Web/) |
| **ATS CV Maker** | ATS-friendly resume builder with live preview & PDF export | [Repo](https://github.com/AdhamEl-Anany/ATS-CV-Maker) · [Live](https://adhamel-anany.github.io/ATS-CV-Maker/) |
| **Admin Dashboard** | Analytics dashboard with charts, users & billing pages | [Repo](https://github.com/AdhamEl-Anany/Admin-Dashboard-Web) · [Live](https://adhamel-anany.github.io/Admin-Dashboard-Web/) |
| **Problem Solving Roadmap** | Competitive-programming learning roadmap | [Repo](https://github.com/AdhamEl-Anany/Problem-Solving-Roadmap) · [Live](https://adhamel-anany.github.io/Problem-Solving-Roadmap/) |

<details>
<summary><b>Systems, algorithms & games</b></summary>

- [Round Robin CPU Scheduler](https://github.com/AdhamEl-Anany/Round-Robin-Algorithm): OS scheduling simulation with Gantt chart (Python)
- [University System, Linux Permissions](https://github.com/AdhamEl-Anany/University-system-Linux-Permissions): role-based access control with Linux users, groups and permissions
- [Inventory Management System](https://github.com/AdhamEl-Anany/Inventory-management-system): Java OOP project
- [Image Editor](https://github.com/AdhamEl-Anany/image-editor): Python + PySimpleGUI + Pillow
- [Sky Runner](https://github.com/AdhamEl-Anany/Sky-Runner-game) and [Tota](https://github.com/AdhamEl-Anany/Tota-game): 2D games in Pygame
- [Web Image Editor](https://github.com/AdhamEl-Anany/Web-Image-Editor), [Creative To-Do](https://github.com/AdhamEl-Anany/Creative-ToDo-List), [Electricity System](https://github.com/AdhamEl-Anany/Electricity-System-Web), [Network Status Checker](https://github.com/AdhamEl-Anany/Network-Status-Checker), [Tic-Tac-Toe](https://github.com/AdhamEl-Anany/Tic-Tac-Toe-Game)

</details>

---

## Tech Stack

**AI / ML & Data**
<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/Hugging%20Face-FFD21E?style=flat-square&logo=huggingface&logoColor=black" />
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/XGBoost-189FDD?style=flat-square&logoColor=white" />
  <img src="https://img.shields.io/badge/CatBoost-FFCC00?style=flat-square&logoColor=black" />
  <img src="https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white" />
  <img src="https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white" />
  <img src="https://img.shields.io/badge/SciPy-8CAAE6?style=flat-square&logo=scipy&logoColor=white" />
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white" />
  <img src="https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white" />
  <img src="https://img.shields.io/badge/Google%20Colab-F9AB00?style=flat-square&logo=googlecolab&logoColor=white" />
</p>

**Backend, Web & Deployment**
<p>
  <img src="https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white" />
  <img src="https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white" />
  <img src="https://img.shields.io/badge/JavaScript-F7DF1E?style=flat-square&logo=javascript&logoColor=black" />
  <img src="https://img.shields.io/badge/TypeScript-3178C6?style=flat-square&logo=typescript&logoColor=white" />
  <img src="https://img.shields.io/badge/React-20232A?style=flat-square&logo=react&logoColor=61DAFB" />
  <img src="https://img.shields.io/badge/Vite-646CFF?style=flat-square&logo=vite&logoColor=white" />
  <img src="https://img.shields.io/badge/HTML5-E34F26?style=flat-square&logo=html5&logoColor=white" />
  <img src="https://img.shields.io/badge/CSS3-1572B6?style=flat-square&logo=css3&logoColor=white" />
  <img src="https://img.shields.io/badge/Firebase-FFCA28?style=flat-square&logo=firebase&logoColor=black" />
  <img src="https://img.shields.io/badge/Netlify-00C7B7?style=flat-square&logo=netlify&logoColor=white" />
  <img src="https://img.shields.io/badge/Cloudflare-F38020?style=flat-square&logo=cloudflare&logoColor=white" />
</p>

**Languages, Databases & Tools**
<p>
  <img src="https://img.shields.io/badge/C-A8B9CC?style=flat-square&logo=c&logoColor=black" />
  <img src="https://img.shields.io/badge/Java-ED8B00?style=flat-square&logo=openjdk&logoColor=white" />
  <img src="https://img.shields.io/badge/SQL-4479A1?style=flat-square&logo=mysql&logoColor=white" />
  <img src="https://img.shields.io/badge/Oracle%20PL%2FSQL-F80000?style=flat-square&logo=oracle&logoColor=white" />
  <img src="https://img.shields.io/badge/Linux-FCC624?style=flat-square&logo=linux&logoColor=black" />
  <img src="https://img.shields.io/badge/Git-F05032?style=flat-square&logo=git&logoColor=white" />
</p>

---

## Currently learning

- **AI Agents**: tool use, RAG, multi-agent workflows
- Deep learning & NLP with Transformers
- MLOps: serving and deploying models (FastAPI, Docker)

---

## GitHub Stats

<p align="center">
  <img src="https://github-profile-summary-cards.vercel.app/api/cards/stats?username=AdhamEl-Anany&theme=github_dark" height="180" />
  <img src="https://github-profile-summary-cards.vercel.app/api/cards/repos-per-language?username=AdhamEl-Anany&theme=github_dark" height="180" />
</p>
<p align="center">
  <img src="https://streak-stats.demolab.com?user=AdhamEl-Anany&theme=github-dark-blue&hide_border=true" height="180" />
</p>

---

<p align="center">
  Reach me on <a href="https://www.linkedin.com/in/adham-hany-93878933a">LinkedIn</a> · Learn with me on <a href="https://adham-hany.com/ar">my platform</a>
</p>
