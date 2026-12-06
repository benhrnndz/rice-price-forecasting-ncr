# ACM Paper Workflow (Word / Google Docs)

Because `.docx` files are binary and create merge conflicts on Git, draft the manuscript collaboratively in Google Docs / Word Online using the official **ACM Conference Paper Template (Review Submission Format)**, and commit milestone `.docx` and final `.pdf` snapshots into `paper/exports/`.

- **ACM Submission Template:** https://www.acm.org/publications/authors/submissions
- **Working Google Doc:** https://docs.google.com/document/d/1OPgOwrjoWmuvlb0Umn7iQo-lxepV0gC8jm0VE3mMSOE/edit?tab=t.t571y66m1ci

## Paper Checklist (Lead: Myrson)

- [ ] Formatted in ACM Review Submission Word template, **<= 15 pages total** (including abstract, figures, tables, references).
- [ ] **Abstract** (written last): 150–200 words (problem, data, models, best numeric result, takeaway).
- [ ] **ACM CCS Concepts** + **4–6 Keywords**.
- [ ] **I. Introduction:** Background, Problem, 1 General + 3–4 Specific Objectives with measurable success criteria, Scope & Delimitations (including EO 39, EO 62, 2025–2026 policy breaks), Significance.
- [ ] **II. Review of Related Literature:** **>= 15 peer-reviewed scholarly studies (2022–2026)** grouped by **theme** (not by author), ending with gap & model/metric justification.
- [ ] **III. Methodology:** CRISP-DM pipeline figure, Data Understanding, Data Preparation, Modeling + hyperparameter tuning table, Tools/versions/seeds + platform justification, Evaluation Design, Ethical Considerations + **explicit AI tool disclosure**.
- [ ] **IV. Results and Discussion:** 1-sentence opening finding per subsection, baseline & 5-variant ablation tables with fold/seed spread, error/residual analysis, hyperparameter & post-EO 39 sensitivity, literature comparison, business criteria check, limitations.
- [ ] **V. Conclusion and Recommendations:** 1-sentence answer per objective, Deployment & Monitoring plan (retraining, drift checks, owners), 2–3 future research directions (**no new results or new sources**).
- [ ] **VI. References:** Strict **APA 7th Edition**, 1-to-1 match with in-text citations.
