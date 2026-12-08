# Model card: early dropout-risk flag after semester 1

A one-page summary of the final model for the Head of Student Success and the analyst who would maintain it.
The same card is Appendix I of the report. Every number comes from `outputs/results.json` or the tables named below.

| Item | Details |
|---|---|
| Model | Tuned `HistGradientBoostingClassifier` (scikit-learn 1.9.1) with a decision threshold tuned for F2; settings frozen in `outputs/final_model_settings.json` before the test set was opened |
| Intended use | Rank students after semester 1 so advisers contact the highest-risk students first - a prioritisation aid, never an automatic decision |
| Intended users | Student-support / retention advisers; maintained by an institutional data analyst |
| Not intended for | Admissions, funding, disciplinary or progression decisions; judging an individual student without adviser review |
| Inputs | 28 columns known at the end of semester 1: enrolment, socio-economic, admission and macro-economic data plus six semester-1 measures (see `docs/data_dictionary.md`) |
| Excluded inputs | Semester-2 results (not yet known at the decision point) and fee/debtor status (recording time undocumented; would add about 0.04 AP if confirmed as available - `outputs/tables/E5_ablation.csv`) |
| Output | A risk score (0-1) and a flag at threshold 0.166, or 0.5 when adviser capacity covers about one third of the cohort |
| Training data | 3,539 students from one Portuguese polytechnic, enrolled 2008/09-2018/19 (Realinho *et al.*, 2021) |
| Evaluation | Model selection and threshold tuning by repeated stratified 5×3 CV on training data only; the 885 held-out test students were first used for the final evaluation, then for post-hoc analysis that changed nothing (`outputs/logs/test_set_access.log`) |
| Test performance | AP 0.814 (95% CI 0.771-0.850); ROC-AUC 0.882; recall 0.930; precision 0.492; F2 0.789 (`outputs/tables/E8_test_results.csv`) |
| Known failure modes | Misses dropouts who are passing their units (20 of 284); flags many slow-progressing *Enrolled* students (115 of 159) |
| Subgroup checks | Recall 68.4% for scholarship holders (n = 19) versus 94.7% for others; 87.9% for under-21s versus 96.0% for 21+ (`outputs/tables/E9_subgroup_recall.csv`) |
| Calibration | Scores over-state risk in the upper deciles; recalibrate before reading them as probabilities (`outputs/figures/S14_roc_calibration.png`) |
| Data protection | Uses personal and sensitive student data; deployment should follow the university's data-protection impact assessment and be explained to students |
| Monitoring | Re-check recall by subgroup and AP for each intake; retrain on local records before use in a UK university |

## How the support team would use it

1. After semester-1 results are published, score every continuing student and sort by risk.
2. If adviser capacity covers about a third of the cohort, contact students above 0.5 (about 74% of eventual dropouts caught, 72% precision); with more capacity use 0.17 (about 93% caught) - see `outputs/tables/S4_threshold_tradeoff.csv`.
3. Treat a flag as a reason for a supportive conversation, and combine it with referrals from tutors and wellbeing services, which can find the dropouts the model misses.
4. Review recall for scholarship holders, mature students and each programme at the end of every year.
