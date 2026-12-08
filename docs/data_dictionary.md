# Data dictionary

All 37 columns of `data/raw/data.csv` (UCI dataset 697), the short name used in the code, the type, **when the value is
known** and whether the main model may use it. The main model only uses information available at the end of the
first semester (feature set `sem1` in `src/features.py`). Meanings follow the UCI variable table and Realinho *et al.* (2022).
This file is generated from `outputs/tables/data_dictionary.csv` (written by `src/data_utils.py`).

| # | Original column | Name in code | Type | Known at | Used by main model | Meaning |
|---|---|---|---|---|---|---|
| 1 | Marital status | `marital_status` | nominal (6 codes) | enrolment | yes | Marital status |
| 2 | Application mode | `application_mode` | nominal (18 codes) | enrolment | yes | Route of application/admission |
| 3 | Application order | `application_order` | ordinal 0-9 | enrolment | yes | Preference rank of this course (0 = first choice) |
| 4 | Course | `course` | nominal (17 codes) | enrolment | yes | Degree programme |
| 5 | Daytime/evening attendance | `daytime_attendance` | binary | enrolment | yes | 1 = daytime, 0 = evening |
| 6 | Previous qualification | `prev_qualification` | nominal (17 codes) | enrolment | yes | Highest qualification before enrolling |
| 7 | Previous qualification (grade) | `prev_qualification_grade` | numeric 0-200 | enrolment | yes | Grade of previous qualification |
| 8 | Nacionality | `nationality` | nominal (21 codes) | enrolment | yes | Nationality |
| 9 | Mother's qualification | `mother_qualification` | nominal (29 codes) | enrolment | yes | Mother's education level |
| 10 | Father's qualification | `father_qualification` | nominal (34 codes) | enrolment | yes | Father's education level |
| 11 | Mother's occupation | `mother_occupation` | nominal (32 codes) | enrolment | yes | Mother's occupation group |
| 12 | Father's occupation | `father_occupation` | nominal (46 codes) | enrolment | yes | Father's occupation group |
| 13 | Admission grade | `admission_grade` | numeric 0-200 | enrolment | yes | Admission score |
| 14 | Displaced | `displaced` | binary | enrolment | yes | Studies away from home area |
| 15 | Educational special needs | `special_needs` | binary | enrolment | yes | Has special educational needs |
| 16 | Debtor | `debtor` | binary | undocumented | no - recording time undocumented (tested in E5) | Owes money to the institution |
| 17 | Tuition fees up to date | `tuition_up_to_date` | binary | undocumented | no - recording time undocumented (tested in E5) | Tuition payments up to date |
| 18 | Gender | `gender` | binary | enrolment | yes | 1 = male, 0 = female |
| 19 | Scholarship holder | `scholarship` | binary | enrolment | yes | Holds a scholarship |
| 20 | Age at enrollment | `age_at_enrollment` | numeric (years) | enrolment | yes | Age when enrolling |
| 21 | International | `international` | binary | enrolment | yes | International student |
| 22 | Curricular units 1st sem (credited) | `sem1_credited` | count | end of semester 1 | yes | Units credited from prior study |
| 23 | Curricular units 1st sem (enrolled) | `sem1_enrolled` | count | end of semester 1 | yes | Units enrolled |
| 24 | Curricular units 1st sem (evaluations) | `sem1_evaluations` | count | end of semester 1 | yes | Assessments attempted |
| 25 | Curricular units 1st sem (approved) | `sem1_approved` | count | end of semester 1 | yes | Units passed |
| 26 | Curricular units 1st sem (grade) | `sem1_grade` | numeric 0-20 | end of semester 1 | yes | Average grade of passed units |
| 27 | Curricular units 1st sem (without evaluations) | `sem1_no_eval` | count | end of semester 1 | yes | Units with no assessment |
| 28 | Curricular units 2nd sem (credited) | `sem2_credited` | count | end of semester 2 | no - known only after semester 2 (tested in E5) | Units credited |
| 29 | Curricular units 2nd sem (enrolled) | `sem2_enrolled` | count | end of semester 2 | no - known only after semester 2 (tested in E5) | Units enrolled |
| 30 | Curricular units 2nd sem (evaluations) | `sem2_evaluations` | count | end of semester 2 | no - known only after semester 2 (tested in E5) | Assessments attempted |
| 31 | Curricular units 2nd sem (approved) | `sem2_approved` | count | end of semester 2 | no - known only after semester 2 (tested in E5) | Units passed |
| 32 | Curricular units 2nd sem (grade) | `sem2_grade` | numeric 0-20 | end of semester 2 | no - known only after semester 2 (tested in E5) | Average grade of passed units |
| 33 | Curricular units 2nd sem (without evaluations) | `sem2_no_eval` | count | end of semester 2 | no - known only after semester 2 (tested in E5) | Units with no assessment |
| 34 | Unemployment rate | `unemployment_rate` | numeric (%) | enrolment year | yes | National unemployment rate |
| 35 | Inflation rate | `inflation_rate` | numeric (%) | enrolment year | yes | National inflation rate |
| 36 | GDP | `gdp` | numeric (growth %) | enrolment year | yes | National GDP growth |
| 37 | Target | `target` | nominal (3 classes) | end of normal course length | target (outcome) | Dropout / Enrolled / Graduate |

Notes
- `Daytime/evening attendance` has a hidden tab character at the end of its name in the raw file, and `Nacionality` is misspelt; both are renamed by an explicit mapping with an assertion (`rename_columns`).
- A semester-1 grade of 0 occurs exactly when no unit was passed (718 students); it is recoded as missing plus an indicator inside the pipeline, not in the raw file.
- The binary target used in the project is `dropout` = 1 for *Dropout*, 0 for *Graduate* or still *Enrolled*.
