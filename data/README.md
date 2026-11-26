# Dataset

The labeled input corresponds to the Analytics Vidhya DataHack Loan Prediction practice problem. The organizer identifies the training file as `train_u6lujuX_CVtuZ9i.csv`. Download the labeled training file through the challenge and save it locally as `data/raw/loan_data.csv`. The organizer also published a direct training-file URL. [Challenge](https://www.analyticsvidhya.com/datahack/contest/practice-problem-loan-prediction-iii/) · [Training-file reference](https://www.analyticsvidhya.com/back-channel/download-pdf.php?pid=33170) · [Direct CSV](https://datahack-prod.s3.ap-south-1.amazonaws.com/train_file/train_u6lujuX_CVtuZ9i.csv)

The benchmark used the local snapshot with SHA-256 `8c2cc67a13279ec746b15f76f14e8503154274ef7f221d2437033b4407c80ca8`. Check your copy with `shasum -a 256 data/raw/loan_data.csv`. The training manifest records the hash of the exact input. The provider file could not be retrieved for a byte comparison during the audit. Redistribution terms for the CSV are unverified, so the raw directory's CSVs are ignored by Git. The repository's MIT license covers the project software.

The snapshot contains 614 applications, 422 approvals and 192 rejections. It has 11 candidate predictors, a unique application identifier, and a binary target. The publisher documents loan term in months and loan amount in thousands. Currency and income reporting period are unspecified. [Publisher data dictionary](https://www.analyticsvidhya.com/back-channel/download-pdf.php?pid=22387)

| Column | Meaning or observed values | Missing |
| --- | --- | ---: |
| `Loan_ID` | Application identifier, excluded from model inputs | 0 |
| `Gender` | `Female`, `Male` | 13 |
| `Married` | `No`, `Yes` | 3 |
| `Dependents` | `0`, `1`, `2`, `3+` | 15 |
| `Education` | `Graduate`, `Not Graduate` | 0 |
| `Self_Employed` | `No`, `Yes` | 32 |
| `ApplicantIncome` | Applicant income in source units | 0 |
| `CoapplicantIncome` | Co-applicant income in source units | 0 |
| `LoanAmount` | Loan amount in thousands of unspecified currency | 22 |
| `Loan_Amount_Term` | Loan term in months | 14 |
| `Credit_History` | Credit-history guideline indicator, `0` or `1` | 50 |
| `Property_Area` | `Rural`, `Semiurban`, `Urban` | 0 |
| `Loan_Status` | Recorded approval (`Y`) or rejection (`N`) | 0 |

The available fields provide no repayment outcomes or verified observation times. The sample's collection period, population, and decision policy are undocumented in the sources reviewed here.
