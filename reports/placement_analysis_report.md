# College Placement Data Analysis Report

## 1. Overall Placement & Salary Summary
- **Total Students:** 500
- **Placed Students:** 303
- **Unplaced Students:** 197
- **Overall Placement Rate:** 60.6%
- **Average Package (Placed Only):** 6.81 LPA
- **Median Package (Placed Only):** 5.69 LPA
- **Highest Package (Placed Only):** 21.6 LPA
- **Lowest Package (Placed Only):** 4.2 LPA
- **Unique Recruiting Companies:** 10

## 2. Data Cleaning Audit
- Initial rows loaded: 500
- Duplicates removed: 0
- Invalid rows dropped: 0
- Missing fields normalized/filled: 0
- Final clean rows: 500

## 3. Department-wise Placement Summary
| Department | Total_Students | Placed_Students | Unplaced_Students | Placement_Percentage | Avg_Package_LPA | Max_Package_LPA |
| --- | --- | --- | --- | --- | --- | --- |
| ISE | 98 | 70 | 28 | 71.43 | 6.79 | 21.6 |
| ECE | 80 | 50 | 30 | 62.5 | 6.4 | 20.2 |
| AIML | 111 | 67 | 44 | 60.36 | 6.67 | 18.84 |
| CSE | 136 | 81 | 55 | 59.56 | 7.42 | 20.96 |
| ME | 75 | 35 | 40 | 46.67 | 6.28 | 19.33 |

## 4. CGPA Category Analysis
| CGPA_Category | Total_Students | Placed_Students | Placement_Percentage | Avg_Package_LPA |
| --- | --- | --- | --- | --- |
| Excellent | 37 | 33 | 89.19 | 6.72 |
| Very Good | 117 | 99 | 84.62 | 7.03 |
| Good | 208 | 133 | 63.94 | 7.02 |
| Average | 110 | 33 | 30.0 | 5.68 |
| Below Average | 28 | 5 | 17.86 | 4.75 |

## 5. Internship vs Placement Analysis
| Internship | Total_Students | Placed_Students | Placement_Percentage | Avg_Package_LPA |
| --- | --- | --- | --- | --- |
| Yes | 302 | 226 | 74.83 | 6.81 |
| No | 198 | 77 | 38.89 | 6.79 |

## 6. Top Technical Skills Analysis
| Skill | Total_Students | Placed_Students | Placement_Rate | Avg_Package_LPA |
| --- | --- | --- | --- | --- |
| Python | 267 | 166 | 62.17 | 6.73 |
| SQL | 261 | 163 | 62.45 | 6.75 |
| Data Science | 220 | 140 | 63.64 | 6.67 |
| Java | 210 | 137 | 65.24 | 6.93 |
| Machine Learning | 200 | 133 | 66.5 | 6.92 |
| HTML | 194 | 124 | 63.92 | 6.53 |
| C++ | 214 | 123 | 57.48 | 7.05 |
| JavaScript | 156 | 100 | 64.1 | 6.95 |
| CSS | 143 | 86 | 60.14 | 6.72 |

## 7. Top Recruiting Companies
| Company | Students_Hired | Avg_Package_LPA | Highest_Package_LPA | Lowest_Package_LPA |
| --- | --- | --- | --- | --- |
| Infosys | 54 | 5.19 | 6.1 | 4.2 |
| TCS | 51 | 5.47 | 6.46 | 4.33 |
| Accenture | 47 | 6.78 | 7.85 | 5.3 |
| Wipro | 46 | 5.04 | 5.71 | 4.26 |
| Capgemini | 41 | 6.04 | 7.03 | 5.03 |
| Deloitte | 17 | 8.52 | 9.51 | 7.93 |
| Cognizant | 17 | 5.56 | 6.41 | 4.75 |
| Microsoft | 12 | 19.7 | 21.6 | 18.6 |
| Amazon | 9 | 17.33 | 19.34 | 16.06 |
| Bosch | 9 | 8.15 | 8.64 | 7.37 |

## 8. Batch-wise Placement Summary
| Batch | Total_Students | Placed_Students | Unplaced_Students | Placement_Percentage | Avg_Package_LPA |
| --- | --- | --- | --- | --- | --- |
| 2025 | 116 | 66 | 50 | 56.9 | 6.68 |
| 2026 | 127 | 86 | 41 | 67.72 | 6.38 |
| 2027 | 145 | 89 | 56 | 61.38 | 6.53 |
| 2028 | 112 | 62 | 50 | 55.36 | 7.93 |

## 9. Machine Learning Model Comparison (Pre-Placement Features Only)
| Model | Accuracy (%) | Precision (%) | Recall (%) | F1 Score (%) |
| --- | --- | --- | --- | --- |
| Logistic Regression | 72.0 | 77.05 | 77.05 | 77.05 |
| Decision Tree | 68.0 | 75.44 | 70.49 | 72.88 |
