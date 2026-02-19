Welcome to the CSE_5140_Team 2 wiki!
<div style="border-top: 8px solid black; margin: 20px 0;"></div>

# 🧠 CSE 5140 Team 2 Project 

## 🧠 Introduction 

<div style="border-top: 8px solid black; margin: 20px 0;"></div>

Project focuses on following concepts:  

1.  Core hands-on project for CSE 5140 involving large-team collaboration.

2.  Design, implement, and rigorously compare Neural Networks, Evolutionary Algorithms, and Fuzzy Systems on a real-world dataset.

3.  Focus on practical challenges, evaluating trade-offs (accuracy, cost, interpretability), culminating in a demo, report, and presentation.

---

This hands-on team project for CSE 5140 involves designing, implementing, and comparing Neural Networks, Evolutionary Algorithms, and Fuzzy Systems using a real-world dataset. Students evaluate performance trade-offs, address practical challenges, and present their findings through a live demonstration, final report, and team presentation.

---

### Why Learn This?

🔍 **Learning Neural Networks, Evolutionary Algorithms, and Fuzzy Systems enables performance comparison, understanding trade-offs in accuracy, speed, adaptability, robustness, and interpretability across real-world problem-solving scenarios.

⚙️ **Hands-On Practice**: Through team-based implementation, experimentation, performance evaluation, comparison of real world data sets.

🎯 **Learning Opportunities**:Learning Neural Networks, Evolutionary Algorithms, and Fuzzy Systems offers opportunities to develop advanced problem-solving skills, understand intelligent system design, and evaluate performance trade-offs in complex, real-world applications

---

### What You'll Need:
- Basic knowledge of Python 🐍 (optional but helpful)  
- A working Jupyter Notebook environment 📒  
- Curiosity to learn something new! 🌟


## 📘 Project Tech Details FAQ

A companion document titled **“Project Tech Details FAQ”** is provided to clarify technical, methodological, fairness, and evaluation-related details of this project.

The FAQ is considered part of the official project specification. In cases of ambiguity, students are expected to follow the guidance provided in the FAQ or explicitly justify any deviations in their final report.

👉 **Read the full FAQ here:**  
[Project Tech Details FAQ](Project-Tech-Details-FAQ)

---

<table style="width: 100%;">
<tr>
<td style="vertical-align: top; text-align: left; width: 50%; font-size: 18px;">

## Table of Contents

1. [🧠 Step 1.0: Project Overview & Objective](#10-project-overview--objective)
2. [📅 Step 2.0: Project Timeline & Key Dates](#20-project-timeline--key-dates)
3. [👥 Step 3.0: Team Structure & Roles](#30-team-structure--roles)
4. [🖥️ Step 4.0: Technologies & Infrastructure](#40-technologies--infrastructure)
5. [🗄️ Step 5.0: Datasets](#50-datasets)
6. [📝 Step 6.0: Phase Specifications & Evaluation Rubric](#60-phase-specifications--evaluation-rubric)
7. [✂️ Step 7.0: Final Deliverables (What You Turn In)](#70-final-deliverables-what-you-turn-in)
8. [📊 Step 8.0: Grading Breakdown](#80-grading-breakdown)
9. [⚙️ Step 9.0: Project Management Requirements](#90-project-management-requirements)

</td>
<td style="text-align: center; width: 50%; font-size: 18px;">
### Project Steps
<img src="https://github.com/Lettie-a-code/CSE4005-PA/blob/main/projectSteps.png"  alt="Project Steps" width="400">
</td>
</tr>
</table>
<a id="1"></a>
<div style="border-top: 8px solid black; margin: 20px 0;"></div>

# 🧠 1.0 Project Overview & Objective
<div style="border-top: 8px solid black; margin: 20px 0;"></div>

This is the core, hands-on component of **CSE 5140**. You will work in a large team to design, implement, and rigorously compare the three main pillars of **Computational Intelligence**:

- **Neural Networks (NN)**
- **Evolutionary Algorithms (EA)**
- **Fuzzy Systems (FS)**

These methods will be applied to a real-world dataset.

The goal is to move beyond theory by addressing:

- Implementation challenges  
- Performance evaluation  
- Practical trade-offs between **accuracy**, **computational cost**, and **model interpretability**

The project culminates in:

- 🎯 A live demonstration  
- 📄 A comprehensive final report  
- 🎤 A team presentation  

# 📅 2.0 Project Timeline & Key Dates

All major deliverables are due at **11:59 PM** on the specified Friday.

---

| Phase        | Topic                                                   | Deliverable Due Date                  |
|-------------|----------------------------------------------------------|---------------------------------------|
| **Phase 1** | Neural Networks (NN) Implementation & Report           | **Friday, February 27, 2026**        |
| **Phase 2** | Evolutionary Algorithms (EA) Implementation & Report   | **Friday, March 27, 2026**           |
| **Phase 3** | Fuzzy Systems (FS) Implementation & Report             | **Friday, April 24, 2026**           |
| **Final Phase** | Integrated Comparison Report & Presentation Materials | **Friday, May 1, 2026**              |
| **In-Class** | Final Team Presentation & Live Demo                    | **Week of May 5 – May 7, 2026**      |


# 👥 3.0 Team Structure & Ro

-The class is divided into two large project teams: **Team 1(Groups 1-3)** and **Team 2 (Groups 4-6)**.  
- To streamline collaboration and align with industry practice, all technical members will hold one of three primary engineering titles. 
- Each title encompasses specialized sub-roles that define your core responsibilities.

---
## 3.1 Engineering Title Structure

| Engineering Title | Number of Students | Sub-Role Specialization & Primary Duties |
|------------------|-------------------|------------------------------------------|
| **AI Engineer** | 1–5 per team | **Specializes in core algorithm implementation.**<br><br>• **NN Specialist:** Implements & tunes neural network architectures.<br>• **EA Specialist:** Develops evolutionary algorithms for optimization.<br>• **FS Specialist:** Builds fuzzy inference systems & rule bases.<br>• **Integration Lead:** Ensures components work together; owns the main pipeline. |
| **Data Engineer** | 1–5 per team | **Specializes in data, evaluation, and infrastructure.**<br><br>• **Data Analyst:** Performs EDA, feature engineering, and creates clean data splits.<br>• **MLOps Engineer:** Manages NRP JupyterHub environments, experiment reproducibility, and execution consistency.<br>• **Evaluation Specialist:** Designs metrics, runs statistical comparisons, and validates results.<br>• **Systems Coordinator:** Maintains GitHub repo, CI/CD checks, and project automation. |
| **Support Engineer** | 1–5 per team | **Specializes in project assistance and augmentation.**<br><br>• **Research Assistant:** Helps AI/Data Engineers with literature review, debugging, and prototyping.<br>• **Documentation Lead:** Maintains master Jupyter notebooks and drafts the final report.<br>• **Visualization & Presentation Specialist:** Creates charts, diagrams, and assists the Project Manager in preparing presentation slides and demo assets.<br>• **QA Tester:** Designs and runs incremental tests for each phase. |


**Note:** The exact distribution (e.g., 4 AI, 5 Data, 5 Support) will be finalized based on final team size. All engineers are expected to collaborate across specializations. **Students are strongly encouraged to engage with at least one major task outside their primary specialty during the semester to broaden their CI skill-set.**

---

## 3.2 Project Leadership Role
**Project Manager (1 per team)**

-**Primary:** Facilitates all team communication, maintains the master project timeline, and serves as the main point of contact for the instructor.
-**Presentation & Demo Leadership:** The PM is directly responsible for delivering the weekly progress updates to the instructor and leading the final team presentation and live demonstration. They will coordinate with Support Engineers (Visualization Specialist, Documentation Lead) to prepare these materials. 
- **Owns** Meeting schedules, progress tracking, weekly update delivery, final presentation/demo, and performance evaluations
---
** Role Assignment:**Specific title and sub-role assignments for each student will be announced by the project manager, taking individual strengths and preferences into account where possible.

# 🖥️ 4.0 Technologies & Infrastructure

You are required to use the following stack, as covered in the prerequisites:

- **Development**
  - Python
  - Jupyter Notebook

- **Version Control & Collaboration**
  - GitHub – team repository supplied by the instructor

- **Reproducibility & Deployment**
  - All project phases must be implemented and executed using:
    - **NRP JupyterHub**
    - **NRP Stack PyTorch2 environment**

  - To ensure fairness and reproducibility:
    - **Final experiments, comparative runs, and all reported results must be executed on NRP.**
    - **All teams will use the same NRP compute configuration (GPU, CPU, RAM), pre-selected and managed by the instructor.**
    - **Jupyter notebooks** must execute end-to-end without manual intervention (e.g., no interactive tuning during final runs).

  **Docker is not required and will not be used for this project.**

- **High-Performance Execution**
  - [NRP.ai](https://nrp.ai) (National Research Platform)

- **AI Assistance**
  - CSUSB ChatGPT Edu (for coding help, research, writing, and brainstorming)

- **Restrictions**
  - Students may not request additional compute resources or alternative NRP images without explicit instructor approval.

---

## Infrastructure Rules

- Each student has an individual [NRP.ai](https://nrp.ai) account under the instructor’s namespace.

- Final experiments and comparative runs must be executed on **NRP.ai** to ensure a fair and consistent computational environment.
  - Local prototyping is permitted.
  - Final reported results must come from NRP.

- Use your team’s GitHub repository for all code, notebooks, and documentation.


---

## 🚀 High-Performance Execution
- **NRP.ai** (National Research Platform)

---

## 🤖 AI Assistance
- **CSUSB ChatGPT Edu** (for coding help, research, writing, and brainstorming)

-**AI Assistance:** CSUSB ChatGPT Edu (for coding help, research, writing, and brainstorming)

# Infrastructure Rules

- Each student has an individual **NRP.ai account** under the instructor’s namespace.
- Final experiments and comparative runs **must be executed on NRP** to ensure a fair and consistent computational environment.
- Local prototyping is permitted, but final results must come from NRP.
- Use your team’s **GitHub repository** for all code, notebooks, and documentation.




---

## 🔄 Version Control & Collaboration
- **GitHub** – A team repository supplied by the instructor

---

## 🔁 Reproducibility & Deploy

All project phases must be implemented and executed using:

- **NRP JupyterHub**
- **NRP Stack PyTorch2 environment**

### To Ensure Fairness and Reproducibility

- Final experiments, comparative runs, and all reported results **must be executed on NRP**.
- **All teams will use the same NRP compute configuration (GPU, CPU, and RAM) pre-selected and managed by the instructor.**
- **Jupyter notebooks must execute **end-to-end without manual intervention** (no interactive tuning during final runs).
- **Docker is not required and will not be used** for this project.
-**High-Performance Execution****NRP.ai** (National Research Platform)
-**Students may not request additional compute resources or alternative NRP images** without explicit instructor approval.

## 🤖 AI Assistance
- **CSUSB ChatGPT Edu** (for coding help, research, writing, and brainstorming)

Students may **not** request additional compute resources or alternative NRP images without explicit instructor approval.

---

# Infrastructure Rules

- Each student has an individual **NRP.ai account** under the instructor’s namespace.
- Final experiments and comparative runs **must be executed on NRP** to ensure a fair and consistent computational environment.
- Local prototyping is permitted, but final results must come from NRP.
- Use your team's GitHub repository for all code, notebooks, documentation.

# 5.0 Datasets

To enable a meaningful "competition" and comparison, each team will analyze a distinct, real-world tabular dataset.  
No preprocessing is required; the data is provided in a clean, analysis-ready state.

---

## 📊 Team Datasets

- **Team 1 Dataset:**  
  [NYC Taxi Trip Duration](https://www.kaggle.com/c/nyc-taxi-trip-duration)  
  → Predict `trip_duration` (in seconds)

- **Team 2 Dataset:**  
  [Chicago Divvy Bike Sharing](https://divvy-tripdata.s3.amazonaws.com/index.html)  
  → Predict `tripduration` (in minutes)

---

##  **Fairness Protocol**: For a level comparison, both teams will:

1.  Use an equivalent feature set  (e.g., temporal features, distance/duration metrics)  

2.  Limit analysis to the first **1 million rows** of their respective dataset

3.  Apply the same train/validation/test split ratio (e.g., **70/15/15**).

  

# 6.0 Project Phases & Evaluation

## 6.1 Phase 1: Neural Networks (NN)

    - **Research Questions:**

        - **RQ1:** How well can a neural network model predict the target variable from this tabular data?

        - **RQ2:** Which features contribute most to the model's predictive performance?

-**Hypothesis (H1)**A properly tuned neural network will outperform a classical base line model (e.g., linear or logistic regression)

-**Completion Criteria (What You Must Deliver)**

1. A fully implemented **NN model** (e.g., using PyTorch).

2. An implemented **baseline model** (e.g., Linear Regression) for comparison.

3. Analysis of feature importance (e.g., SHAP, permutation importance, or weights).

4. Evaluation metrics:
   - RMSE  
   - MAE  
   - R²  
   - MAPE (for normalized cross-dataset comparison in the final phase)

5. Results must be reproducible from your team’s Jupyter Notebook on **NRP.ai**.

---

# 6.2 Phase 2: Evolutionary Algorithms (EA)

## Research Question

3. **RQ3:** Can evolutionary algorithms improve neural network performance through hyperparameter or feature subset optimization?

---

## Hypothesis (H2)

EA-optimized models will achieve a statistically significant improvement over the default or hand-tuned NN from Phase 1.

---

## Completion Criteria

1. Implementation of an **Evolutionary Algorithm** (e.g., Genetic Algorithm) applied to optimize:
   - NN hyperparameters
   - Feature selection (optional)

2. Visualization of fitness convergence over generations.

3. Quantified performance gain (Δ) between:
   - Baseline NN
   - EA-optimized NN

4. Execution under a fixed computational budget:
   - Defined population size
   - Defined number of generations
   - Instructor-defined cap (e.g., max 50 generations, population size 100)

---

# 6.3 Phase 3: Fuzzy Systems (FS)

## Research Question

4. **RQ4:** Can a fuzzy logic system produce competitive predictive results while offering superior interpretability?

---

## Hypothesis (H3)

Fuzzy systems will trade a marginal amount of predictive accuracy for significantly greater model interpretability and actionable insight.

---

## Completion Criteria

1. Implementation of a **Fuzzy Inference System** (e.g., using scikit-fuzzy) for prediction.

2. Documentation of the fuzzy ruleset generated or designed.

3. Evaluation of predictive performance against the NN/EA models.

4. Qualitative analysis of interpretability:
   - Clarity of rules
   - Logical transparency
   - Actionable insight

---

# 6.4 Final Phase: Integrated Comparison & Reporting

## Research Questions

5. **RQ5:** What are the practical trade-offs between accuracy, optimization cost, and interpretability for NN, EA, and FS on this problem?

   > Comparison must use normalized metrics (e.g., R², MAPE) and relative improvement over baselines — not absolute RMSE/MAE values.

6. **RQ6:** Based on the evidence, which CI approach is most suitable for this specific dataset and application context, and why?

---

## Completion Criteria

1. A side-by-side comparison table of:
   - Accuracy metrics
   - Runtime
   - Resource usage
   - Interpretability score

2. Statistical validation of performance differences:
   - Paired t-test  
   - OR bootstrap confidence intervals

3. A conclusive, evidence-based argument answering RQ5 & RQ6.

4. A professionally prepared:
   - Final report  
   - Presentation slide deck

# 7.0 Final Deliverables (What You Turn In)

By **Friday, May 1, 2026**, your team's GitHub repository must contain:

---

## Code & Reproducibility

- Well-documented Jupyter Notebooks:
  - `NN_Analysis.ipynb`
  - `EA_Optimization.ipynb`
  - `FS_Model.ipynb`
  - `Final_Comparison.ipynb`
  
  All notebooks must execute end-to-end on **NRP JupyterHub**.

- An `environment_summary.md` file documenting:
  - NRP Jupyter image used  
  - Python version  
  - Key libraries and versions (e.g., output of `pip freeze`)

- A `README.md` file with:
  - Clear instructions for launching the NRP environment  
  - Correct execution order of project notebooks  

---

## Final Written Report (PDF)

A single cohesive document (approximately **10–15 pages**) including:

- Introduction  
- Methods (NN, EA, FS)  
- Results & Comparison  
- Discussion of Trade-offs  
- Conclusion  

---

## Presentation Materials (PDF & Source)

- Final slide deck (PDF)
- Editable source version (e.g., PowerPoint or Google Slides export)
- Materials prepared for in-class presentation and live demo

---

# 8.0 Grading Breakdown

The project grade (**30% of course grade**) is distributed as follows:

---

## Grade Distribution

1. **Technical Implementation & Correctness (40%)**
   - Functional implementation of NN, EA, and FS
   - Code quality
   - Adherence to project specifications

2. **Analysis & Evaluation (30%)**
   - Depth of analysis
   - Rigor of evaluation metrics
   - Statistical comparison quality
   - Strength of conclusions

3. **Reproducibility & Documentation (20%)**
   - Completeness of final report
   - Clarity of notebooks
   - Ability to replicate results on NRP JupyterHub

4. **Teamwork & Presentation (10%)**
   - Collaboration effectiveness
   - Fulfillment of assigned roles
   - Professionalism of final presentation and demo

---

> **Important:**  
Students who do not use the required class engineering tools or fail to demonstrate expected competency (GitHub, MS Teams, NRP, CyberInfrastructure Expert Level, or Technology Expert Level) may receive up to a **50% reduction in total project points**.

---

# 9.0 Project Management Requirements

Effective management is critical to the success of this large-scale team project.

The **Project Manager (PM)** is responsible for the administrative and coordination tasks outlined below.

---

## 9.1 Initial Setup: Project Management Table

By the end of Week 1, the Project Manager must create an organizational post in the designated **Canvas Discussion topic** for their team.

The post must include a **Project Management Table** containing the following components:

---

## 1️⃣ Weekly Team Meeting Details

- Permanent Zoom link
- Explicit day and time  
  (e.g., *Every Wednesday, 12:00 PM – 1:00 PM*)

---

## 2️⃣ Project Repository

- Link to instructor-provided GitHub repository
- Repository must store:
  - Code
  - Notebooks
  - Diagrams
  - Documentation
  - Reports

---

## 3️⃣ Team Communication Channel

- Link to official Microsoft Teams channel
- Required platform for:
  - Messaging
  - Quick questions
  - File sharing

---

## 4️⃣ Weekly Progress Demo Schedule

- 10-minute update led by the Project Manager using the team’s current notebook

- **Team 1:** Tuesdays, 5:00 PM – 5:10 PM  
- **Team 2:** Thursdays, 5:00 PM – 5:10 PM  

---

## 5️⃣ Student Task Allocation Table

Must include columns for each team member:

- Student Name  
- CSUSB Email  
- Assigned Engineering Title & Sub-Role  
- GitHub Contribution Status  
- Status of Incremental Testing  
- Prerequisites Completion Status  

---

## 6️⃣ Weekly Student Progress Sheet (Private)

- Link to shared tracking sheet (Excel or Google Sheets)
- Confidential — shared only with PM and Instructor
- Updated after every official meeting

Required columns:

- Student Name  
- Assigned Role & Weekly Task(s)  
- Meeting Attendance (Present / Absent / Late)  
- Task Status (Not Started / In Progress / Blocked / Completed)  
- Contribution Summary  
- Blockers / Issues  

---

## 9.2 Weekly Responsibilities & Final Evaluation

The Project Manager must maintain all management documentation throughout the semester.

At the end of each major phase (NN, EA, FS) and before final submission, the PM must submit a performance summary categorizing students into:

1. **3 Outstanding Students**
   - Exceptional skill, effort, and collaboration

2. **3 Underperforming Students**
   - Behind on tasks
   - Poor attendance
   - Low-quality work

3. **All Remaining Students**
   - Performing adequately at expected level

Each categorization must include a clear, evidence-based justification.

---

## 9.3 Inter-Team Competition & Incentive

A formal competition exists between **Team 1 and Team 2**.

The winning team is determined by the instructor based on:

- Overall quality
- Innovation
- Final integrated results

---

### 🎯 Incentive

Every student categorized as **Outstanding** on the winning team will receive:

- **+10 bonus points** applied to their project grade

---

> Only students formally identified as **Outstanding** are eligible for the bonus.
> Students categorized as Underperforming or Adequate do not receive bonus points.


