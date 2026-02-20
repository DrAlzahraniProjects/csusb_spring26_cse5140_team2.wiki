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

All major deliverables are due at **11:59 PM on the specified Friday**.

---

| Phase        | Topic                                                   | Deliverable Due Date                  |
|-------------|----------------------------------------------------------|---------------------------------------|
| **Phase 1** | Neural Networks (NN) Implementation & Report           | **Friday, February 27, 2026**        |
| **Phase 2** | Evolutionary Algorithms (EA) Implementation & Report   | **Friday, March 27, 2026**           |
| **Phase 3** | Fuzzy Systems (FS) Implementation & Report             | **Friday, April 24, 2026**           |
| **Final Phase** | Integrated Comparison Report & Presentation Materials | **Friday, May 1, 2026**              |
| **In-Class** | Final Team Presentation & Live Demo                    | **Week of May 5 – May 7, 2026**      |


# 👥 3.0 Team Structure & Roles

-The class is divided into two large project teams: **Team 1 (Groups 1-3)** and **Team 2 (Groups 4-6)**.  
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
One critical leadership roe is filled by appointment:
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

## **6.1 Phase 1: Neural Networks (NN)** 
-**Research Questions:**
  - **RQ1:** How well can a neural network model predict the target variable from this tabular data?
  - **RQ2:** Which features contribute most to the model's predictive performance?

- **Hypothesis (H1):** A properly tuned neural network will outperform a classical baseline model (e.g., linear or logistic regression).

### **-Completion Criteria (What You Must Deliver)**

- A fully implemented **NN model** (e.g., using PyTorch).
- An implemented baseline model (e.g., Linear Regression) for comparison.
- Analysis of feature importance (e.g., SHAP, permutation importance, or weights).
- Metrics: Regression (RMSE, MAE, R²). Use R² and MAPE for normalized cross-dataset comparison in the final phase.
- Results must be reproducible from your team’s Jupyter Notebook on NRP.a
### 6.2 Phase 2: Evolutionary Algorithms (EA)

#### Research Questions

- **RQ3:** Can evolutionary algorithms improve neural network performance through hyperparameter or feature subset optimization?

#### Hypothesis (H2)

EA-optimized models will achieve a statistically significant improvement over the default or hand-tuned NN from Phase 1.

#### Completion Criteria

- Implementation of an EA (e.g., Genetic Algorithm) applied to optimize your Phase 1 NN (hyperparameters and/or feature selection).
- Visualization of fitness convergence over generations.
- Quantified performance gain (delta) between the baseline NN and the EA-optimized NN.
- Execution under a fixed computational budget (defined population size and number of generations).


### 6.3 Phase 3: Fuzzy Systems (FS)

#### Research Question:

- **RQ4:** Can a fuzzy logic system produce competitive predictive results while offering superior interpretability?

#### Hypothesis (H3) 
Fuzzy systems will trade a marginal amount of predictive accuracy for significantly greater model interpretability and actionable insight.

#### Completion Criteria:

- Implementation of a **Fuzzy Inference System** (e.g., using scikit-fuzzy) for prediction.

- Documentation of the fuzzy ruleset generated or designed.

- Evaluation of predictive performance against the NN/EA models.

- Qualitative analysis of interpretability (clarity and logic of rules).

### 6.4 Final Phase: Integrated Comparison & Reporting

#### Research Questions:

- **RQ5:** What are the practical trade-offs between accuracy, optimization cost, and interpretability for NN, EA, and FS on this problem?

- **Note:** Comparison must use normalized metrics (e.g., R², MAPE) and relative improvement over baselines — not absolute RMSE/MAE values.

- **RQ6:** Based on the evidence, which CI approach is most suitable for this specific dataset and application context, and why?


#### Completion Criteria

- A side-by-side comparison table of all key metrics (accuracy, runtime, resource usage, interpretability score).

- Statistical validation of performance differences (e.g., paired t-test or confidence intervals from bootstrap).

- A conclusive, evidence-based argument answering RQ5 & RQ6

- A professionally prepared final report and presentation slide deck.

# 7.0 Final Deliverables (What You Turn In)

By **Friday, May 1, 2026**, your team's GitHub repository must contain:

1. **Code & Reproducibility:**
- Well-documented Jupyter Notebooks (NN_Analysis.ipynb, EA_Optimization.ipynb, FS_Model.ipynb, and Final_Comparison.ipynb) that execute end-to-end on NRP JupyterHub.
- An environment_summary.md file that documents the NRP Jupyter image used, the Python version, and the key libraries and their versions (for example, using pip freeze).
- A README.md file that provides clear instructions for launching the NRP environment and running the project notebooks in the correct order.

1. **Final Written Report (PDF):** A single, cohesive document (approx. 10-15 pages) integrating all phases, with sections for Introduction, Methods (NN, EA, FS), Results & Comparison, Discussion of Trade-offs, and Conclusion.
2. **Presentation Materials (PDF & Source):** The final slide deck for your in-class presentation and live demo.

# 8.0 Grading Breakdown

The project grade (**30% of course grade**) is distributed as follows:

- **Technical Implementation & Correctness (40%):** Successful, functional implementation of all three CI methods (NN, EA, FS). Code quality and adherence to specifications
- **Analysis & Evaluation (30%)**: Depth of analysis, rigor of evaluation metrics, quality of statistical comparison, and strength of conclusions drawn from the data.
- **Reproducibility & Documentation (20%):** Completeness of the final report, clarity of notebooks, and the ability to replicate all results using the provided Jupyter notebooks on NRP JupyterHub. 
- **Teamwork & Presentation (10%):** Effectiveness of collaboration, fulfillment of individual roles, and professionalism of the final presentation and demo.
<p style="color:red;">
Note: Students who do not use the required class engineering tools or fail to demonstrate expected competency 
(GitHub, MS Teams, NRP, CyberInfrastructure Expert Level, or Technology Expert Level) 
may receive up to a <strong>50% reduction in total project points</strong>.
</p>

# 9.0 Project Management Requirements
Effective management is critical to the success of this large-scale team project. The **Project Manager (PM)** for each team is responsible for the administrative and coordination tasks outlined below.

## 9.1 Initial Setup: Project Management Table

By the end of the first week of the project phase, the Project Manager must create the initial organizational post in the **designated Canvas Discussion topic for their team (Team1 or Team2)**. This post must contain a clear "Project Management Table" with the following six components:

## 1️⃣ Weekly Team Meeting Details:
- A permanent Zoom link for all weekly team meetings.

- **Explicitly stated day and time** (e.g., "Every Wednesday, 12:00 PM - 1:00 PM").

## 2️⃣ Project Repository:

- Link to the **instructor-provided GitHub repository** designated for your team. This repo will store all project assets: code, Jupyter notebooks, diagrams, documentation, and reports.

## 3️⃣ Team Communication Channel:

- Link to the **official Microsoft Teams channel** created for your team. This is the required platform for all day-to-day instant messaging, quick questions, and file sharing between team members.

## 4️⃣ Weekly Progress Demo Schedule:

The Project Manager leads a 10‑minute update using the team's current Jupyter notebook.

- **Team 1:** Tuesdays, 5:00 PM - 5:10 PM.

- **Team 2:** Thursdays, 5:00 PM - 5:10 PM.

## 5️⃣ Student Task Allocation Table:

A table listing every team member with the following columns:

- Student Name
- CSUSB Email
- Assigned Engineering Title & Sub-Role
- GitHub Contribution Status (e.g., "Active", "Commit Frequency: Low")
- Status of Incremental Testing (e.g., "NN Phase Testing Complete")
- Prerequisites Completion Status (e.g., "All AAAI/NRP Workshops Done"

## 6️⃣ Weekly Student Progress Sheet (Private)
### A link to a shared tracking sheet (Excel or Google Sheets).

### This document is strictly confidential and shared only between the Project Manager and the Instructor.

### It must be updated after every official team meeting and must contain the following columns for each student:

- **Student Name**
- **Assigned Title/Sub-Role & Current Week's Task(s)**
- **Meeting Attendance: **(Mark as Present, Absent, or Late).
- **Task Completion Status:** (Use: Not Started / In Progress / Blocked / Completed).
- **Contribution Summary:** A brief, factual note on work completed or presented during the week.
- **Blockers/Issues:** Any problems preventing progress that require instructor attention.


## 9.2 Weekly Responsibilities & Final Evaluation

The Project Manager is responsible for maintaining the items above throughout the semester. Additionally, at the **end of each major phase (NN, EA, FS)** and before the final submission, the PM must submit a brief performance summary to the instructor.

This summary must categorize team members into three groups and provide a clear, evidence-based reason for each categorization:
- **3 Outstanding Students:** Exemplary contributors in skill, effort, and collaboration.

- **3 Underperforming Students** Contributors who are behind on tasks, have poor attendance, or low-quality work.

- **All Remaining Students** Those performing adequately at expected level.


## 9.3 Inter-Team Competition & Incentive

A formal competition exists between **Team 1 and Team 2.** The winning team will be determined by the instructor based on the overall quality, innovation, and results of the final integrated project.

**Incentive:** Every student categorized as "Outstanding" in the final project manager's evaluation on the **winning team** will receive **10 extra points** (applied to their project grade) as a bonus for exemplary contribution to the collective achievement.

**Note:** Only students formally identified as "Outstanding" in the final performance summary are eligible for the bonus. Students categorized as "Underperforming" or "Normal/Adequate" on the winning team do not receive the point bonus.



**This document is your primary guide. Refer to it throughout the semester.**
