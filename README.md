# Lithium-Ion Battery Aging Analysis

**French-Azerbaijani University (UFAZ)**  
**Computer Science for Physics and Chemistry (CSPC)**  
**Academic Year:** 2026–2027

## Research Paper

### Which Condition Hurts the Battery Most: Temperature or Current?

## 1. Project Overview

Have you ever noticed that your phone battery does not last as long as it did when you first bought it? Even when fully charged, an older battery often runs out much faster. But what actually causes this change?

In this project, we investigate how lithium-ion batteries age over time and which operating conditions contribute most to their degradation.

Using experimental data from NASA, we study 18 lithium-ion batteries tested under different temperatures, discharge currents and cut-off voltages. Our goal is to understand how these conditions influence battery performance and how quickly batteries lose their ability to store electric charge.

By combining physics, chemistry and computer science, we turn experimental measurements into meaningful comparisons, mathematical models and scientific observations.

## 2. Research Questions

Throughout this project, we aim to answer several questions:

- Do batteries age faster in hot or cold environments?
- Does discharging a battery to a lower voltage affect its lifespan?
- What happens to internal resistance as a battery ages?
- Can mathematical models describe how battery capacity decreases over time?
- Which operating condition has the greatest influence on battery degradation?

## 3. Dataset

To answer these questions, we use the NASA Lithium-Ion Battery Aging Dataset.
The [NASA Battery Dataset](https://www.kaggle.com/datasets/patrickfleith/nasa-battery-dataset), publicly available on Kaggle, to study how different operating conditions affect battery aging.

The dataset contains measurements collected during repeated charging, discharging and impedance tests under different experimental conditions.

| Parameter | Values |
|-----------|--------|
| Number of batteries | 18 |
| Cleaned discharge records | 1,766 |
| Temperature | 4°C, 24°C, 43°C |
| Discharge current | 1 A, 2 A, 4 A |
| Cut-off voltage | 2.0 V, 2.2 V, 2.5 V, 2.7 V |

Several important parameters help us understand what happens inside a battery as it ages.

- **Capacity (Ah)** — how much electric charge a battery can deliver.
- **Cycle number** — how many discharge cycles a battery has undergone.
- **Electrolyte resistance (Re)** — resistance related with the movement of ions through the electrolyte.
- **Charge-transfer resistance (Rct)** — resistance associated with electrochemical reactions at the electrode surfaces.
- **Cut-off voltage** — the voltage at which the discharge process is stopped.

## 4. Methodology

### Data Cleaning

Working with real experimental data can be challenging. Measurements may contain errors, not completed experiments or unusual values that can influence the final results.

Before starting our analysis, we organize the data, select the relevant batteries, remove unreliable measurements and arrange the discharge cycles in chronological order.

We also connect resistance measurements with their corresponding discharge cycles so that we can study how different battery properties change together.

### Signal Processing

Battery capacity does not always decrease in a smooth way. Sometimes, a battery appears to recover a tiny amount of capacity between two consecutive cycles.

To differentiate unusual measurements from meaningful changes, we apply a Hampel filter and identify temporary capacity increases known as regeneration events.

This helps us observe the overall aging behaviour of each battery more clearly.

### Capacity Fade Analysis

One of the main objectives of our project is to measure how quickly a battery loses its capacity.

We use linear regression to estimate the capacity fade rate, expressed as the percentage of starting capacity lost per cycle.

Example given, a battery with a fade rate of 0.2% per cycle loses, on average, 0.2% of its reference capacity during each cycle.

We also use bootstrap resampling to calculate 95% confidence intervals and understand the uncertainty associated with our estimates.

### Mathematical Modelling

Do all batteries age in the same way? That is an essential one.

Some batteries may lose capacity at a nearly constant rate, while others may experience faster degradation during their early cycles.

To investigate these different behaviours, we compare three mathematical models.

| Model | Description |
|-------|-------------|
| Linear | Capacity decreases at a constant rate. |
| Square-root | Capacity decreases faster initially and gradually slows down. |
| Exponential | Capacity decreases by a constant proportion of its remaining value. |

We use the Akaike Information Criterion (AIC) to determine which model best describes the experimental measurements of each battery.

### Statistical Analysis

As batteries age, changes also happen in their internal chemical and electrical properties.

We use Spearman's rank correlation to determine whether decreasing battery capacity is associated with increasing internal resistance.

This allows us to explore the relationship between the electrical performance of a battery and its degradation.

### Comparing Operating Conditions

To make our comparisons as fair as possible, we select batteries tested under similar conditions while changing one experimental parameter at a time.

Our experimental design includes:

- Five matched pairs for temperature analysis.
- Five matched pairs for discharge current analysis.

For example, consider the following two batteries.

| Battery | Temperature | Current | Cut-off Voltage |
|---------|-------------|---------|-----------------|
| B0005 | 24°C | 2 A | 2.7 V |
| B0056 | 4°C | 2 A | 2.7 V |

Both batteries operate under the same discharge current and cut-off voltage. The main difference between them is their operating temperature.

By comparing their capacity degradation over the same cycle window, we can investigate how temperature influences battery aging.

## 5. Main Findings

After processing the experimental data, we obtained 1,766 valid discharge records from 18 batteries.

Our analysis revealed several interesting observations:

- Battery capacity ageing follows different patterns under different operating conditions.
- In 13 out of 18 batteries, the correlation between capacity and charge-transfer resistance was below -0.5.
- The same mathematical model does not describe every battery equally well.
- The square-root model was the most frequently selected model among the three models we compared.

### Model Comparison

| Mathematical Model | Number of Batteries | Percentage |
|--------------------|---------------------|------------|
| Square-root | 8 | 44.44% |
| Exponential | 6 | 33.33% |
| Linear | 4 | 22.22% |

These differences suggest that battery aging is a complex process influenced by multiple physical and chemical mechanisms.

The results also highlight the importance of considering experimental conditions when studying battery lifespan.

## 6. Repository Structure

The repository is organized so that each stage of the analysis can be easily located, understood and reproduced.

```text
cspc-project/
├── data/
│   ├── raw/
│   │   └── metadata.csv
│   ├── conditions.csv
│   └── pairs.csv
├── src/
├── tests/
├── results/
├── paper/
├── Snakefile
├── environment.yml
├── pytest.ini
├── LICENSE
└── README.md
```

| File / Directory | Purpose |
|------------------|---------|
| `data/` | Contains experimental measurements and battery conditions |
| `src/` | Contains Python scripts responsible for data processing and analysis |
| `tests/` | Contains automated tests to check the correctness of our calculations |
| `results/` | Stores generated analysis results |
| `paper/` | Contains materials related to our research paper |
| `Snakefile` | Connects and automates the different stages of the project |
| `environment.yml` | Specifies the required software and package versions |
| `pytest.ini` | Defines the testing configuration |

## 7. Technologies Used

Each tool contributes to a different part of our research.

| Technology | How We Use It |
|------------|---------------|
| Python | Implementing the analysis and scientific calculations |
| NumPy | Performing numerical operations |
| Pandas | Organizing, cleaning and processing experimental data |
| SciPy | Fitting mathematical models and performing statistical analysis |
| Matplotlib | Creating scientific graphs and visualizations |
| Snakemake | Automating the entire computational workflow |
| Pytest | Checking the correctness of our code |
| LaTeX | Writing and formatting our research paper |
| Git & GitHub | Managing versions and collaborating as a team |

## 8. Installation and Usage

To reproduce our analysis on your own computer, make sure you have Git and Conda installed.

### Step 1. Clone the repository

```bash
git clone https://github.com/NusratAli22/cspc-project.git
cd cspc-project
```

### Step 2. Create the Conda environment

```bash
conda env create -f environment.yml
```

### Step 3. Activate the environment

```bash
conda activate cspc-project
```

### Step 4. Run the complete analysis

```bash
snakemake --cores 1
```

Snakemake automatically identifies which tasks need to be executed, finds out their correct order and generates the required results.

### Step 5. Run the tests

```bash
snakemake test --cores 1
```

The automated tests help us check if our data processing and calculations have behaved as expected.

## 9. Generated Results

After running the workflow, the following main files are generated inside the `results/` directory.

| Output File | What It Contains |
|-------------|------------------|
| `clean_cycles.csv` | Cleaned discharge measurements |
| `filtered_cycles.csv` | Filtered capacity measurements and regeneration events |
| `resistance_correlation.csv` | Relationships between battery capacity and internal resistance |
| `fade_fits.csv` | Mathematical model parameters and model comparisons |
| `fade_rates.csv` | Estimated degradation rates and confidence intervals |

These results provide the quantitative foundation for the interpretation and discussion presented in our research paper.

## 10. Reproducibility

An important part of scientific research is making sure that others can repeat the same analysis and obtain consistent results.

For this reason, we use Snakemake to automate our workflow and Conda to manage the required software requirements.

The entire analysis can be reproduced from the raw experimental data using a single command.

```bash
snakemake --cores 1
```

Generated results are not included from version control and can be recreated locally whenever needed.

## 11. Limitations

Although our analysis provides insight into battery degradation, there are several limitations to consider.

- The study is based on a limited sample of 18 batteries.
- Individual batteries may behave differently even under similar experimental conditions.
- Experimental measurements may contain noise and temporary capacity recovery events.
- Correlations alone cannot establish the exact chemical causes of battery degradation.

These limitations leave room for further research using larger datasets and additional experimental conditions.

## 12. Conclusion

Battery aging is something most of us experience in everyday life, from smartphones and laptops to electric vehicles.

Through this project, we explore the science behind this familiar phenomenon by combining experimental measurements, mathematical models and computational methods.

We also demonstrate how programming can help us investigate real-world physical and chemical problems, transform large amounts of experimental data into understandable results and evaluate scientific hypotheses.

Basically, understanding how batteries age can contribute to developing better strategies for improving their performance and extending their useful lifespan.

## 13. Academic Information

- **University:** French-Azerbaijani University (UFAZ)
- **Course:** Computer Science for Physics and Chemistry (CSPC)
- **Academic Year:** 2026–2027
- **Project Type:** Capstone Research Project
- **Research Paper:** Which Condition Hurts the Battery Most: Temperature or Current?
- **Data Source:** NASA Battery Aging Dataset
- **Students Participated:** Nusrat Ali, Zahra Gasimzade, Aytan Rzayeva, Fidan Abbasli, Musa Huseynov

### Contributions

| Member | Contribution |
|---|---|
| Nusrat Ali | Team lead; repository, environment and raw data; data loading and cleaning; Snakemake workflow; tests |
| Zahra Gasimzade | Hampel filter; fade-law fits and bootstrap rates; Figures 1–3 and Table 3; tests |
| Aytan Rzayeva | Table 1 generator with tests; Overleaf; first drafts of the Introduction and Data |
| Fidan Abbasli | Test conditions and matched pairs; resistance and pair statistics; Table 2 and Figure 4; tests |
| Musa Huseynov | SEI-growth ODE model with tests; Figure 5 |

## 14. License

This project is licensed under the [MIT License](LICENSE).