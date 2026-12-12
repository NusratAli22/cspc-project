# Snakefile: rebuilds every result from the raw data with one command
#
#   snakemake --cores 1
#
# Each rule says which files it needs (input), which file it makes (output)
# and the command that makes it. Snakemake works out the order by itself and
# only reruns a step when its inputs or its code have changed.

rule all:
    # the final files we want; add new outputs here as the project grows
    input:
        "results/filtered_cycles.csv",
        "results/resistance_correlation.csv",
        "results/fade_fits.csv",
        "results/fade_rates.csv",
        "results/ode_fits.csv",
        "results/pair_comparison.csv",
        "results/residual_normality.csv",
        "results/table1_conditions.tex",
        "results/fig1_cleaning.pdf",
        "results/fig2_pairs.pdf",
        "results/fig3_rates.pdf",
        "results/table3_models.tex",
        "results/fig5_ode.pdf",
        "results/table2_pairs.tex",
        "results/fig4_resistance.pdf",


rule clean:
    # raw NASA metadata -> one clean row per battery per discharge cycle
    input:
        meta="data/raw/metadata.csv",
        conditions="data/conditions.csv",
        code="src/load.py",
    output:
        "results/clean_cycles.csv",
    shell:
        "python src/load.py {input.meta} {input.conditions} {output}"


rule signal:
    # remove one-cycle glitches (Hampel filter) and flag regeneration jumps
    input:
        data="results/clean_cycles.csv",
        code="src/signal_processing.py",
    output:
        "results/filtered_cycles.csv",
    shell:
        "python src/signal_processing.py {input.data} {output}"

rule correlation:
    # Spearman correlation between capacity and resistance (Re, Rct) per battery
    input:
        data="results/filtered_cycles.csv",
        code="src/stats.py",
    output:
        "results/resistance_correlation.csv",
    shell:
        "python src/stats.py {input.data} {output}"

rule fit:
    # fit linear, sqrt and exponential fade models to every battery; compare with AIC
    input:
        data="results/filtered_cycles.csv",
        code="src/fit.py",
    output:
        "results/fade_fits.csv",
    shell:
        "python src/fit.py {input.data} {output}"

rule rates:
    # fade rate and resistance growth per battery with bootstrap 95% CIs
    input:
        data="results/filtered_cycles.csv",
        code="src/rates.py",
    output:
        "results/fade_rates.csv",
    shell:
        "python src/rates.py {input.data} {output}"

rule ode:
    # fit the SEI-growth ODE model (solve_ivp) to every battery
    input:
        data="results/filtered_cycles.csv",
        code="src/ode_model.py",
    output:
        "results/ode_fits.csv",
    shell:
        "python src/ode_model.py {input.data} {output}"
        
rule pair_stats:
    # compare fade rates of matched pairs (bootstrap CI); Shapiro-Wilk on fit residuals
    input:
        data="results/filtered_cycles.csv",
        pairs="data/pairs.csv",
        code="src/pair_stats.py",
    output:
        pairs="results/pair_comparison.csv",
        normality="results/residual_normality.csv",
    shell:
        "python src/pair_stats.py {input.data} {input.pairs} {output.pairs} {output.normality}"


rule tables:
    # LaTeX tables for the paper, generated from the data
    input:
        conditions="data/conditions.csv",
        code="src/tables.py",
    output:
        "results/table1_conditions.tex",
    shell:
        "python src/tables.py {input.conditions} {output}"


rule figures:
    # Fig 1 (cleaning) and Fig 2 (matched pairs) for the paper
    input:
        data="results/filtered_cycles.csv",
        pairs="data/pairs.csv",
        code="src/plots.py",
    output:
        fig1="results/fig1_cleaning.pdf",
        fig2="results/fig2_pairs.pdf",
    shell:
        "python src/plots.py {input.data} {input.pairs} {output.fig1} {output.fig2}"


rule fig3:
    # Fig 3: fade rate +/- 95% CI per battery, grouped by condition
    input:
        rates="results/fade_rates.csv",
        code="src/fig3_rates.py",
    output:
        "results/fig3_rates.pdf",
    shell:
        "python src/fig3_rates.py {input.rates} {output}"


rule table3:
    # Table 3: AIC comparison of the fade models per battery
    input:
        fits="results/fade_fits.csv",
        conditions="data/conditions.csv",
        code="src/table3_models.py",
    output:
        "results/table3_models.tex",
    shell:
        "python src/table3_models.py {input.fits} {input.conditions} {output}"


rule fig5:
    # Fig 5: fitted SEI-growth ODE model vs measured capacity (4 example cells)
    input:
        data="results/filtered_cycles.csv",
        fits="results/ode_fits.csv",
        code="src/fig5_ode.py",
    output:
        "results/fig5_ode.pdf",
    shell:
        "python src/fig5_ode.py {input.data} {input.fits} {output}"


rule table2:
    # Table 2: matched-pair fade-rate differences with bootstrap 95% CIs
    input:
        pairs="results/pair_comparison.csv",
        code="src/table2_pairs.py",
    output:
        "results/table2_pairs.tex",
    shell:
        "python src/table2_pairs.py {input.pairs} {output}"


rule fig4:
    # Fig 4: Rct vs capacity (a) and Q-Q plot of fit residuals (b)
    input:
        data="results/filtered_cycles.csv",
        normality="results/residual_normality.csv",
        code="src/fig4_resistance.py",
    output:
        "results/fig4_resistance.pdf",
    shell:
        "python src/fig4_resistance.py {input.data} {input.normality} {output}"


rule test:
    # run the unit tests:  snakemake test --cores 1
    shell:
        "pytest"
