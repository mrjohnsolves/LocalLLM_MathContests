import pandas as pd
import os
import plotly.express as px

def summarize_contest(csv_path: str, shortname: str = None) -> dict:
    """
    Reads a single summary CSV file, calculates AMC metrics, 
    and returns a dictionary including token averages and totals by outcome.
    """
    df = pd.read_csv(csv_path)
    
    # Assign the Model Name
    model_name = shortname if shortname else (df["Model Name"].iloc[0] if not df.empty else os.path.basename(csv_path))
    
    # Create boolean masks for each outcome
    is_correct_mask = df["Is Correct"].astype(str).str.strip().str.lower() == 'true'
    is_na_mask = df["Extracted Answer"].isna()
    is_incorrect_mask = ~(is_correct_mask | is_na_mask)
    
    # Calculate counts
    num_correct = int(is_correct_mask.sum())
    num_na = int(is_na_mask.sum())
    num_incorrect = int(is_incorrect_mask.sum())

    # Calculate Total Tokens (Overall and per category)
    total_tokens = int(df["Total Tokens"].sum()) if "Total Tokens" in df.columns else 0
    tot_tok_correct = int(df.loc[is_correct_mask, "Total Tokens"].sum()) if num_correct > 0 else 0
    tot_tok_incorrect = int(df.loc[is_incorrect_mask, "Total Tokens"].sum()) if num_incorrect > 0 else 0
    tot_tok_na = int(df.loc[is_na_mask, "Total Tokens"].sum()) if num_na > 0 else 0

    # Calculate Average Tokens per Outcome
    avg_tok_correct = df.loc[is_correct_mask, "Total Tokens"].mean() if num_correct > 0 else 0.0
    avg_tok_incorrect = df.loc[is_incorrect_mask, "Total Tokens"].mean() if num_incorrect > 0 else 0.0
    avg_tok_na = df.loc[is_na_mask, "Total Tokens"].mean() if num_na > 0 else 0.0

    # Calculate Time and Speed Metrics
    total_time = df["Time Spent (s)"].sum() if "Time Spent (s)" in df.columns else 0.0
    avg_speed = df["Generation Speed (tk/s)"].mean() if "Generation Speed (tk/s)" in df.columns else 0.0

    # Calculate AMC Score
    amc_score = (6.0 * num_correct) + (1.5 * num_na)

    return {
        "Model Name": model_name,
        "Number Correct": num_correct,
        "Number Incorrect": num_incorrect,
        "Number N/A": num_na,
        "Total Tokens": total_tokens,
        "Total Tokens (Correct)": tot_tok_correct,
        "Total Tokens (Incorrect)": tot_tok_incorrect,
        "Total Tokens (N/A)": tot_tok_na,
        "Avg Tokens (Correct)": round(avg_tok_correct, 1),
        "Avg Tokens (Incorrect)": round(avg_tok_incorrect, 1),
        "Avg Tokens (N/A)": round(avg_tok_na, 1),
        "Total Time Spent (s)": round(total_time, 2),
        "Average Token Speed (tk/s)": round(avg_speed, 2),
        "AMC Score": amc_score
    }

def process_and_sort_models(file_dict: dict) -> pd.DataFrame:
    """
    Iterates through a dictionary of {filepath: shortname}, 
    summarizes each, and returns a sorted pandas DataFrame.
    """
    results = []
    
    for file, shortname in file_dict.items():
        if os.path.exists(file):
            metrics = summarize_contest(file, shortname)
            results.append(metrics)
        else:
            print(f"Warning: File not found and skipped -> {file}")
            
    summary_df = pd.DataFrame(results)
    
    if not summary_df.empty:
        summary_df = summary_df.sort_values(by="AMC Score", ascending=False).reset_index(drop=True)
        
    return summary_df

def plot_amc_score_breakdown(master_df: pd.DataFrame):
    """
    Generates a stacked bar chart with total score labels 
    and customized hover tooltips detailing the breakdown.
    """
    # 1. Calculate raw points
    master_df["Points from Correct"] = master_df["Number Correct"] * 6.0
    master_df["Points from Blank (N/A)"] = master_df["Number N/A"] * 1.5
    
    # 2. Build the Custom Hover Text
    # The :g formatting removes trailing decimal zeros for a cleaner look (e.g., 102.0 -> 102)
    master_df["Hover Text"] = master_df.apply(
        lambda row: (
            f"<b>Total Score: {row['AMC Score']:g}</b><br>"
            f"{row['Points from Correct']:g} points for {row['Number Correct']} correct<br>"
            f"{row['Points from Blank (N/A)']:g} points for {row['Number N/A']} blank"
        ),
        axis=1
    )

    # 3. Melt the DataFrame, keeping our new Hover Text column
    plot_df = master_df.melt(
        id_vars=["Model Name", "AMC Score", "Hover Text"],
        value_vars=["Points from Correct", "Points from Blank (N/A)"],
        var_name="Point Source",
        value_name="Points Generated"
    )
    
    # 4. Generate the chart (notice 'text' parameter is removed)
    fig = px.bar(
        plot_df,
        x="Model Name",
        y="Points Generated",
        color="Point Source",
        title="Local LLM Performance: 2025 AMC 10A Scores",
        labels={"Model Name": "", "Points Generated": "Total AMC Score"},
        color_discrete_map={
            "Points from Correct": "#2ECC71",     
            "Points from Blank (N/A)": "#F1C40F"  
        },
        custom_data=["Hover Text"] # Inject the custom text into the figure data
    )
    
    # 5. Apply the custom hover template
    # <extra></extra> hides the secondary trace name box that Plotly adds by default
    fig.update_traces(
        hovertemplate="%{customdata[0]}<extra></extra>" 
    )
    
    # 6. Polish the layout
    fig.update_layout(
        barmode="stack",
        plot_bgcolor="rgba(0,0,0,0)", 
        yaxis=dict(
            range=[0, 150],           
            dtick=30,                 
            showgrid=True, 
            gridcolor="lightgray"
        ),
        font=dict(size=14),
        legend=dict(
            title="",
            orientation="h",          
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )
    
    # 7. Add Total Score labels directly on top of each bar
    for index, row in master_df.iterrows():
        fig.add_annotation(
            x=row["Model Name"],
            y=row["AMC Score"],
            text=f"<b>{row['AMC Score']:g}</b>",
            showarrow=False,
            yshift=12, # Nudges the text upward so it sits just above the bar
            font=dict(size=14, color="#333333")
        )
        
    # Display the chart locally 
    fig.show()
    
    # Optional: Save it out as an interactive HTML file to embed in WordPress/Streamlit
    fig.write_html("amc_score_chart.html", include_plotlyjs="cdn")

def plot_token_averages(master_df: pd.DataFrame):
    """
    Generates a grouped bar chart comparing the average number of tokens 
    generated for Correct, Incorrect, and N/A answers, with rich hover tooltips.
    """
    # 1. Melt the DataFrame, keeping the counts and totals as ID variables 
    # so they copy over to every corresponding row
    plot_df = master_df.melt(
        id_vars=[
            "Model Name", 
            "Number Correct", "Number Incorrect", "Number N/A",
            "Total Tokens (Correct)", "Total Tokens (Incorrect)", "Total Tokens (N/A)"
        ],
        value_vars=["Avg Tokens (Correct)", "Avg Tokens (Incorrect)", "Avg Tokens (N/A)"],
        var_name="Answer Outcome",
        value_name="Average Tokens"
    )
    
    # 2. Build the Hover Text dynamically based on the current row's category
    def build_hover_text(row):
        if "Incorrect" in row["Answer Outcome"]:
            count = row["Number Incorrect"]
            total = row["Total Tokens (Incorrect)"]
            label = "Incorrect Answers"
        elif "Correct" in row["Answer Outcome"]:
            count = row["Number Correct"]
            total = row["Total Tokens (Correct)"]
            label = "Correct Answers"
        else:
            count = row["Number N/A"]
            total = row["Total Tokens (N/A)"]
            label = "N/A (Blank) Answers"
            
        return (
            f"<b>{label}</b><br>"
            f"Average Tokens: {row['Average Tokens']:g}<br>"
            f"Total Category Tokens: {total:,}<br>" # :, adds commas to large numbers
            f"Questions in Category: {count}"
        )
        
    plot_df["Hover Text"] = plot_df.apply(build_hover_text, axis=1)
    
    # 3. Generate the grouped bar chart
    fig = px.bar(
        plot_df,
        x="Model Name",
        y="Average Tokens",
        color="Answer Outcome",
        barmode="group",
        title="Local LLM Efficiency: Average Tokens per Answer Outcome",
        labels={"Model Name": "", "Average Tokens": "Average Tokens"},
        color_discrete_map={
            "Avg Tokens (Correct)": "#2ECC71",    
            "Avg Tokens (Incorrect)": "#E74C3C",  
            "Avg Tokens (N/A)": "#F1C40F"         
        },
        custom_data=["Hover Text"] # Inject our logic into the plot
    )
    
    # 4. Apply the custom hover template and format the bar labels
    fig.update_traces(
        hovertemplate="%{customdata[0]}<extra></extra>",
        texttemplate='%{y:.0f}', 
        textposition="outside", 
        textfont_color="#333333"
    )
    
    # 5. Polish the layout
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)", 
        yaxis=dict(
            showgrid=True, 
            gridcolor="lightgray"
        ),
        font=dict(size=14),
        legend=dict(
            title="",
            orientation="h",          
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )
    
    # Display the chart locally
    fig.show()

    # Optional: Save it out as an interactive HTML file to embed in WordPress/Streamlit
    fig.write_html("amc_token_chart.html", include_plotlyjs="cdn")

# =====================================================================
# 🚀 MAIN RUNNER EXECUTION
# =====================================================================
if __name__ == "__main__":
    # List of the CSV files generated by your LLM script
    target_csvs = {
        "summary_2025AMC10A_DeepSeek-R1-Distill-Qwen-14B-Q6_K_temp_0pt0.csv": "DeepSeek R1 (14B)",
        "summary_2025AMC10A_gemma-4-12b-it-Q6_K_temp_0pt0.csv": "Gemma 4 (12B)",
        "summary_2025AMC10A_phi-4.Q6_K_temp_0pt0.csv": "Phi-4",
        "summary_2025AMC10A_Qwen2.5-Math-7B-Instruct.Q8_0_temp_0pt0.csv": "Qwen 2.5 Math (7B)",
        "summary_2025AMC10A_Qwen3.5-9B-Q8_0_temp_0pt0.csv": "Qwen 3.5 (9B)",
        "summary_2025AMC10A_Qwen3.8-27B-UD-Q4_K_M_temp_0pt0.csv": "Qwen 3.8 (27B)"
    }
    
    print("📊 Aggregating model performance data...")
    master_df = process_and_sort_models(target_csvs)
    
    # Display the final scored leaderboard in the terminal
    print("\n--- 🏆 MODEL LEADERBOARD ---")
    print(master_df.to_string())
    plot_amc_score_breakdown(master_df)
    plot_token_averages(master_df)
