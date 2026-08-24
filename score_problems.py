import pandas as pd
import os
import plotly.express as px

def process_problems(file_dict: dict) -> pd.DataFrame:
    """
    Reads multiple summary CSV files, combines them, and aggregates 
    performance and token data by Problem ID.
    """
    all_dfs = []
    
    # 1. Load all CSVs into a single list
    for file, shortname in file_dict.items():
        if os.path.exists(file):
            df = pd.read_csv(file)
            # Standardize the model name across the dataset
            df["Model Name"] = shortname
            all_dfs.append(df)
        else:
            print(f"Warning: File not found and skipped -> {file}")
            
    if not all_dfs:
        print("Error: No data loaded.")
        return pd.DataFrame()

    # Combine into one master DataFrame
    master_df = pd.concat(all_dfs, ignore_index=True)
    
    # Ensure Problem ID is an integer for proper sequential sorting
    master_df["Problem ID"] = pd.to_numeric(master_df["Problem ID"])
    master_df["Total Tokens"] = pd.to_numeric(master_df["Total Tokens"], errors='coerce').fillna(0)

    # 2. Determine Outcome for every row
    master_df["Is Correct"] = master_df["Is Correct"].astype(str).str.strip().str.lower() == 'true'
    master_df["Is NA"] = master_df["Extracted Answer"].isna() | (master_df["Extracted Answer"].astype(str).str.strip().str.upper() == "N/A")

    def get_outcome(row):
        if row["Is Correct"]:
            return "Correct"
        elif row["Is NA"]:
            return "N/A (Blank)"
        else:
            return "Incorrect"

    master_df["Outcome"] = master_df.apply(get_outcome, axis=1)

    # 3. Aggregate data per problem
    summary_list = []
    for prob_id, group in master_df.groupby("Problem ID"):
        num_correct = (group["Outcome"] == "Correct").sum()
        num_incorrect = (group["Outcome"] == "Incorrect").sum()
        num_na = (group["Outcome"] == "N/A (Blank)").sum()
        avg_tokens = group["Total Tokens"].mean()

        # 4. Build the rich hover text
        hover_lines = [
            f"<b>Problem {prob_id}</b>",
            f"Average Tokens: {avg_tokens:.0f}",
            f"Total Correct: {num_correct} | Incorrect: {num_incorrect} | N/A: {num_na}",
            "<br><b>Model Breakdown:</b>"
        ]
        
        # Sort models alphabetically so the hover list is consistent across bars
        group_sorted = group.sort_values("Model Name")
        for _, row in group_sorted.iterrows():
            tokens = int(row["Total Tokens"])
            outcome = row["Outcome"]
            model = row["Model Name"]
            hover_lines.append(f"• {model}: {tokens:,} tokens ({outcome})")

        hover_text = "<br>".join(hover_lines)

        summary_list.append({
            "Problem ID": prob_id,
            "Num Correct": num_correct,
            "Num Incorrect": num_incorrect,
            "Num N/A": num_na,
            "Average Tokens": avg_tokens,
            "Hover Text": hover_text
        })

    # Convert to DataFrame and sort sequentially by Problem ID (1 through 25)
    summary_df = pd.DataFrame(summary_list)
    summary_df = summary_df.sort_values("Problem ID").reset_index(drop=True)
    
    # Convert Problem ID to string so Plotly treats it as a discrete category, not a continuous number
    summary_df["Problem ID"] = summary_df["Problem ID"].astype(str)

    return summary_df


def plot_problem_summary(problem_df: pd.DataFrame):
    """
    Generates a bar chart showing average token use per problem, 
    colored by a Red-to-Green gradient representing how many models answered correctly.
    """
    # 1. Dynamically determine the maximum possible correct answers (total models)
    # We do this by summing the outcomes of the first problem
    total_models = int(problem_df.iloc[0][["Num Correct", "Num Incorrect", "Num N/A"]].sum())
    
    # 2. Generate the chart with the color mapping
    fig = px.bar(
        problem_df,
        x="Problem ID",
        y="Average Tokens",
        color="Num Correct", 
        color_continuous_scale=["#E74C3C", "#F1C40F", "#2ECC71"], # Red -> Yellow -> Green
        range_color=[0, total_models], # Lock the gradient to the absolute min/max
        title="Local LLM Token Usage per AMC Problem",
        labels={
            "Problem ID": "Problem Number", 
            "Average Tokens": "Average Tokens Generated",
            "Num Correct": "Models Correct"
        },
        custom_data=["Hover Text"]
    )
    
    # 3. Apply custom hover template and label bars
    # Note: Removed the hard-coded marker_color here so the gradient can display
    fig.update_traces(
        hovertemplate="%{customdata[0]}<extra></extra>",
        texttemplate='%{y:.0f}', 
        textposition="outside", 
        textfont_color="#333333"
    )

    # 4. Polish the layout
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)", 
        yaxis=dict(
            showgrid=True, 
            gridcolor="lightgray"
        ),
        xaxis=dict(
            type="category", # Forces every problem number to render on the axis
            tickmode="linear"
        ),
        font=dict(size=14),
        # Reactivate and reposition the color legend
        coloraxis_colorbar=dict(
            title="Num. Models Correct",
            orientation="h",   # Makes the bar horizontal
            yanchor="bottom",
            y=1.05,            # Pushes it just above the chart
            xanchor="right",
            x=1,               # Aligns it to the far right edge
            len=0.4,           # Shrinks the length to 30% of the chart width
            thickness=15,      # Makes the bar itself thinner
            dtick=1            # Ensures only whole numbers display
        )
    )

    
    # Display the chart locally
    fig.show()

    # Optional: Save it out as an interactive HTML file to embed in WordPress/Streamlit
    fig.write_html("amc_problem_chart.html", include_plotlyjs="cdn")

# =====================================================================
# 🚀 MAIN RUNNER EXECUTION
# =====================================================================
if __name__ == "__main__":
    target_csvs = {
        "summary_2025AMC10A_DeepSeek-R1-Distill-Qwen-14B-Q6_K_temp_0pt0.csv": "DeepSeek R1 (14B)",
        "summary_2025AMC10A_gemma-4-12b-it-Q6_K_temp_0pt0.csv": "Gemma 4 (12B)",
        "summary_2025AMC10A_phi-4.Q6_K_temp_0pt0.csv": "Phi-4",
        "summary_2025AMC10A_Qwen2.5-Math-7B-Instruct.Q8_0_temp_0pt0.csv": "Qwen 2.5 Math (7B)",
        "summary_2025AMC10A_Qwen3.5-9B-Q8_0_temp_0pt0.csv": "Qwen 3.5 (9B)",
        "summary_2025AMC10A_Qwen3.8-27B-UD-Q4_K_M_temp_0pt0.csv": "Qwen 3.8 (27B)"
    }
    
    print("📊 Aggregating problem data...")
    problem_df = process_problems(target_csvs)
    
    print("\n--- 📝 PROBLEM SUMMARY ---")
    # Display just the counts and averages in the terminal to keep it clean
    display_cols = ["Problem ID", "Num Correct", "Num Incorrect", "Num N/A", "Average Tokens"]
    print(problem_df[display_cols].to_string(index=False))
    
    # Generate the interactive visualization
    plot_problem_summary(problem_df)
