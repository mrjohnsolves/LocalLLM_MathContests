import json
import os
import re
import csv
import time
from llama_cpp import Llama
from huggingface_hub import hf_hub_download

# =====================================================================
# 🎛️ CENTRAL HYPERPARAMETERS & CONFIGURATION
# =====================================================================
CONFIG = {
    # Local Model File Pathway
    "MODEL_PATH": hf_hub_download(
        repo_id="unsloth/Qwen3.5-9B-GGUF",
        filename="Qwen3.5-9B-Q8_0.gguf"
    ),
    # Engine Settings (rtx 4070 Ti Super Optimizations)
    "N_GPU_LAYERS": -1,       
    "N_CTX": 12288,           
    "CHAT_FORMAT": "chatml",   
    
    # Core Gen Parameters (Configured for Math/Logic Tournament Execution)
    "TEMPERATURE": 0.0,       
    "MAX_TOKENS": 4096,       
    "TOP_P": 0.1,             
    "FREQUENCY_PENALTY": 0.0, 
    "PRESENCE_PENALTY": 0.0,  
    
    # File Paths
    "INPUT_JSON_PATH": "2025AMC12A_LLM_Format.json" # Ensure this matches your generated file
}

SYSTEM_INSTRUCTION = (
    "You are an expert mathematician competing in a tournament. "
    "Solve the user's problem step-by-step using strict Chain-of-Thought logic. "
    "Show all your mathematical work clearly. "
    "At the very end of your response, write a concluding line formatted exactly like this: "
    "'Final Answer: (X)' where X is the correct multiple-choice option letter."
)

# =====================================================================
# 🛠️ MODULAR FUNCTIONS
# =====================================================================

def generate_base_filenames(config: dict) -> tuple:
    """Generates uniform descriptive file names based on active parameters."""
    model_name = os.path.basename(config["MODEL_PATH"]).replace(".gguf", "")
    temp_str = str(config["TEMPERATURE"]).replace(".", "pt")
    
    # Extract the input filename and clean it up
    input_file_name = os.path.basename(config["INPUT_JSON_PATH"])
    problem_set_name = input_file_name.replace("_LLM_Format", "").replace(".json", "")
    
    # Inject the problem set name into the log files
    txt_log = f"results_{problem_set_name}_{model_name}_temp_{temp_str}.txt"
    csv_log = f"summary_{problem_set_name}_{model_name}_temp_{temp_str}.csv"
    
    return txt_log, csv_log


def parse_final_choice(model_text: str) -> str:
    """Scans the model text to extract the chosen tournament multiple-choice letter."""
    cleaned_text = model_text.strip()
    
    # 1. Match LaTeX boxed answers (e.g., \boxed{A} or \boxed{\text{A}})
    box_match = re.findall(r'\\boxed\{\s*(?:\\text\s*\{)?\s*([A-E])\s*\}?\s*\}', cleaned_text, re.IGNORECASE)
    if box_match:
        return box_match[-1].upper()
        
    # 2. Match explicit phrase declarations
    explicit_match = re.search(
        r'(?:final answer|answer is|correct option is|correct choice is)\s*:?\s*\*?\(?([A-E])\)?\*?', 
        cleaned_text, 
        re.IGNORECASE
    )
    if explicit_match:
        return explicit_match.group(1).upper()
        
    # 3. Fallback matches in the trailing text
    trailing_chunk = cleaned_text[-300:]
    
    bold_match = re.findall(r'\*\*\(?([A-E])\)?\*\*', trailing_chunk)
    if bold_match:
        return bold_match[-1].upper()
        
    paren_match = re.findall(r'\(([A-E])\)', trailing_chunk)
    if paren_match:
        return paren_match[-1].upper()
        
    return "N/A"


def write_results_header(output_path: str, config: dict, system_instruction: str):
    """Writes the model details, configuration, and system prompt once at the start of the file."""
    model_filename = os.path.basename(config["MODEL_PATH"])
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(f"{'='*80}\n")
        f.write(f"LOCAL BINARY FILE: {model_filename}\n")
        f.write(f"{'='*80}\n")
        f.write("CONFIGURATION SETTINGS:\n")
        for key, value in config.items():
            f.write(f"  {key}: {value}\n")
        f.write(f"{'-'*80}\n")
        f.write("SYSTEM INSTRUCTION:\n")
        f.write(f"{system_instruction}\n")
        f.write(f"{'='*80}\n")


def log_to_csv(csv_path: str, model_name: str, prob_id: str, correct_answer: str, extracted_answer: str, is_correct: bool, prompt_tk: int, completion_tk: int, time_spent: float, tk_speed: float):
    """Appends entry to the spreadsheet including answer checking and speed metrics."""
    file_exists = os.path.isfile(csv_path)
    
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                "Model Name", "Problem ID", "Correct Answer", "Extracted Answer", "Is Correct",
                "Prompt Tokens", "Completion Tokens", "Total Tokens", 
                "Time Spent (s)", "Generation Speed (tk/s)"
            ])
        
        total_tk = prompt_tk + completion_tk
        writer.writerow([
            model_name, 
            prob_id, 
            correct_answer,
            extracted_answer, 
            is_correct,
            prompt_tk, 
            completion_tk, 
            total_tk,
            round(time_spent, 2),
            round(tk_speed, 2)
        ])


def initialize_local_llm(config: dict) -> Llama:
    """Loads the model into VRAM using native llama-cpp-python configurations."""
    if not os.path.exists(config["MODEL_PATH"]):
        raise FileNotFoundError(f"Could not find the model file at: {config['MODEL_PATH']}")
        
    print(f"📦 Loading model into memory/VRAM from path...")
    return Llama(
        model_path=config["MODEL_PATH"],
        n_gpu_layers=config["N_GPU_LAYERS"],
        n_ctx=config["N_CTX"],
        chat_format=config["CHAT_FORMAT"],
        flash_attn=True,          
        verbose=False             
    )


def load_problems(file_path: str) -> dict:
    """Safely loads math problems from the provided JSON file."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Could not find the input file at: {file_path}")
        
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def solve_single_problem(llm_instance: Llama, problem_text: str, config: dict) -> tuple:
    """Submits query and returns a tuple containing content, tokens, time, and speed metrics."""
    try:
        start_time = time.time()
        
        response = llm_instance.create_chat_completion(
            messages=[
                {"role": "system", "content": SYSTEM_INSTRUCTION},
                {"role": "user", "content": problem_text}
            ],
            temperature=config["TEMPERATURE"],
            max_tokens=config["MAX_TOKENS"],
            top_p=config["TOP_P"],
            frequency_penalty=config["FREQUENCY_PENALTY"],
            presence_penalty=config["PRESENCE_PENALTY"]
        )
        
        end_time = time.time()
        time_spent = end_time - start_time
        
        # Extract content text and usage integers from token metadata payload keys
        content = response["choices"][0]["message"]["content"]
        prompt_tokens = response["usage"]["prompt_tokens"]
        completion_tokens = response["usage"]["completion_tokens"]
        
        # Calculate speed (avoiding division by zero)
        tk_speed = (completion_tokens / time_spent) if time_spent > 0 else 0.0
        
        return content, prompt_tokens, completion_tokens, time_spent, tk_speed
    except Exception as e:
        return f"ERROR DURING LOCAL COMPILATION RUN: {str(e)}", 0, 0, 0.0, 0.0


def append_result_to_file(output_path: str, prob_id: str, question: str, solution: str, parsed: str, correct_answer: str, is_correct: bool, prompt_tk: int, completion_tk: int, time_spent: float, tk_speed: float):
    """Appends raw completions along with accuracy and detailed token metrics to standard logs."""
    with open(output_path, "a", encoding="utf-8") as f:
        f.write(f"\nPROBLEM ID: {prob_id} | CORRECT ANSWER: {correct_answer} | EXTRACTED CHOICE: {parsed} | RESULT: {'PASS' if is_correct else 'FAIL'}\n")
        f.write(f"METRICS: Prompt Tokens: {prompt_tk} | Completion Tokens: {completion_tk} | Total: {prompt_tk + completion_tk} | Time: {time_spent:.2f}s | Speed: {tk_speed:.2f} tk/s\n")
        f.write(f"QUESTION:\n{question}\n")
        f.write(f"{'-'*40}\n")
        f.write(f"MODEL SOLUTION:\n{solution}\n")
        f.write(f"{'='*80}\n")


# =====================================================================
# 🚀 MAIN RUNNER EXECUTION
# =====================================================================
def main():
    print("🔄 Starting local tournament initialization sequence...")
    
    txt_log, csv_log = generate_base_filenames(CONFIG)
    model_filename = os.path.basename(CONFIG["MODEL_PATH"])
    
    print(f"📋 Detailed text file target: {txt_log}")
    print(f"📊 Summary CSV Table target: {csv_log}")
    
    # Write the one-time header for the text log
    write_results_header(txt_log, CONFIG, SYSTEM_INSTRUCTION)
    
    llm = initialize_local_llm(CONFIG)
    problems = load_problems(CONFIG["INPUT_JSON_PATH"])
    total_problems = len(problems)
    print(f"📚 Successfully loaded {total_problems} problems. Commencing evaluation...\n")
    
    for index, (prob_id, problem_data) in enumerate(problems.items(), start=1):
        print(f"⏳ [{index}/{total_problems}] Executing calculations for Problem ID {prob_id}...")
        
        # Unpack the new nested dictionary format
        question_text = problem_data.get("question", "")
        correct_answer = problem_data.get("answer", "")
        
        # Unpack the 5-value tuple containing token and time measurements
        solution, p_tokens, c_tokens, time_spent, tk_speed = solve_single_problem(llm, question_text, CONFIG)
        
        chosen_letter = parse_final_choice(solution)
        is_correct = (chosen_letter == correct_answer)
        
        eval_status = "✅ CORRECT" if is_correct else "❌ INCORRECT"
        print(f"   🎯 Parsed Option: {chosen_letter} | Actual: {correct_answer} | {eval_status} [Speed: {tk_speed:.1f} tk/s]")
        
        # Log metadata parameters to tracking configurations
        append_result_to_file(txt_log, prob_id, question_text, solution, chosen_letter, correct_answer, is_correct, p_tokens, c_tokens, time_spent, tk_speed)
        log_to_csv(csv_log, model_filename, prob_id, correct_answer, chosen_letter, is_correct, p_tokens, c_tokens, time_spent, tk_speed)
        
    print(f"\n🏁 Local evaluation cycle complete! Combined results safely stored at: {txt_log} and {csv_log}")

if __name__ == "__main__":
    main()
