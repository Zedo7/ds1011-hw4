import os, argparse, random
from tqdm import tqdm

import torch
from transformers import GemmaTokenizerFast, GemmaForCausalLM
from transformers import GemmaTokenizer, AutoModelForCausalLM
from transformers import BitsAndBytesConfig

from utils import set_random_seeds, compute_metrics, save_queries_and_records, compute_records
from prompting_utils import read_schema, extract_sql_query, save_logs
from load_data import load_prompting_data

DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu') # you can add mps
MAX_NEW_TOKENS = 256
SCHEMA_TEXT = ""
FEW_SHOT_PAIRS = []


def get_args():
    '''
    Arguments for prompting. You may choose to change or extend these as you see fit.
    '''
    parser = argparse.ArgumentParser(
        description='Text-to-SQL experiments with prompting.')

    parser.add_argument('-s', '--shot', type=int, default=0,
                        help='Number of examples for k-shot learning (0 for zero-shot)')
    parser.add_argument('-p', '--ptype', type=int, default=0,
                        help='Prompt type')
    parser.add_argument('-m', '--model', type=str, default='gemma',
                        help='Model to use for prompting: gemma (gemma-1.1-2b-it) or codegemma (codegemma-7b-it)')
    parser.add_argument('-q', '--quantization', action='store_true',
                        help='Use a quantized version of the model (e.g. 4bits)')

    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed to help reproducibility')
    parser.add_argument('--experiment_name', type=str, default='experiment',
                        help="How should we name this experiment?")
    args = parser.parse_args()
    return args


def create_prompt(sentence, k):
    '''
    Function for creating a prompt for zero or few-shot prompting.

    Add/modify the arguments as needed.

    Inputs:
        * sentence (str): A text string
        * k (int): Number of examples in k-shot prompting
    '''
    few_shot_block = ""
    if k > 0 and FEW_SHOT_PAIRS:
        examples = FEW_SHOT_PAIRS[:k]
        ex_txt = []
        for nl, sql in examples:
            ex_txt.append(f"NL: {nl}\nSQL: {sql}")
        few_shot_block = "\n\n".join(ex_txt) + "\n\n"

    prompt = (
        "You are a helpful assistant that writes correct SQLite SQL for the given database.\n"
        "Follow the schema carefully and return only the SQL query.\n\n"
        "SCHEMA (SQLite):\n"
        f"{SCHEMA_TEXT}\n\n"
        f"{few_shot_block}"
        f"NL: {sentence}\n"
        "SQL:"
    )
    return prompt


def exp_kshot(tokenizer, model, inputs, k, few_shot_pairs=None):
    '''
    k-shot prompting experiments using the provided model and tokenizer. 
    This function generates SQL queries from text prompts and evaluates their accuracy.

    Add/modify the arguments and code as needed.

    Inputs:
        * tokenizer
        * model
        * inputs (List[str]): A list of text strings
        * k (int): Number of examples in k-shot prompting
    '''
    global FEW_SHOT_PAIRS
    if few_shot_pairs is not None:
        FEW_SHOT_PAIRS = few_shot_pairs
    raw_outputs = []
    extracted_queries = []

    for i, sentence in tqdm(enumerate(inputs), total=len(inputs)):
        prompt = create_prompt(sentence, k)
        enc = tokenizer(prompt, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            outputs = model.generate(
                **enc, max_new_tokens=256, num_beams=4, do_sample=False
            )
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        raw_outputs.append(response)

        # Extract the SQL query
        extracted_query = extract_sql_query(response)
        extracted_queries.append(extracted_query)
    return raw_outputs, extracted_queries


def eval_outputs(eval_x, eval_y, gt_path, model_path, gt_query_records, model_query_records):
    '''
    Evaluate the outputs of the model by computing the metrics.

    Add/modify the arguments and code as needed.
    '''
    sql_em, record_em, record_f1, model_error_msgs = compute_metrics(
        gt_path, model_path, gt_query_records, model_query_records
    )
    error_rate = sum(1 for e in model_error_msgs if e) / max(1, len(model_error_msgs))
    return sql_em, record_em, record_f1, model_error_msgs, error_rate


def initialize_model_and_tokenizer(model_name, to_quantize=False):
    '''
    Args:
        * model_name (str): Model name ("gemma" or "codegemma").
        * to_quantize (bool): Use a quantized version of the model (e.g. 4bits)
    
    To access to the model on HuggingFace, you need to log in and review the 
    conditions and access the model's content.
    '''
    if model_name == "gemma":
        model_id = "google/gemma-1.1-2b-it"
        tokenizer = GemmaTokenizerFast.from_pretrained(model_id)
        # Native weights exported in bfloat16 precision, but you can use a different precision if needed
        model = GemmaForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16, 
        ).to(DEVICE)
    elif model_name == "codegemma":
        model_id = "google/codegemma-7b-it"
        tokenizer = GemmaTokenizer.from_pretrained(model_id)
        if to_quantize:
            nf4_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4", # 4-bit quantization
            )
            model = AutoModelForCausalLM.from_pretrained(model_id,
                                                        torch_dtype=torch.bfloat16,
                                                        quantization_config=nf4_config).to(DEVICE)
        else:
            model = AutoModelForCausalLM.from_pretrained(model_id,
                                                        torch_dtype=torch.bfloat16).to(DEVICE)
    return tokenizer, model


def main():
    '''
    Note: this code serves as a basic template for the prompting task. You can but 
    are not required to use this pipeline.
    You can design your own pipeline, and you can also modify the code below.
    '''
    args = get_args()
    shot = args.shot
    ptype = args.ptype
    model_name = args.model
    to_quantize = args.quantization
    experiment_name = args.experiment_name

    set_random_seeds(args.seed)

    data_folder = 'data'
    train_x, train_y, dev_x, dev_y, test_x = load_prompting_data(data_folder)

    global SCHEMA_TEXT, FEW_SHOT_PAIRS
    SCHEMA_TEXT = read_schema(os.path.join(data_folder, "flight_database.schema"))
    if shot > 0:
        rng = random.Random(args.seed)
        pairs = list(zip(train_x, train_y))
        rng.shuffle(pairs)
        FEW_SHOT_PAIRS = pairs[:shot]


    # Model and tokenizer
    tokenizer, model = initialize_model_and_tokenizer(model_name, to_quantize)

    for eval_split in ["dev", "test"]:
        eval_x, eval_y = (dev_x, dev_y) if eval_split == "dev" else (test_x, None)

        raw_outputs, extracted_queries = exp_kshot(tokenizer, model, eval_x, k=shot, few_shot_pairs=FEW_SHOT_PAIRS)
        model_sql_path = os.path.join(f"results/gemma_{experiment_name}_{eval_split}.sql")
        model_record_path = os.path.join(f"records/gemma_{experiment_name}_{eval_split}.pkl")
        save_queries_and_records(extracted_queries, model_sql_path, model_record_path)
        if eval_split == "dev":
            gt_sql_path = os.path.join("data/dev.sql")
            gt_record_path = os.path.join("records/ground_truth_dev.pkl")
            sql_em, record_em, record_f1, model_error_msgs, error_rate = eval_outputs(
                eval_x, eval_y, gt_sql_path, model_sql_path, gt_record_path, model_record_path
            )
            print(f"{eval_split} set results: ")
            print(f"Record F1: {record_f1:.4f}, Record EM: {record_em:.4f}, SQL EM: {sql_em:.4f}")
            print(f"{eval_split} set: {error_rate*100:.2f}% generated SQL errors")

        # Save results
        # You can for instance use the `save_queries_and_records` function

        # Save logs, if needed
        log_path = os.path.join("records", f"gemma_{experiment_name}_{eval_split}.log")
        save_logs(log_path, sql_em, record_em, record_f1, model_error_msgs)


if __name__ == "__main__":
    main()