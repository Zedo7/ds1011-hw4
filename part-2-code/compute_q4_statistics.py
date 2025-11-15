"""
Script to compute data statistics for Question 4 (HW4 Part 2)

This script computes statistics before and after preprocessing for the Text-to-SQL dataset.
It will help you fill out Table 1 and Table 2 in your report.
"""

import os
from transformers import T5TokenizerFast
from collections import Counter

def load_lines(path):
    """Load lines from a file."""
    with open(path, 'r', encoding='utf-8') as f:
        lines = [line.strip() for line in f.readlines()]
    return lines

def compute_statistics_before_processing(data_folder='data'):
    """
    Compute statistics BEFORE any preprocessing (raw data).
    This is for Table 1.
    """
    print("="*60)
    print("TABLE 1: Statistics BEFORE Preprocessing")
    print("="*60)
    
    stats = {}
    
    for split in ['train', 'dev']:
        print(f"\n--- {split.upper()} SET ---")
        
        # Load natural language queries
        nl_path = os.path.join(data_folder, f'{split}.nl')
        nl_queries = load_lines(nl_path)
        
        # Load SQL queries
        sql_path = os.path.join(data_folder, f'{split}.sql')
        sql_queries = load_lines(sql_path)
        
        # 1. Number of examples
        num_examples = len(nl_queries)
        print(f"Number of examples: {num_examples}")
        
        # 2. Mean sentence length (in words)
        nl_word_counts = [len(query.split()) for query in nl_queries]
        mean_nl_length = sum(nl_word_counts) / len(nl_word_counts)
        print(f"Mean sentence length (words): {mean_nl_length:.2f}")
        
        # 3. Mean SQL query length (in words)
        sql_word_counts = [len(query.split()) for query in sql_queries]
        mean_sql_length = sum(sql_word_counts) / len(sql_word_counts)
        print(f"Mean SQL query length (words): {mean_sql_length:.2f}")
        
        # 4. Vocabulary size (natural language)
        all_nl_words = []
        for query in nl_queries:
            all_nl_words.extend(query.lower().split())
        nl_vocab = set(all_nl_words)
        nl_vocab_size = len(nl_vocab)
        print(f"Vocabulary size (natural language): {nl_vocab_size}")
        
        # 5. Vocabulary size (SQL)
        all_sql_words = []
        for query in sql_queries:
            all_sql_words.extend(query.split())
        sql_vocab = set(all_sql_words)
        sql_vocab_size = len(sql_vocab)
        print(f"Vocabulary size (SQL): {sql_vocab_size}")
        
        stats[split] = {
            'num_examples': num_examples,
            'mean_nl_length_words': mean_nl_length,
            'mean_sql_length_words': mean_sql_length,
            'nl_vocab_size': nl_vocab_size,
            'sql_vocab_size': sql_vocab_size
        }
    
    return stats

def compute_statistics_after_processing(data_folder='data'):
    """
    Compute statistics AFTER preprocessing with T5 tokenizer.
    This is for Table 2.
    """
    print("\n" + "="*60)
    print("TABLE 2: Statistics AFTER Preprocessing (T5 Tokenization)")
    print("="*60)
    
    # Initialize T5 tokenizer
    print("\nLoading T5 tokenizer: google-t5/t5-small")
    tokenizer = T5TokenizerFast.from_pretrained('google-t5/t5-small')
    print(f"T5 tokenizer loaded. Vocab size: {len(tokenizer)}")
    
    stats = {}
    
    for split in ['train', 'dev']:
        print(f"\n--- {split.upper()} SET ---")
        
        # Load natural language queries
        nl_path = os.path.join(data_folder, f'{split}.nl')
        nl_queries = load_lines(nl_path)
        
        # Load SQL queries
        sql_path = os.path.join(data_folder, f'{split}.sql')
        sql_queries = load_lines(sql_path)
        
        # 1. Number of examples (should be same)
        num_examples = len(nl_queries)
        print(f"Number of examples: {num_examples}")
        
        # 2. Mean sentence length (in tokens after tokenization)
        nl_token_counts = []
        for query in nl_queries:
            tokens = tokenizer(query, truncation=False)['input_ids']
            nl_token_counts.append(len(tokens))
        mean_nl_length_tokens = sum(nl_token_counts) / len(nl_token_counts)
        max_nl_length = max(nl_token_counts)
        print(f"Mean sentence length (tokens): {mean_nl_length_tokens:.2f}")
        print(f"Max sentence length (tokens): {max_nl_length}")
        
        # 3. Mean SQL query length (in tokens after tokenization)
        sql_token_counts = []
        for query in sql_queries:
            tokens = tokenizer(query, truncation=False)['input_ids']
            sql_token_counts.append(len(tokens))
        mean_sql_length_tokens = sum(sql_token_counts) / len(sql_token_counts)
        max_sql_length = max(sql_token_counts)
        print(f"Mean SQL query length (tokens): {mean_sql_length_tokens:.2f}")
        print(f"Max SQL query length (tokens): {max_sql_length}")
        
        # 4. Vocabulary size (natural language) - unique token IDs
        all_nl_token_ids = set()
        for query in nl_queries:
            tokens = tokenizer(query, truncation=False)['input_ids']
            all_nl_token_ids.update(tokens)
        nl_vocab_size_tokens = len(all_nl_token_ids)
        print(f"Vocabulary size (natural language tokens): {nl_vocab_size_tokens}")
        
        # 5. Vocabulary size (SQL) - unique token IDs
        all_sql_token_ids = set()
        for query in sql_queries:
            tokens = tokenizer(query, truncation=False)['input_ids']
            all_sql_token_ids.update(tokens)
        sql_vocab_size_tokens = len(all_sql_token_ids)
        print(f"Vocabulary size (SQL tokens): {sql_vocab_size_tokens}")
        
        # 6. Check if any sequences exceed 512 tokens (our max_length)
        long_nl = sum(1 for count in nl_token_counts if count > 512)
        long_sql = sum(1 for count in sql_token_counts if count > 512)
        print(f"Sentences exceeding 512 tokens: {long_nl}")
        print(f"SQL queries exceeding 512 tokens: {long_sql}")
        
        stats[split] = {
            'num_examples': num_examples,
            'mean_nl_length_tokens': mean_nl_length_tokens,
            'mean_sql_length_tokens': mean_sql_length_tokens,
            'max_nl_length': max_nl_length,
            'max_sql_length': max_sql_length,
            'nl_vocab_size_tokens': nl_vocab_size_tokens,
            'sql_vocab_size_tokens': sql_vocab_size_tokens,
            'long_nl_sequences': long_nl,
            'long_sql_sequences': long_sql
        }
    
    return stats

def print_latex_table_1(stats):
    """Generate LaTeX code for Table 1."""
    print("\n" + "="*60)
    print("LATEX CODE FOR TABLE 1 (Before Preprocessing)")
    print("="*60)
    print("""
\\begin{table}[h]
\\centering
\\begin{tabular}{|l|c|c|}
\\hline
\\textbf{Statistics Name} & \\textbf{Train} & \\textbf{Dev} \\\\
\\hline""")
    
    print(f"Number of examples & {stats['train']['num_examples']} & {stats['dev']['num_examples']} \\\\")
    print(f"Mean sentence length (words) & {stats['train']['mean_nl_length_words']:.2f} & {stats['dev']['mean_nl_length_words']:.2f} \\\\")
    print(f"Mean SQL query length (words) & {stats['train']['mean_sql_length_words']:.2f} & {stats['dev']['mean_sql_length_words']:.2f} \\\\")
    print(f"Vocabulary size (natural language) & {stats['train']['nl_vocab_size']} & {stats['dev']['nl_vocab_size']} \\\\")
    print(f"Vocabulary size (SQL) & {stats['train']['sql_vocab_size']} & {stats['dev']['sql_vocab_size']} \\\\")
    
    print("""\\hline
\\end{tabular}
\\caption{Data statistics before any pre-processing.}
\\label{tab:stats_before}
\\end{table}
""")

def print_latex_table_2(stats):
    """Generate LaTeX code for Table 2."""
    print("\n" + "="*60)
    print("LATEX CODE FOR TABLE 2 (After Preprocessing)")
    print("="*60)
    print("""
\\begin{table}[h]
\\centering
\\begin{tabular}{|l|c|c|}
\\hline
\\textbf{Statistics Name} & \\textbf{Train} & \\textbf{Dev} \\\\
\\hline""")
    
    print(f"Model name & \\multicolumn{{2}}{{c|}}{{google-t5/t5-small}} \\\\")
    print(f"\\hline")
    print(f"Number of examples & {stats['train']['num_examples']} & {stats['dev']['num_examples']} \\\\")
    print(f"Mean sentence length (tokens) & {stats['train']['mean_nl_length_tokens']:.2f} & {stats['dev']['mean_nl_length_tokens']:.2f} \\\\")
    print(f"Mean SQL query length (tokens) & {stats['train']['mean_sql_length_tokens']:.2f} & {stats['dev']['mean_sql_length_tokens']:.2f} \\\\")
    print(f"Max sentence length (tokens) & {stats['train']['max_nl_length']} & {stats['dev']['max_nl_length']} \\\\")
    print(f"Max SQL query length (tokens) & {stats['train']['max_sql_length']} & {stats['dev']['max_sql_length']} \\\\")
    print(f"Vocabulary size (NL tokens) & {stats['train']['nl_vocab_size_tokens']} & {stats['dev']['nl_vocab_size_tokens']} \\\\")
    print(f"Vocabulary size (SQL tokens) & {stats['train']['sql_vocab_size_tokens']} & {stats['dev']['sql_vocab_size_tokens']} \\\\")
    print(f"Sequences > 512 tokens (NL) & {stats['train']['long_nl_sequences']} & {stats['dev']['long_nl_sequences']} \\\\")
    print(f"Sequences > 512 tokens (SQL) & {stats['train']['long_sql_sequences']} & {stats['dev']['long_sql_sequences']} \\\\")
    
    print("""\\hline
\\end{tabular}
\\caption{Data statistics after pre-processing with T5 tokenizer.}
\\label{tab:stats_after}
\\end{table}
""")

def main():
    """Main function to run all statistics computation."""
    print("\n" + "="*70)
    print("  DATA STATISTICS COMPUTATION FOR QUESTION 4")
    print("="*70)
    
    data_folder = 'data'
    
    # Check if data folder exists
    if not os.path.exists(data_folder):
        print(f"\n❌ ERROR: Data folder '{data_folder}' not found!")
        print("Please make sure you're running this script from the part-2-code directory.")
        return
    
    # Compute statistics before preprocessing
    stats_before = compute_statistics_before_processing(data_folder)
    
    # Compute statistics after preprocessing
    stats_after = compute_statistics_after_processing(data_folder)
    
    # Print LaTeX tables
    print_latex_table_1(stats_before)
    print_latex_table_2(stats_after)
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"✅ Statistics computed successfully!")
    print(f"✅ Copy the LaTeX code above into your report")
    print(f"✅ Tables are ready for Questions 4")
    print("="*60 + "\n")

if __name__ == "__main__":
    main()