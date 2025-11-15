import os
import re

def read_schema(schema_path):
    '''
    Read the .schema file
    '''
    with open(schema_path, "r", encoding="utf-8") as f:
        return f.read()

def extract_sql_query(response):
    '''
    Extract the SQL query from the model's response
    '''
    if response is None:
        return ""

    text = response.strip()


    fence = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    if fence:
        sql = fence.group(1)
    else:
        m = re.search(r"(SELECT|WITH)\s.*?;", text, flags=re.IGNORECASE | re.DOTALL)
        if m:
            start = m.start()
            # take from first SELECT/WITH to the last semicolon after it
            tail = text[start:]
            semi = tail.rfind(";")
            if semi != -1:
                sql = tail[:semi+1]
            else:
                sql = tail
        else:
            sql = text

    # clean stray backticks/markdown
    sql = sql.replace("\n", " ").strip()
    sql = re.sub(r"\s+", " ", sql)
    return sql

def save_logs(output_path, sql_em, record_em, record_f1, error_msgs):
    '''
    Save the logs of the experiment to files.
    You can change the format as needed.
    '''
    with open(output_path, "w") as f:
        f.write(f"SQL EM: {sql_em}\nRecord EM: {record_em}\nRecord F1: {record_f1}\nModel Error Messages: {error_msgs}\n")